"""Prior-guided search at runtime: no value head, only the policy prior, an exact goal check and masking.

At every decision: breadth-first search to depth D, expanding the top-K prior steps of each node (log-softmax
over its legal joint steps). Successors already visited in the episode, or already on the path, are pruned.
    goal reached at some depth   -> take the first step of a shortest goal path (highest path log-prior)
    no goal within D             -> --leaf goals: the first step of the leaf with the most goal facts met, then
                                    highest path log-prior; --leaf prior: the top prior step not yet visited
    nothing fresh at depth 1     -> the top prior step (plain greedy)
Each depth level is scored with one batched network call.

    MINIMAL_RELAX=0 python tests/prior_search.py --run m2 --k 3 --depth 3 -j 6 --sets unlock val:120 heldout_nested
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import graph as GR  # noqa: E402
import rules as R  # noqa: E402
from net import Net  # noqa: E402
from task import task_from_json  # noqa: E402
from train import OUT, collate, load_tasks  # noqa: E402

NET, CFG = None, {}


def _init(run, k, depth, leaf="goals"):
    global NET
    torch.set_num_threads(1)
    NET = Net(128, 5)
    NET.load_state_dict(torch.load(OUT / run / "model.pt", map_location="cpu"))
    NET.eval()
    CFG.update(k=k, depth=depth, leaf=leaf)


@torch.no_grad()
def log_priors(st, states, cands):
    """Log-softmax of the prior over each state's candidates, for many states in one call."""
    b = collate([{**GR.featurize(st, s, c), "label": np.zeros(len(c), bool), "ctg": 0} for s, c in zip(states, cands)])
    scores = NET(b)[0].numpy()
    out, i = [], 0
    for c in cands:
        x = scores[i:i + len(c)]
        out.append(x - np.logaddexp.reduce(x))
        i += len(c)
    return out


def goals_met(T, s):
    return sum(s.loc.get(x) == r for x, r in T.goal.items())


def decide(T, st, s, seen):
    """One decision: the joint step to execute in state s."""
    k, depth = CFG["k"], CFG["depth"]
    c0 = R.legal(T, s)
    if not c0:
        return None
    lp0 = log_priors(st, [s], [c0])[0]
    frontier = [(s, None, 0.0, {s.key()})]          # (state, first step, path log-prior, keys on the path)
    leaves = []
    for d in range(depth):
        nxt = []
        if d == 0:
            exp = [(frontier[0], c0, lp0)]
        else:
            live = [(n, R.legal(T, n[0])) for n in frontier]
            live = [(n, c) for n, c in live if c]
            if not live:
                break
            lps = log_priors(st, [n[0] for n, _ in live], [c for _, c in live])
            exp = [(n, c, lp) for (n, c), lp in zip(live, lps)]
        goals = []
        for (ns, first, logp, keys), cands, lp in exp:
            for i in np.argsort(-lp):
                if len([1 for x in nxt if x[4] is ns]) >= k:
                    break
                s2 = R.apply_step(T, ns, cands[i])
                key = s2.key()
                if key in seen or key in keys:
                    continue
                f = cands[i] if first is None else first
                node = (s2, f, logp + lp[i], keys | {key}, ns)
                if R.goal_holds(T, s2):
                    goals.append(node)
                nxt.append(node)
        if goals:
            return max(goals, key=lambda n: n[2])[1]
        if not nxt:
            break
        leaves = nxt
        frontier = [n[:4] for n in nxt]
    if CFG.get("leaf") == "prior" or not leaves:           # no goal within reach: greedy prior + masking
        fresh = [i for i in np.argsort(-lp0) if R.apply_step(T, s, c0[i]).key() not in seen]
        return c0[fresh[0] if fresh else int(np.argmax(lp0))]
    best = max(leaves, key=lambda n: (goals_met(T, n[0]), n[2]))
    return best[1]


def run_task(rec):
    T = task_from_json(rec["task_json"])
    st, s, steps, seen = GR.Static(T), T.init, 0, set()
    t0 = time.perf_counter()
    while not R.goal_holds(T, s) and steps < 2 * rec["T"] + 10:
        seen.add(s.key())
        step = decide(T, st, s, seen)
        if step is None:
            break
        s = R.apply_step(T, s, step)
        steps += 1
    ok = R.goal_holds(T, s)
    return {"set": rec["_set"], "family": rec["family"], "ok": ok, "opt": ok and steps == rec["T"],
            "ratio": steps / rec["T"] if ok else None, "ms": 1000 * (time.perf_counter() - t0) / max(steps, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="m2")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--sets", nargs="+", default=["unlock", "val:120", "heldout_nested", "heldout_newtype",
                                                  "heldout_more"])
    ap.add_argument("--leaf", choices=["goals", "prior"], default="goals",
                    help="no goal within depth: leaf with most goal facts met, or greedy prior + masking")
    ap.add_argument("-j", type=int, default=6)
    args = ap.parse_args()
    recs = []
    for spec in args.sets:
        name, _, n = spec.partition(":")
        rs = load_tasks(name)
        if n:
            rs = rs[::max(1, len(rs) // int(n))][:int(n)]
        recs += [dict(r, _set=name) for r in rs]
    with Pool(args.j, initializer=_init, initargs=(args.run, args.k, args.depth, args.leaf)) as pool:
        out = pool.map(run_task, recs, chunksize=1)
    res = {"run": args.run, "k": args.k, "depth": args.depth, "leaf": args.leaf}
    for name in dict.fromkeys(r["_set"] for r in recs):
        rows = [o for o in out if o["set"] == name]
        fam = {}
        for o in rows:
            fam.setdefault(o["family"], []).append(o)

        def line(os):
            ok = [o for o in os if o["ok"]]
            r = f"{len(ok)}/{len(os)} ok, {sum(o['opt'] for o in os)} opt"
            return r + (f", steps x{np.mean([o['ratio'] for o in ok]):.2f}" if ok else "")
        res[name] = {"all": line(rows), "ms_per_decision": round(float(np.mean([o["ms"] for o in rows])), 1)}
        if name == "unlock":
            res[name]["per_family"] = {f: line(os) for f, os in sorted(fam.items())}
    print(json.dumps(res, indent=1))
    (OUT / args.run / f"prior_search_k{args.k}_d{args.depth}_{args.leaf}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
