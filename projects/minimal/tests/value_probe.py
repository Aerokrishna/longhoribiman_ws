"""Is the value head worth searching with? Three probes on a trained model (default m2), on the unlocking set
(blocking types absent from training) and on validation tasks (in distribution).

A. Step choice along the teacher's optimal plans. At every state s, compare
       prior      argmax pi(c | s)
       lookahead  argmin over legal c of 1 + 20 V(s')   (s' = successor of c; 0 if s' is a goal state)
   A step is optimal iff c*(s') = c*(s) - 1, with c* from the CP-SAT teacher (exact, not the capped label sets).
   Also the calibration of V: |20 V(s) - c*(s)|.
B. Ranking (subset of states): over all legal successors of s, Spearman correlation between V(s') and c*(s'),
   and the regret of argmin V: c*(chosen s') - min c*(s').
C. Closed loop on the rules, lockstep: greedy prior; greedy prior + visited-state masking; lookahead + masking.

    MINIMAL_RELAX=0 python tests/value_probe.py --run m2 -j 3
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import cpsat  # noqa: E402
import graph as GR  # noqa: E402
import rules as R  # noqa: E402
from net import Net  # noqa: E402
from task import state_from_json, task_from_json  # noqa: E402
from train import OUT, collate, load_tasks  # noqa: E402

NET = None
RUN = "m2"


def _net():
    global NET
    if NET is None:
        torch.set_num_threads(1)
        NET = Net(128, 5)
        NET.load_state_dict(torch.load(OUT / RUN / "model.pt", map_location="cpu"))
        NET.eval()
    return NET


@torch.no_grad()
def prior_and_values(T, st, s, cands):
    """Prior scores of the candidates, and 20 V(s') of each successor (0 at a goal state)."""
    net = _net()
    b = collate([{**GR.featurize(st, s, cands), "label": np.zeros(len(cands), bool), "ctg": 0}])
    scores, v0 = net(b)
    succ = [R.apply_step(T, s, c) for c in cands]
    fs = [{**GR.featurize(st, x, [frozenset()]), "label": np.zeros(1, bool), "ctg": 0} for x in succ]
    _, vs = net(collate(fs))
    vs = (20 * vs).numpy()
    vs = np.where([R.goal_holds(T, x) for x in succ], 0.0, np.maximum(vs, 0.0))
    return scores.numpy(), float(20 * v0[0]), succ, vs


def cstar(T, s, cache, budget=10.0):
    k = s.key()
    if k not in cache:
        if R.goal_holds(T, s):
            cache[k] = 0
        else:
            res = cpsat.plan(T.with_init(s), budget=budget)
            cache[k] = res.stats["T_star"] if res.plan and res.stats.get("T_star_proved") else None
    return cache[k]


def states_of(rec):
    """Lockstep states along the teacher's optimal plan."""
    T = task_from_json(rec["task_json"])
    if "examples" in rec:
        return T, [state_from_json(ex["state"]) for ex in rec["examples"] if ex.get("free") is None]
    res = cpsat.plan(T)
    out, s = [T.init], T.init
    for step in res.plan[:-1]:
        s = R.apply_step(T, s, step)
        out.append(s)
    return T, out


def probe_task(job):
    rec, deep = job
    T, states = states_of(rec)
    st, cache = GR.Static(T), {}
    rows = []
    for s in states:
        c = R.legal(T, s)
        if not c:
            continue
        scores, v_s, succ, vs = prior_and_values(T, st, s, c)
        cs = cstar(T, s, cache)
        if cs is None:
            continue
        ip = int(scores.argmax())
        il = int(np.lexsort((-scores, 1 + vs))[0])
        cp, cl = cstar(T, succ[ip], cache), cstar(T, succ[il], cache)
        row = {"family": rec["family"], "cstar": cs, "v": v_s,
               "prior_opt": cp is not None and cp == cs - 1, "look_opt": cl is not None and cl == cs - 1}
        if deep:
            truth = [cstar(T, x, cache, budget=5.0) for x in succ]
            ok = [i for i, t in enumerate(truth) if t is not None]
            if len(ok) >= 3:
                t = np.array([truth[i] for i in ok], float)
                v = vs[ok]
                if t.std() > 0 and v.std() > 0:
                    rank = lambda a: np.argsort(np.argsort(a)).astype(float)
                    row["spearman"] = float(np.corrcoef(rank(v), rank(t))[0, 1])
                row["regret"] = float(t[int(np.argmin(v))] - t.min())
                row["prior_regret"] = float(truth[ip] - t.min()) if truth[ip] is not None else None
        rows.append(row)
    return rows


def rollout(rec, mode):
    T = task_from_json(rec["task_json"])
    st, s, steps, seen = GR.Static(T), T.init, 0, set()
    limit = 2 * rec["T"] + 10
    while not R.goal_holds(T, s) and steps < limit:
        seen.add(s.key())
        c = R.legal(T, s)
        if not c:
            break
        scores, _, succ, vs = prior_and_values(T, st, s, c)
        key = scores.copy() if mode.startswith("greedy") else -(1 + vs) + 1e-3 * scores
        if mode != "greedy":
            fresh = np.array([x.key() not in seen for x in succ])
            if fresh.any():
                key = np.where(fresh, key, -np.inf)
        s = succ[int(np.argmax(key))]
        steps += 1
    return {"family": rec["family"], "ok": R.goal_holds(T, s), "opt": R.goal_holds(T, s) and steps == rec["T"]}


def roll_job(job):
    rec, mode = job
    return mode, rollout(rec, mode)


def summarise_A(rows):
    out = {}
    for f in sorted({r["family"] for r in rows}) + ["ALL"]:
        rs = [r for r in rows if f in ("ALL", r["family"])]
        out[f] = {"states": len(rs), "prior_opt": round(np.mean([r["prior_opt"] for r in rs]), 3),
                  "look_opt": round(np.mean([r["look_opt"] for r in rs]), 3),
                  "value_mae": round(float(np.mean([abs(r["v"] - r["cstar"]) for r in rs])), 2)}
        sp = [r["spearman"] for r in rs if "spearman" in r]
        if sp:
            out[f]["spearman"] = round(float(np.mean(sp)), 3)
            out[f]["look_regret"] = round(float(np.mean([r["regret"] for r in rs if "regret" in r])), 2)
            pr = [r["prior_regret"] for r in rs if r.get("prior_regret") is not None]
            out[f]["prior_regret"] = round(float(np.mean(pr)), 2) if pr else None
    return out


def main():
    global RUN
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="m2")
    ap.add_argument("--val", type=int, default=60)
    ap.add_argument("--deep", type=int, default=4, help="tasks per family with the full ranking probe (B)")
    ap.add_argument("-j", type=int, default=3)
    args = ap.parse_args()
    RUN = args.run
    unlock = load_tasks("unlock")
    val = load_tasks("val")
    val = val[::max(1, len(val) // args.val)][:args.val]
    for r in val:
        r["family"] = "val:" + r["family"]
    seen_f = {}

    def deep(r):
        seen_f[r["family"]] = seen_f.get(r["family"], 0) + 1
        return seen_f[r["family"]] <= args.deep
    jobs = [(r, deep(r)) for r in unlock] + [(r, deep(r)) for r in val]
    with Pool(args.j, initializer=_init, initargs=(RUN,)) as pool:
        rows = [x for rs in pool.map(probe_task, jobs, chunksize=1) for x in rs]
        A = {"unlock": summarise_A([r for r in rows if not r["family"].startswith("val:")]),
             "val": summarise_A([dict(r, family="val") for r in rows if r["family"].startswith("val:")])}
        print(json.dumps(A, indent=1), flush=True)
        rj = [(r, m) for m in ("greedy", "greedy+mask", "lookahead+mask") for r in unlock + val]
        C = {}
        for mode, o in pool.map(roll_job, rj, chunksize=2):
            grp = "val" if o["family"].startswith("val:") else o["family"]
            for g in (grp, "UNLOCK" if grp != "val" else None):
                if g:
                    c = C.setdefault(mode, {}).setdefault(g, [0, 0, 0])
                    c[0] += o["ok"]; c[1] += o["opt"]; c[2] += 1
    C = {m: {g: f"{a}/{n} ok, {b} opt" for g, (a, b, n) in sorted(v.items())} for m, v in C.items()}
    print(json.dumps(C, indent=1))
    (OUT / RUN / "value_probe.json").write_text(json.dumps({"A_B": A, "C": C}, indent=1))


def _init(run):
    global RUN
    RUN = run


if __name__ == "__main__":
    main()
