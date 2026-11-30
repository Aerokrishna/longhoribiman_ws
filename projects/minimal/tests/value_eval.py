"""How accurate is the value head (2026-11-18)? It predicts the optimal number of remaining joint steps (cost to go,
ctg) of a state, /20; it is trained as an auxiliary loss only and not used for acting.

    labelled   value vs the teacher's ctg on labelled examples (val: never trained on), by ctg and size; and the
               value as a one-step chooser: the legal step whose successor has the lowest value, compared with the
               optimal-step labels and with the policy's own top step (lockstep examples, a sample)
    collect    off the teacher's trajectories: GNN (mask) rollouts with disturbances (perturb.py, p per step) on
               tasks of the given sets; every visited state with its predicted value -> out/value/<run>_states.jsonl
    label      the true ctg of the collected states: CP-SAT teacher (proved optimal, or infeasible) (needs ortools)
    report     value vs true ctg on the collected states

    MINIMAL_RELAX=0 MINIMAL_BLOCKED=1 ~/.venvs/armos_ws/bin/python tests/value_eval.py labelled --run m3d4
    MINIMAL_RELAX=0 MINIMAL_BLOCKED=1 ~/.venvs/armos_ws/bin/python tests/value_eval.py collect --run m3d4
    MINIMAL_RELAX=0 MINIMAL_BLOCKED=1 ~/.venvs/cpsat/bin/python tests/value_eval.py label --run m3d4 -j 8
    MINIMAL_RELAX=0 MINIMAL_BLOCKED=1 ~/.venvs/armos_ws/bin/python tests/value_eval.py report --run m3d4
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np  # noqa: E402

import rules as R  # noqa: E402
from task import state_from_json, state_to_json, step_from_json, task_from_json  # noqa: E402

OUTV = HERE.parent / "out" / "value"
NET = None


def _net(run):
    global NET
    if NET is None:
        import torch
        from net import Net
        import train as TR
        torch.set_num_threads(4)
        NET = Net()
        NET.load_state_dict(torch.load(TR.OUT / run / "model.pt", map_location="cpu"))
        NET.eval()
    return NET


def values(run, T, st, states) -> np.ndarray:
    """Predicted ctg (steps) of each state; a goal state is 0."""
    import torch
    import graph as GR
    import train as TR
    net = _net(run)
    out = np.zeros(len(states))
    todo = [i for i, s in enumerate(states) if not R.goal_holds(T, s)]
    for k in range(0, len(todo), 128):
        idx = todo[k:k + 128]
        exs = []
        for i in idx:
            c = R.legal(T, states[i]) or []
            exs.append({**GR.featurize(st, states[i], c), "label": np.zeros(len(c), bool), "ctg": 0})
        with torch.no_grad():
            _, v = net(TR.collate(exs))
        out[idx] = 20.0 * v.numpy()
    return out


def summary(pred, true, label=""):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    e = pred - true
    rel = np.abs(e) / np.maximum(true, 1)
    r = np.corrcoef(pred, true)[0, 1] if len(pred) > 2 and true.std() > 0 else float("nan")
    return (f"{label:24s} n {len(e):5d}  MAE {np.abs(e).mean():5.2f}  bias {e.mean():+5.2f}  "
            f"|err| p90 {np.quantile(np.abs(e), 0.9):5.2f}  within 1 step {np.mean(np.abs(e) <= 1):4.0%}  "
            f"within 10% {np.mean(rel <= 0.1):4.0%}  rel err {rel.mean():4.0%}  r {r:.3f}")


# ------------------------------------------------------------------------------------------------ labelled
def cmd_labelled(a):
    import graph as GR
    import train as TR
    rng = random.Random(0)
    for name in a.sets:
        recs = TR.load_tasks(name)
        pred, true, objs, cat = [], [], [], []
        pick_rows = []
        for rec in recs:
            T = task_from_json(rec["task_json"])
            st = GR.Static(T)
            exs = [e for e in rec["examples"] if e["free"] is None]
            if not exs:
                continue
            states = [state_from_json(e["state"]) for e in exs]
            v = values(a.run, T, st, states)
            n = sum(1 for o in T.objects.values() if not o.fixed)
            pred += list(v)
            true += [e["ctg"] for e in exs]
            objs += [n] * len(exs)
            for e, s in zip(exs, states):
                if rng.random() < a.pick_frac:
                    pick_rows.append((T, st, s, {step_from_json(y) for y in e["labels"]}, e["ctg"]))
        pred, true, objs = np.array(pred), np.array(true), np.array(objs)
        print(f"\n== {name} ({a.run}), lockstep examples")
        print(summary(pred, true, "all"))
        for lo, hi in ((1, 3), (4, 7), (8, 12), (13, 20), (21, 99)):
            m = (true >= lo) & (true <= hi)
            if m.sum():
                print(summary(pred[m], true[m], f"ctg {lo}-{hi}"))
        for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 99)):
            m = (objs >= lo) & (objs <= hi)
            if m.sum():
                print(summary(pred[m], true[m], f"{lo}-{hi} objects"))
        # the value as a chooser: argmin over legal steps of V(successor) (+1 for the step)
        import prior_search as PS
        PS._init(a.run, 3, 3, "prior")
        hit_v = hit_p = 0
        ranks, gaps, n = [], [], 0
        for T, st, s, labels, ctg in pick_rows[:a.pick]:
            c = R.legal(T, s)
            succ = [R.apply_step(T, s, y) for y in c]
            v = values(a.run, T, st, succ)
            best = int(np.argmin(v))
            hit_v += c[best] in labels
            lp = PS.log_priors(st, [s], [c])[0]
            hit_p += c[int(np.argmax(lp))] in labels
            good = [v[i] for i, y in enumerate(c) if y in labels]
            bad = [v[i] for i, y in enumerate(c) if y not in labels]
            if good and bad:
                gaps.append(min(bad) - min(good))          # > 0: some optimal step looks better than every other
            n += 1
        gaps = np.array(gaps)
        print(f"one-step choice on {n} sampled states: argmin V(successor) optimal {hit_v / n:.0%}, "
              f"policy top step optimal {hit_p / n:.0%}; best optimal successor valued below every non-optimal one in "
              f"{np.mean(gaps > 0):.0%} (median margin {np.median(gaps):+.2f} steps)")


# ------------------------------------------------------------------------------------------------ off-trajectory
def cmd_collect(a):
    import graph as GR
    import train as TR
    import prior_search as PS
    from perturb import perturb
    PS._init(a.run, 3, 3, "prior")
    OUTV.mkdir(parents=True, exist_ok=True)
    out = OUTV / f"{a.run}_states.jsonl"
    rows = []
    for spec in a.sets:
        name, _, k = spec.partition(":")
        recs = TR.load_tasks(name)
        recs = random.Random(1).sample(recs, min(int(k or len(recs)), len(recs)))
        for i, rec in enumerate(recs):
            T = task_from_json(rec["task_json"])
            st = GR.Static(T)
            rng = random.Random(1000 * i + 7)
            s, seen, visited = T.init, set(), []
            limit = 10 * sum(1 for o in T.objects.values() if not o.fixed) + 20
            for t in range(limit):
                if t > 0 and rng.random() < a.p:
                    s2 = perturb(T, s, rng)
                    s = s2 if s2 is not None else s
                if R.goal_holds(T, s):
                    break
                visited.append(s)
                seen.add(s.key())
                c = R.legal(T, s)
                if not c:
                    break
                lp = PS.log_priors(st, [s], [c])[0]
                order = np.argsort(-lp)
                step = next((c[j] for j in order if R.apply_step(T, s, c[j]).key() not in seen), c[order[0]])
                s = R.apply_step(T, s, step)
            keep = visited if len(visited) <= a.per_task else random.Random(i).sample(visited, a.per_task)
            v = values(a.run, T, st, keep)
            n = sum(1 for o in T.objects.values() if not o.fixed)
            rows += [{"id": f"{name}/{i}", "set": name, "objects": n, "task_json": rec["task_json"],
                      "state": state_to_json(x), "pred": round(float(p), 3)} for x, p in zip(keep, v)]
        print(f"{name}: {len(recs)} tasks, {sum(r['set'] == name for r in rows)} states", flush=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"-> {out}")


def _label(job):
    r, budget = job
    import cpsat as C
    T = task_from_json(r["task_json"]).with_init(state_from_json(r["state"]))
    t0 = time.perf_counter()
    res = C.plan(T, budget=budget, workers=1, H_max=200)
    st = res.stats
    if res.plan is not None and st.get("proved"):
        ctg, how = len(res.plan), "optimal"
    elif res.plan is not None:
        ctg, how = len(res.plan), "upper"
    elif "infeasible" in str(st.get("reason", "")).lower() or all(h.get("status") == "INFEASIBLE" for h in st.get("horizons", [{}])):
        ctg, how = None, "infeasible"
    else:
        ctg, how = None, "unknown"
    return {**{k: r[k] for k in ("id", "set", "objects", "pred")}, "ctg": ctg, "how": how,
            "s": round(time.perf_counter() - t0, 2)}


def cmd_label(a):
    rows = [json.loads(x) for x in (OUTV / f"{a.run}_states.jsonl").read_text().splitlines()]
    out = OUTV / f"{a.run}_labels.jsonl"
    t0 = time.time()
    with Pool(a.j) as pool, open(out, "w") as fh:
        for i, r in enumerate(pool.imap(_label, [(r, a.budget) for r in rows], chunksize=4), 1):
            fh.write(json.dumps(r) + "\n")
            if i % 100 == 0:
                print(f"  {i}/{len(rows)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"-> {out}")


def cmd_report(a):
    rows = [json.loads(x) for x in (OUTV / f"{a.run}_labels.jsonl").read_text().splitlines()]
    from collections import Counter
    print(f"== off-trajectory states ({a.run}): GNN mask rollouts with disturbances; truth = CP-SAT ctg")
    print("   labels:", dict(Counter(r["how"] for r in rows)))
    ok = [r for r in rows if r["how"] == "optimal"]
    for name in sorted({r["set"] for r in ok}) + ["ALL"]:
        sub = ok if name == "ALL" else [r for r in ok if r["set"] == name]
        print(summary([r["pred"] for r in sub], [r["ctg"] for r in sub], name))
    true = np.array([r["ctg"] for r in ok])
    pred = np.array([r["pred"] for r in ok])
    for lo, hi in ((1, 3), (4, 7), (8, 12), (13, 20), (21, 99)):
        m = (true >= lo) & (true <= hi)
        if m.sum():
            print(summary(pred[m], true[m], f"ctg {lo}-{hi}"))
    inf = [r["pred"] for r in rows if r["how"] == "infeasible"]
    if inf:
        print(f"   impossible states (disturbance made the task unsolvable): {len(inf)}, predicted ctg median "
              f"{np.median(inf):.1f} (max {max(inf):.1f}): the value cannot tell them apart")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["labelled", "collect", "label", "report"])
    ap.add_argument("--run", default="m3d4")
    ap.add_argument("--sets", nargs="+")
    ap.add_argument("--pick", type=int, default=300, help="labelled: states for the one-step choice test")
    ap.add_argument("--pick-frac", type=float, default=0.1)
    ap.add_argument("--p", type=float, default=0.25, help="collect: disturbance probability per step")
    ap.add_argument("--per-task", type=int, default=6, help="collect: states kept per rollout")
    ap.add_argument("--budget", type=float, default=20.0, help="label: CP-SAT seconds per state")
    ap.add_argument("-j", type=int, default=8)
    a = ap.parse_args()
    if a.sets is None:
        a.sets = ["val"] if a.cmd == "labelled" else ["val:40", "unlock_heldout:30", "heldout_more", "heldout_nested:20"]
    {"labelled": cmd_labelled, "collect": cmd_collect, "label": cmd_label, "report": cmd_report}[a.cmd](a)
