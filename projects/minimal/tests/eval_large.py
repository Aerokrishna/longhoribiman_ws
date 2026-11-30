"""Evaluate a model with three runtime modes against the reference plan length T of each task.

    greedy   top prior step
    mask     top prior step whose successor was not visited in the episode
    search   prior-guided search, depth 3, top-3, exact goal check, prior + masking fallback (prior_search.py)

On large_test, T is CP-SAT's best plan within 60 s (proved or not); on val and unlock, T is optimal. Reported per
set and mode: success, mean steps / T over successes, share of tasks solved in at most T steps (as good as or
better than the reference) and in fewer than T steps (better), both over the tasks that have a reference plan
(CP-SAT may find none within 60 s on the largest tasks), and ms per decision.

    MINIMAL_RELAX=0 python tests/eval_large.py --run m2 -j 32 [--sets large_test val:120 unlock]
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

import graph as GR  # noqa: E402
import prior_search as PS  # noqa: E402
import rules as R  # noqa: E402
from task import task_from_json  # noqa: E402
from train import OUT, load_tasks  # noqa: E402

MODES = ("greedy", "mask", "search")


def episode(job):
    rec, mode = job
    T = task_from_json(rec["task_json"])
    st, s, steps, seen = GR.Static(T), T.init, 0, set()
    limit = 2 * (rec["T"] or 30) + 10
    t0 = time.perf_counter()
    while not R.goal_holds(T, s) and steps < limit:
        seen.add(s.key())
        if mode == "search":
            step = PS.decide(T, st, s, seen)
        else:
            c = R.legal(T, s)
            if not c:
                break
            lp = PS.log_priors(st, [s], [c])[0]
            order = np.argsort(-lp)
            step = c[order[0]]
            if mode == "mask":
                for i in order:
                    if R.apply_step(T, s, c[i]).key() not in seen:
                        step = c[i]
                        break
        if step is None:
            break
        s = R.apply_step(T, s, step)
        steps += 1
    ok = R.goal_holds(T, s)
    return {"set": rec["_set"], "mode": mode, "ok": ok, "steps": steps, "T": rec["T"],
            "ms": 1000 * (time.perf_counter() - t0) / max(steps, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sets", nargs="+", default=["large_test", "val:120", "unlock"])
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("-j", type=int, default=6)
    args = ap.parse_args()
    recs = []
    for spec in args.sets:
        name, _, n = spec.partition(":")
        rs = load_tasks(name)
        if n:
            rs = rs[::max(1, len(rs) // int(n))][:int(n)]
        recs += [dict(r, _set=name) for r in rs]
    jobs = [(r, m) for m in args.modes for r in recs]
    with Pool(args.j, initializer=PS._init, initargs=(args.run, 3, 3, "prior")) as pool:
        out = pool.map(episode, jobs, chunksize=1)
    res = {"run": args.run}
    for name in dict.fromkeys(r["_set"] for r in recs):
        for m in args.modes:
            rows = [o for o in out if o["set"] == name and o["mode"] == m]
            ok = [o for o in rows if o["ok"]]
            ref = [o for o in ok if o["T"]]                  # solved, and the task has a reference plan
            n_ref = sum(1 for o in rows if o["T"])
            res[f"{name}/{m}"] = {
                "success": f"{len(ok)}/{len(rows)}",
                "steps_over_T": round(float(np.mean([o["steps"] / o["T"] for o in ref])), 3) if ref else None,
                "at_most_T": f"{sum(o['steps'] <= o['T'] for o in ref)}/{n_ref}",
                "below_T": f"{sum(o['steps'] < o['T'] for o in ref)}/{n_ref}",
                "ms_per_decision": round(float(np.mean([o["ms"] for o in rows])), 1)}
    w = max(len(k) for k in res if k != "run")
    print(f"{'run ' + args.run:<{w}}  success  steps/T  <=T      <T       ms")
    for k, v in res.items():
        if k != "run":
            print(f"{k:<{w}}  {v['success']:<7}  {v['steps_over_T']!s:<7}  {v['at_most_T']:<7}  {v['below_T']:<7}  "
                  f"{v['ms_per_decision']}")
    (OUT / args.run / "eval_large.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
