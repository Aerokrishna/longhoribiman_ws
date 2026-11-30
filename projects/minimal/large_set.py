#!/usr/bin/env python
"""Large tasks (6-10 movable objects) for the MCTS experiment, with a CP-SAT reference plan.

CP-SAT gets a fixed budget (default 60 s) and its best plan is kept whether or not it is proved optimal; T is that
plan's length (an upper bound on the optimum when proved is false). Tasks with no plan within the budget are kept
too, with T = null, so that they can still be used for MCTS labelling and evaluation.

    python large_set.py --split train --n 400 -j 32      -> data/large_train.jsonl
    python large_set.py --split test  --n 100 -j 32      -> data/large_test.jsonl

Record format (as data.py --no-labels, plus proved / cp_time): task, family, seed, categories, objects, T, A,
proved, cp_time, task_json.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import cpsat as C
import generator as G
from task import task_to_json

DATA = Path(__file__).resolve().parent / "data"
SEED0 = {"train": 2_000_000, "test": 3_000_000}          # disjoint from every other split
FAMILIES = ("mix-more", "mix-large")                       # 6-8 and 9-10 movable objects, half each


def solve(job):
    family, seed, budget = job
    T = G.build(family, seed)
    t0 = time.perf_counter()
    r = C.plan(T, budget=budget)
    ok = r.plan is not None
    return {"task": T.name, "family": family, "seed": seed, "categories": T.meta["categories"],
            "objects": T.meta["objects"], "T": len(r.plan) if ok else None,
            "A": r.stats.get("n_actions") if ok else None, "proved": bool(ok and r.stats.get("proved")),
            "cp_time": round(time.perf_counter() - t0, 2), "task_json": task_to_json(T)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=list(SEED0), required=True)
    ap.add_argument("--n", type=int, default=400, help="tasks in total (half per family)")
    ap.add_argument("--budget", type=float, default=60.0, help="CP-SAT seconds per task (no proof required)")
    ap.add_argument("-j", type=int, default=6)
    args = ap.parse_args()
    jobs = [(f, SEED0[args.split] + i, args.budget) for f in FAMILIES for i in range(args.n // len(FAMILIES))]
    out = DATA / f"large_{args.split}.jsonl"
    t0 = time.perf_counter()
    with Pool(args.j) as pool, out.open("w") as fh:
        recs = []
        for i, r in enumerate(pool.imap_unordered(solve, jobs), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            recs.append(r)
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}  {time.perf_counter() - t0:.0f} s", flush=True)
    for f in FAMILIES:
        rs = [r for r in recs if r["family"] == f]
        print(f"{f}: {len(rs)} tasks, plan found {sum(r['T'] is not None for r in rs)}, "
              f"proved {sum(r['proved'] for r in rs)}, mean T "
              f"{sum(r['T'] for r in rs if r['T']) / max(1, sum(r['T'] is not None for r in rs)):.1f}")


if __name__ == "__main__":
    main()
