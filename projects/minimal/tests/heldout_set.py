"""Labelled samples of the held-out generator splits (splits.py), for rollouts: teacher-optimal length T per task.

    python tests/heldout_set.py --split more combo newtype nested --n 30 -j 3   -> data/heldout_<split>.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import cpsat  # noqa: E402
import generator as G  # noqa: E402
from splits import SPLITS  # noqa: E402
from task import task_to_json  # noqa: E402


def solve(job):
    family, seed, budget = job
    T = G.build(family, seed)
    res = cpsat.plan(T, budget=budget)
    if not res.plan or not res.stats.get("proved"):
        return None
    return {"family": family, "seed": seed, "categories": T.meta["categories"], "T": res.stats["T_star"],
            "task_json": task_to_json(T)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", default=["more", "combo", "newtype", "nested"])
    ap.add_argument("--n", type=int, default=30, help="tasks tried per split")
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("-j", type=int, default=3)
    args = ap.parse_args()
    for name in args.split:
        fams, seed0 = SPLITS[name]
        (family, _), = fams.items()
        with Pool(args.j) as pool:
            recs = [r for r in pool.map(solve, [(family, seed0 + i, args.budget) for i in range(args.n)]) if r]
        (HERE.parent / "data" / f"heldout_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(f"{name}: {len(recs)}/{args.n} solved", flush=True)


if __name__ == "__main__":
    main()
