#!/usr/bin/env python
"""Pick the best checkpoint of the overnight round with fixed rules, against a baseline (the first run given).

Each run must have out/<run>/eval_large.json (tests/eval_large.py). A run qualifies if, in "mask" mode (the runtime
default), it solves at least as many validation tasks as the baseline and at most one task fewer on every held-out
split. Among qualifying runs the best has the highest score

    unlock/greedy + unlock_heldout/mask + large_test/greedy      (tasks solved)

with ties broken by the shorter large_test/greedy plans (steps / T). If no run qualifies, the baseline stays.

    python select_best.py m2 m3 m3d1 m3d2 m3d3        -> prints a table, writes out/best.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
GATE_SPLITS = ("heldout_more", "heldout_combo", "heldout_newtype", "heldout_nested")
SCORE = ("unlock/greedy", "unlock_heldout/mask", "large_test/greedy")


def solved(res, key):
    v = res.get(key)
    return int(v["success"].split("/")[0]) if v else None


def main():
    runs = sys.argv[1:]
    res = {r: json.loads((OUT / r / "eval_large.json").read_text()) for r in runs
           if (OUT / r / "eval_large.json").exists()}
    base = runs[0]
    if base not in res:
        sys.exit(f"no evaluation for the baseline {base}")
    b = res[base]
    cols = ["val/mask", *[f"{s}/mask" for s in GATE_SPLITS], *SCORE]
    print("run      " + "  ".join(f"{c:>20}" for c in cols) + "   steps/T  qualifies  score")
    best, best_key = base, None
    for r, v in res.items():
        ok = solved(v, "val/mask") is not None and solved(v, "val/mask") >= solved(b, "val/mask") and all(
            solved(v, f"{s}/mask") is None or solved(b, f"{s}/mask") is None
            or solved(v, f"{s}/mask") >= solved(b, f"{s}/mask") - 1 for s in GATE_SPLITS)
        score = sum(solved(v, k) or 0 for k in SCORE)
        steps = (v.get("large_test/greedy") or {}).get("steps_over_T") or 9.9
        print(f"{r:<8} " + "  ".join(f"{(v.get(c) or {}).get('success', '-'):>20}" for c in cols)
              + f"   {steps:<7}  {'yes' if ok else 'no':<9}  {score}")
        key = (score, -steps)
        if ok and r != base and (best_key is None or key > best_key):
            best, best_key = r, key
    if best_key is not None and best_key <= (sum(solved(b, k) or 0 for k in SCORE),
                                             -((b.get("large_test/greedy") or {}).get("steps_over_T") or 9.9)):
        best = base
    print(f"best: {best}")
    (OUT / "best.txt").write_text(best + "\n")


if __name__ == "__main__":
    main()
