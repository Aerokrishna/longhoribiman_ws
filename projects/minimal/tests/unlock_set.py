"""Unlocking test set: blocking types that the training generator never produces.

    takeout        an item inside a closed articulated container must come out (training only puts items in,
                   or takes one out while others go in, so a goal always points at the gated interior)
    takeout_jar    the same with a screw-lid jar (the jar must also be held while the lid turns)
    cover          an upside-down cup (encoded as standing on the item's top) covers the item; the cup has no goal
    cover_drawer   a covered item inside a closed drawer (two unlocks in a chain)
    make_room      the goal region of an item is occupied by an object that has no goal (capacity 1)

Each family is randomised over placements, which arm reaches what, goal locations and extra items. Every task is
solved by the CP-SAT teacher; unsolved ones are skipped.

    python tests/unlock_set.py --per-family 20 -j 3      -> data/unlock.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import cpsat  # noqa: E402
from builder import BOTH, Builder  # noqa: E402
from task import ARMS, task_to_json  # noqa: E402

L, R_ = ("left",), ("right",)
SURF = {"l1": L, "l2": L, "m1": BOTH, "m2": BOTH, "r1": R_, "r2": R_}
FAMILIES = ["takeout", "takeout_jar", "cover", "cover_drawer", "make_room", "cross_gate"]
# Overnight round (2026-11-16): takeout, cover and make_room are trained (generator u-* families); cover_drawer
# (chained blocking) and cross_gate (two doors on one cabinet, or a joint on one object gating another object's
# interior) are held out: python tests/unlock_set.py --families cover_drawer cross_gate --per-family 30
#                                                    --out data/unlock_heldout.jsonl


def _table(b: Builder, rng):
    for r, arms in SURF.items():
        b.region(r, arms)
    b.region("mid", BOTH, role="air", cap=None)
    return [r for r in SURF]


def _arms(rng):
    return [L, R_, BOTH][int(rng.integers(0, 3))]


def _extra_items(b: Builder, rng, free: list, n: int):
    for i in range(n):
        if len(free) < 2:
            return
        a, g = free.pop(int(rng.integers(len(free)))), free.pop(int(rng.integers(len(free))))
        b.obj(f"x{i}", "1", at=a)
        b.goal[f"x{i}"] = g


def _cabinet(b: Builder, rng, joint: str):
    b.obj("cab")
    b.region("cab-in", _arms(rng), owner="cab", role="interior", cap=int(rng.integers(1, 3)) + 1)
    b.grasp("handle", "cab", joint, arms=_arms(rng), gates=("cab-in",))
    if rng.random() < 0.6:
        b.goal["handle"] = "handle:closed"


def build(family: str, seed: int):
    rng = np.random.default_rng(seed)
    b = Builder(f"{family}-{seed}")
    free = _table(b, rng)
    rng.shuffle(free)
    if family == "takeout":
        _cabinet(b, rng, ["prismatic", "revolute"][int(rng.integers(0, 2))])
        b.obj("o", "1", at="cab-in")
        b.goal["o"] = free.pop()
    elif family == "takeout_jar":
        b.obj("jar", "1", at=free.pop())
        b.region("jar-in", owner="jar", role="interior", cap=2)
        b.grasp("lid", "jar", "screw", gates=("jar-in",))
        b.obj("o", "1", at="jar-in")
        b.goal["o"] = free.pop()
        if rng.random() < 0.5:
            b.goal["lid"] = "lid:closed"
    elif family == "cover":
        b.obj("o", "1", at=free.pop())
        b.region("o-top", owner="o", role="top", accepts=("cup",))
        b.obj("cup", "1", at="o-top")
        b.goal["o"] = free.pop()
    elif family == "cover_drawer":
        _cabinet(b, rng, "prismatic")
        b.obj("o", "1", at="cab-in")
        b.region("o-top", owner="o", role="top", accepts=("cup",))
        b.obj("cup", "1", at="o-top")
        b.goal["o"] = free.pop()
    elif family == "make_room":
        target = free.pop()
        b.obj("blocker", "1", at=target)                 # no goal: it is only in the way
        b.obj("o", "1", at=free.pop())
        b.goal["o"] = target
    elif family == "cross_gate":
        if rng.random() < 0.5:                           # two doors on one cabinet, each gating its own shelf
            b.obj("cab")
            for i in (1, 2):
                b.region(f"shelf{i}", _arms(rng), owner="cab", role="interior", cap=2)
                b.grasp(f"door{i}", "cab", "revolute", arms=_arms(rng), gates=(f"shelf{i}",))
                if rng.random() < 0.6:
                    b.goal[f"door{i}"] = f"door{i}:closed"
            b.obj("o", "1", at=free.pop())
            b.goal["o"] = f"shelf{1 + int(rng.integers(0, 2))}"
        else:                                            # a flap on one object gates another object's interior
            b.obj("box")
            b.region("box-in", _arms(rng), owner="box", role="interior", cap=2)
            b.obj("frame")
            b.grasp("flap", "frame", "revolute", arms=_arms(rng), gates=("box-in",))
            b.obj("o", "1", at=free.pop())
            b.goal["o"] = "box-in"
            if rng.random() < 0.6:
                b.goal["flap"] = "flap:closed"
    else:
        raise ValueError(family)
    _extra_items(b, rng, free, int(rng.integers(0, 2)))
    return b.task()


def solve(job):
    family, seed, budget = job
    T = build(family, seed)
    res = cpsat.plan(T, budget=budget)
    if not res.plan or not res.stats.get("proved"):
        return None
    return {"family": family, "seed": seed, "categories": ["unlock"], "T": res.stats["T_star"],
            "task_json": task_to_json(T)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=20)
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("-j", type=int, default=3)
    ap.add_argument("--out", default=str(HERE.parent / "data" / "unlock.jsonl"))
    ap.add_argument("--families", nargs="+", default=FAMILIES[:5], choices=FAMILIES)
    args = ap.parse_args()
    jobs = [(f, 1000 * FAMILIES.index(f) + i, args.budget) for f in args.families for i in range(args.per_family)]
    with Pool(args.j) as pool:
        recs = [r for r in pool.map(solve, jobs) if r]
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in recs))
    for f in args.families:
        rs = [r for r in recs if r["family"] == f]
        print(f"{f}: {len(rs)} tasks, T {min((r['T'] for r in rs), default=0)}-{max((r['T'] for r in rs), default=0)}")


if __name__ == "__main__":
    main()
