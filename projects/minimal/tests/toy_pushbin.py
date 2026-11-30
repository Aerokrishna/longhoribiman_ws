"""Toy task (2026-11-18): a pushable bin on the left (left arm only), an object on the right (right arm only);
goal: the object in the bin. Two ways to solve it: hand the object over at `mid`, or push the bin to the shared
spot m1 and drop the object in from the right. Variant three: o1 on r1 and o2 on r2 (right arm only), o3 on l2
(left arm only), all into the bin; free surfaces l3, r3.

    regions   l1  bin home, left arm only        m1  shared bin spot, both arms (push path l1 <-> m1)
              l2  free surface, left arm only    r1  object start, right arm only
              r2  free surface, right arm only   mid free-space handover point, both arms

    ~/.venvs/cpsat/bin/python tests/toy_pushbin.py cpsat [--variant three]     # CP-SAT teacher (proved optimal)
    MINIMAL_RELAX=0 MINIMAL_BLOCKED=1 ~/.venvs/armos_ws/bin/python tests/toy_pushbin.py gnn --run m3d4 [--variant three]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import rules as R  # noqa: E402
from builder import BOTH, Builder  # noqa: E402


def build(variant="one"):
    """one: o1 on r1. three: o1 on r1, o2 on r2 (right arm only), o3 on l2 (left arm only); all into the bin.
    Free surfaces: l3, r3 (three only)."""
    b = Builder(f"toy-pushbin-{variant}")
    b.region("mid", BOTH, role="air", cap=None)
    c = b.obj("bin", "p")
    l1 = b.region("l1", ("left",), accepts=(c,))
    m1 = b.region("m1", BOTH, accepts=(c,))
    b.region("l2", ("left",))
    b.region("r1", ("right",))
    b.region("r2", ("right",))
    b.region("bin-in", owner=c, role="interior", cap=None)
    b.path(l1, m1)
    b.loc[c] = l1
    starts = {"o1": "r1"}
    if variant == "three":
        b.region("l3", ("left",))
        b.region("r3", ("right",))
        starts = {"o1": "r1", "o2": "r2", "o3": "l2"}
    for o, r in starts.items():
        b.obj(o, "1", at=r)
        b.goal[o] = "bin-in"
    return b.task()


def show(T, plan, label):
    print(f"{label}: {len(plan)} joint steps, {sum(len(st) for st in plan)} arm actions")
    s = T.init
    for i, st in enumerate(plan, 1):
        print(f"  {i:2d}. " + "  |  ".join(str(a) for a in sorted(st, key=lambda a: a.arms)))
        s = R.apply_step(T, s, st)
    print(f"  goal holds: {R.goal_holds(T, s)}")


def run_cpsat(T):
    import cpsat as C
    t0 = time.perf_counter()
    res = C.plan(T, budget=60, workers=1)
    print(f"CP-SAT teacher: {time.perf_counter() - t0:.2f} s, stats {res.stats}")
    if res.plan is not None:
        show(T, [sorted(st, key=lambda a: a.arms) for st in res.plan], "CP-SAT")


def run_gnn(T, run):
    import numpy as np
    import graph as GR
    import prior_search as PS
    PS._init(run, 3, 3, "prior")
    for mode in ("greedy", "mask", "search"):
        st, s, plan, seen = GR.Static(T), T.init, [], set()
        t0 = time.perf_counter()
        while not R.goal_holds(T, s) and len(plan) < 10 * len(T.movable) + 20:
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
                    step = next((c[i] for i in order if R.apply_step(T, s, c[i]).key() not in seen), step)
            if step is None:
                break
            plan.append(step)
            s = R.apply_step(T, s, step)
        ms = 1000 * (time.perf_counter() - t0) / max(len(plan), 1)
        show(T, plan, f"GNN {run} {mode} ({ms:.1f} ms / decision)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cpsat", "gnn", "show"])
    ap.add_argument("--run", default="m3d4")
    ap.add_argument("--variant", choices=["one", "three"], default="one")
    a = ap.parse_args()
    T = build(a.variant)
    bad = R.validate(T, T.init)
    assert not bad, bad
    if a.what == "show":
        print("legal at s0:", *R.legal(T, T.init), sep="\n  ")
    elif a.what == "cpsat":
        run_cpsat(T)
    else:
        run_gnn(T, a.run)
