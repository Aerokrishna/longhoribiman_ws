#!/usr/bin/env python
"""Scripted primitive sequences per task: checks the env and primitives, measures durations, gives an upper bound.

    python projects/maple/scripted.py t1 -n 3                        # every strategy on every basket region
    python projects/maple/scripted.py t1 --basket b-l --strategy push --viewer

T1 strategies (the bar is always picked by the right arm):
    direct     right arm grasps, carries over the basket, releases                    (b-r, bm)
    handover   right arm grasps, hands over at the middle, left arm drops it in        (any)
    push       left arm pushes the basket towards the middle, then as direct          (b-l)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tasks as T                                                # noqa: E402
from env import SiloEnv                                          # noqa: E402

CARRY_Z = 1.10           # TCP height over the basket when dropping [m]


def bar_yaw(env) -> float:
    R = env.robot.body_pose("x")[1]
    return float(np.arctan2(R[1, 0], R[0, 0]))


def t1_plan(env, strategy: str):
    """Yields (type name, scaled params) one decision at a time, reading the live state."""
    rb = env.robot
    bar = rb.body_pose("x")[0]
    psi = bar_yaw(env)
    ax = np.array([-np.sin(psi), np.cos(psi), 0.0])                 # bar long axis (body y)
    basket = rb.body_pose("basket")[0]
    if strategy == "push":
        start = np.array([basket[0], basket[1] + 0.13 + 0.035, 0.99])
        yield "push_L", [*start, 0.0, 0.0, -(basket[1] - 0.02 + 0.035), 0.0]
    yield "grasp_R", [*(bar - 0.05 * ax + [0, 0, 0.005]), psi]
    basket = rb.body_pose("basket")[0]
    if strategy == "handover":
        yield "handover_RL", [0.40, -0.05, 1.20]
        held = rb.tcp("left")[0] - rb.body_pose("x")[0]
        yield "reach_L", [basket[0] + held[0], basket[1] + held[1], CARRY_Z]
        yield "release_L", []
    else:
        held = rb.tcp("right")[0] - rb.body_pose("x")[0]
        yield "reach_R", [basket[0] + held[0], basket[1] + held[1], CARRY_Z]
        yield "release_R", []


PLANS = {"t1": (t1_plan, ("direct", "handover", "push"))}


def episode(env, plan, strategy, seed):
    env.reset(seed)
    names = [p.name for p in env.prims]
    ret, info, done = 0.0, {}, False
    for name, x in plan(env, strategy):
        prim = env.prims[names.index(name)]
        _, r, done, info = env.step(names.index(name), prim.unscale(np.asarray(x, float)))
        ret += r
        print(f"    {name:<12} {info['dt']:5.1f} s  r_task {info['r_task']:6.2f}  aff {info['s_aff']:.2f}  "
              f"stage {info['stage']:.2f}{'  NOOP' if info['noop'] else ''}{'  FAILED' if info['failed'] else ''}")
        if done:
            break
    return info.get("success", False), info.get("t", 0.0), env.n_decisions, ret


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=list(PLANS))
    ap.add_argument("-n", type=int, default=1, help="episodes per (region, strategy)")
    ap.add_argument("--basket", choices=T.T1.REGIONS, help="only this basket region")
    ap.add_argument("--strategy", help="only this strategy")
    ap.add_argument("--viewer", action="store_true")
    args = ap.parse_args()
    plan, strategies = PLANS[args.task]
    rows = []
    for region in ([args.basket] if args.basket else T.T1.REGIONS):
        env = SiloEnv(T.make(args.task, basket=region), viewer=args.viewer)
        for strategy in ([args.strategy] if args.strategy else strategies):
            for i in range(args.n):
                w = time.time()
                print(f"[{region} / {strategy} / seed {i}]")
                ok, t, n, ret = episode(env, plan, strategy, seed=i)
                w = time.time() - w
                print(f"  -> {'SUCCESS' if ok else 'FAIL'}  sim {t:.1f} s  {n} decisions  return {ret:.1f}  "
                      f"wall {w:.1f} s ({w / max(n, 1):.2f} s / decision)")
                rows.append((region, strategy, ok, t, n, w))
        env.close()
    print("\nregion  strategy   success  sim_s  decisions  wall_s/decision")
    for region in dict.fromkeys(r[0] for r in rows):
        for s in dict.fromkeys(r[1] for r in rows):
            sel = [r for r in rows if r[0] == region and r[1] == s]
            if sel:
                print(f"{region:<7} {s:<10} {sum(r[2] for r in sel)}/{len(sel):<6} {np.mean([r[3] for r in sel]):5.1f}"
                      f"  {np.mean([r[4] for r in sel]):9.1f}  {sum(r[5] for r in sel) / sum(r[4] for r in sel):6.2f}")


if __name__ == "__main__":
    main()
