#!/usr/bin/env python
"""Snapshot of the paper's drawer running example (envs.drawer, scene env5_drawer_example) after its first two joint steps.

    step 0   move(left, l1) ‖ move(right, drawer-h)
    step 1   grasp(right, drawer-h)                    (the left hand waits, empty, at the item's surface l1)

This is the state of the scene-graph figure and of Table II (legal action set). The steps run through the same
executor as run_sim.py; the task itself is not carried on.

    ~/.venvs/armos_ws/bin/python projects/minimal/exec/snapshot_drawer.py --viewer
    ~/.venvs/armos_ws/bin/python projects/minimal/exec/snapshot_drawer.py --out figures/drawer_two_steps.png \
        --azimuth 25 --elevation -42 --distance 1.8
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import envs as E                                       # noqa: E402
import sim_exec as X                                   # noqa: E402

import rules as R                                      # noqa: E402
from sim.skills import BimanualRobot, Wait, run        # noqa: E402

STEPS = (("move(left, l1)", "move(right, drawer-h)"), ("grasp(right, drawer-h)",))


def pick(T, s, want):
    for y in R.legal(T, s):
        if sorted(str(x) for x in y if x.kind != "hold") == sorted(want):
            return y
    raise SystemExit(f"not a legal step here: {' ‖ '.join(want)}")


def render(robot, path: Path, w: int, h: int, lookat, azimuth, elevation, distance):
    import imageio.v2 as imageio
    import mujoco
    m, d = robot.m, robot.d
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.azimuth, cam.elevation, cam.distance = lookat, azimuth, elevation, distance
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0                                # hide region patches and markers, as the viewer does
    with mujoco.Renderer(m, h, w) as r:
        r.update_scene(d, camera=cam, scene_option=opt)
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(path, r.render())
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures/drawer_two_steps.png", help="PNG (relative to the workspace root)")
    ap.add_argument("--viewer", action="store_true", help="also show the run in the MuJoCo viewer")
    ap.add_argument("--linger", type=float, default=30.0, help="seconds the viewer stays open at the end")
    ap.add_argument("--size", type=int, nargs=2, default=(1600, 1200))
    ap.add_argument("--lookat", type=float, nargs=3, default=(0.55, 0.08, 1.0))
    ap.add_argument("--azimuth", type=float, default=40.0)
    ap.add_argument("--elevation", type=float, default=-48.0)
    ap.add_argument("--distance", type=float, default=1.8)
    args = ap.parse_args()
    logging.getLogger().setLevel(logging.WARNING)

    T = E.drawer()
    bind = X.load_bind(E.SCENE["drawer"])
    robot = BimanualRobot(bind["env"], viewer=args.viewer)
    try:
        sc = X.Scene(robot, bind, T)
        ex = X.Executor(sc)
        run(robot, Wait(0.5))
        s = T.init
        for k, want in enumerate(STEPS):
            y = pick(T, s, want)
            skill = ex.step(s, y)
            done = run(robot, skill, timeout=skill.timeout + 5.0) if skill else True
            run(robot, Wait(0.5))
            s = R.apply_step(T, s, y)
            observed, missing = X.observe(sc, s)
            d = X.diff(T, observed, s)
            print(f"{k}  {' ‖ '.join(want):<50} {'ok' if done and not d and not missing else 'EVENT ' + '; '.join(d + missing)}")
        print(f"legal joint steps now: {len(R.legal(T, s))}")
        root = HERE.parents[2]
        render(robot, root / args.out, *args.size, args.lookat, args.azimuth, args.elevation, args.distance)
        if args.viewer:
            run(robot, Wait(args.linger))
    finally:
        robot.close()


if __name__ == "__main__":
    main()
