#!/usr/bin/env python
"""Run the hardcoded skill-silo recipes (sim/skills/tasks) on their environments and report success.

Each iteration resets the scene to one sampled initial state of the task's randomised variant (seed i) - for
PerAct^2, which has none, iteration i > 0 jitters the task's free objects (seed i) - runs the recipe headless, lets the scene settle for 1 s and evaluates the task's success check. One simulator per task,
closed before the next, to keep memory flat.

    python sim/scripts/run_tasks.py                       # every task, 5 iterations
    python sim/scripts/run_tasks.py lift_pot -n 1 --viewer
    python sim/scripts/run_tasks.py --list
"""

import argparse
import gc
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent))

import mujoco                                           # noqa: E402
import numpy as np                                      # noqa: E402

from sim.skills import BimanualRobot, Wait, run          # noqa: E402
from sim.skills.tasks import TASKS                       # noqa: E402


def jittered(robot, bodies, seed: int) -> dict:
    """Initial state with each listed free body moved by up to +-2 cm in x/y and +-10 deg in yaw (seeded)."""
    rng = np.random.default_rng(seed)
    out = {}
    for b in bodies:
        q = robot._init[b].copy()
        q[:2] += rng.uniform(-0.02, 0.02, 2)
        a = np.radians(rng.uniform(-10.0, 10.0))
        dq = np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])
        mujoco.mju_mulQuat(q[3:7], dq, q[3:7].copy())
        out[b] = q
    return out


def run_task(task, n: int, viewer: bool) -> list[bool]:
    robot = BimanualRobot(task.env, viewer=viewer)
    if task.variant:
        states = robot.init_states(task.variant)
    else:
        states = [jittered(robot, task.info.get("jitter", []), i) if i else None for i in range(n)]
    results = []
    try:
        for i in range(n):
            robot.reset(states[i % len(states)])
            robot.info = {}
            task.setup(robot)
            t0 = time.time()
            finished = run(robot, task.plan(robot), timeout=task.timeout)
            run(robot, Wait(1.0))
            ok = bool(task.success(robot))
            results.append(ok)
            print(f"  {task.name} #{i}: {'SUCCESS' if ok else 'fail   '} | recipe {'done' if finished else 'TIMEOUT'} "
                  f"| {robot.t:5.1f} s sim, {time.time() - t0:5.1f} s wall", flush=True)
    finally:
        robot.close()
        del robot
        gc.collect()
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="*")
    ap.add_argument("-n", type=int, default=5, help="iterations per task")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    logging.getLogger().setLevel(logging.WARNING)
    if args.list:
        for t in TASKS.values():
            print(f"{t.name:32s} {t.env:45s} {t.variant or ''}  {t.notes}")
        return
    summary = {}
    for name in args.tasks or list(TASKS):
        print(f"{name}:", flush=True)
        summary[name] = run_task(TASKS[name], args.n, args.viewer)
    print("\nsummary")
    for name, res in summary.items():
        print(f"  {name:32s} {sum(res)}/{len(res)}")


if __name__ == "__main__":
    main()
