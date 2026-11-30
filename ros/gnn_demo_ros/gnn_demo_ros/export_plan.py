"""Offline: roll m3d4 out on the demo task (lockstep, on the rules) and write the plan the skills node runs.

Needs torch and projects/minimal, so run it once on the laptop in the armos venv (not on the robot side):

    MINIMAL_BLOCKED=1 ~/.venvs/armos_ws/bin/python -m gnn_demo_ros.export_plan          # from ros/gnn_demo_ros
    ros2 run gnn_demo_ros export_plan --run m3d4 --decode search --out plan_basket.yaml

The CP-SAT optimum is computed too and stored next to the plan, for reference.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from . import config as C


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="m3d4")
    ap.add_argument("--decode", default="search", choices=["greedy", "mask", "search"])
    ap.add_argument("--variant", default="base", help="a scene variant of tests/demo_basket.py VARIANTS")
    ap.add_argument("--out", default="plan_basket.yaml")
    args = ap.parse_args(argv)
    os.environ.setdefault("MINIMAL_BLOCKED", "1")
    if os.environ["MINIMAL_BLOCKED"] != "1":
        sys.exit("m3d4 needs MINIMAL_BLOCKED=1")
    root = Path(os.environ.get("LHB_ROOT", Path.home() / "longhoribiman_ws"))
    sys.path[:0] = [str(root / "projects/minimal"), str(root / "projects/minimal/tests"),
                    str(root / "projects/minimal/exec")]
    import cpsat                     # noqa: E402
    import demo_basket as D          # noqa: E402
    import rules as R                # noqa: E402
    from task import step_to_json    # noqa: E402

    D.PS._init(args.run, 3, 3, "prior")
    T = D.basket_task(**D.VARIANTS[args.variant])
    ok, plan = D.lockstep(T, args.decode)
    if not ok:
        sys.exit(f"{args.run} ({args.decode}) did not reach the goal")
    ref = cpsat.plan(T, budget=60)
    pc, rc = cpsat.plan_cost(plan), cpsat.plan_cost(ref.plan)
    s = T.init
    for step in plan:                                   # replay through the rules once more
        assert any(step == c for c in R.legal(T, s)), step
        s = R.apply_step(T, s, step)
    assert R.goal_holds(T, s)
    out = {
        "task": T.name, "variant": args.variant, "model": args.run, "decode": args.decode, "mode": "lockstep",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "policy": {"steps": pc["steps"], "arm_actions": pc["actions"]},
        "cpsat_optimum": {"steps": rc["steps"], "arm_actions": rc["actions"], "proved": bool(ref.stats.get("proved"))},
        "init": {"loc": dict(T.init.loc)}, "goal": dict(T.goal),
    }
    path = C.resolve(args.out)
    C.save_yaml(path, out, header=f"m3d4 plan for {T.name}, exported by gnn_demo_ros/export_plan.py.\n"
                                  "Each step: acts [kind, arms, obj, target] that run together (lockstep).")
    lines = ["steps:"]                                  # one line per act, readable
    for k, step in enumerate(plan):
        acts = [x for x in step_to_json(step) if x[0] != "hold"]
        for j, (kind, arms, obj, tgt) in enumerate(acts):
            item = f"[{kind}, [{', '.join(arms)}], {obj if obj else 'null'}, {tgt if tgt else 'null'}]"
            lines.append(f"  {'- ' if j == 0 else '  '}- {item}" + (f"    # step {k + 1}" if j == 0 else ""))
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n")
    import yaml
    assert len(yaml.safe_load(open(path))["steps"]) == len(plan)
    print(f"wrote {path}: {pc['steps']} steps / {pc['actions']} arm actions "
          f"(CP-SAT optimum {rc['steps']} / {rc['actions']})")


if __name__ == "__main__":
    main()
