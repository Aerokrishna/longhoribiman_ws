#!/usr/bin/env python
"""Run a CP-SAT plan (minimal model) on its MuJoCo scene, optionally in the viewer.

Two environments are needed: OR-Tools needs NumPy >= 2, the simulator (ROS pinocchio) NumPy 1.x. So this script is
started with the simulator's venv (armos_ws); it plans by calling itself with --plan-only in the cpsat venv, which
writes the plan translated to alphabi PDDL actions (check.to_pddl) to out/view/<env>.json, then executes it one joint
step at a time with the skill silos (alphabi's AlphaExecutor = run_pddl_plan's executor plus containers). After each
step the observed state is compared with the plan's prediction. Only env1-env5 have MuJoCo scenes; env4 and env5 (supports) are not in the minimal model yet.

    ~/.venvs/armos_ws/bin/python projects/alphabi/exec/view_cpsat.py env1 --viewer
    ~/.venvs/armos_ws/bin/python projects/alphabi/exec/view_cpsat.py env4 --viewer --hold 2
    ~/.venvs/armos_ws/bin/python projects/alphabi/exec/view_cpsat.py env2 --plan projects/alphabi/exec/out/view/env2_tray_lift.json

The deep-bin rule is kept (cp1k): only those plans have a PDDL action, and so a skill, for every step.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CPSAT_PY = Path.home() / ".venvs" / "cpsat" / "bin" / "python"
TASKS = ROOT / "pddl" / "tasks"
OUT = HERE / "out" / "view"


def task_path(env: str) -> Path:
    hits = sorted(TASKS.glob(f"{env}*.pddl"))
    if not hits:
        sys.exit(f"no task matches {env!r} in {TASKS}")
    return hits[0]


def plan_only(env: str, budget: float, out: Path, workers: int = 1):
    """In the cpsat venv: solve with CP-SAT and write the plan as PDDL action names."""
    sys.path.insert(0, str(ROOT / "projects" / "cpsat"))
    import check
    import model as Mo
    import planner as Pl
    path = task_path(env)
    M = Mo.load(path, keep_retrievable=True)
    r = Pl.plan(M, budget=budget, workers=workers)
    if r.plan is None:
        sys.exit(f"no plan: {r.stats.get('reason')}")
    s, actions = M.init, []
    for t, step in enumerate(r.plan):
        rows = check.to_pddl_steps(M, s, step)       # a carry to another spot: lift, carry, lower
        if rows is None:
            sys.exit(f"step {t}: no PDDL action for {[str(x) for x in step if check.to_pddl(M, s, x) is None]}")
        actions += rows
        for x in step:
            s = Mo.apply_act(M, s, x)
    errors = check.pddl_check(path, M, r.plan)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"env": path.stem, "cost": Pl.plan_cost(M, r.plan), "time": r.stats["time"],
                               "proved": r.stats.get("proved"), "pddl_errors": errors,
                               "minimal": [[f"{x.silo(M)} {x}" for x in st] for st in r.plan],
                               "actions": actions}, indent=1) + "\n")


def execute(data: dict, args):
    """In the simulator venv: run the PDDL plan with the skill silos."""
    sys.path.insert(0, str(HERE))
    import replan  # noqa: F401  (sets up the common and sim paths)
    import problem as P
    from replan import AlphaExecutor, fmt
    from run_pddl_plan import Grounding
    from sim.skills import BimanualRobot, Wait, run
    from smap import map_for
    from state import observe

    env = data["env"]
    problem = P.load_problem(env)
    task = P.make_task(problem, P.fluents(problem))
    by_name = {a.name: a for a in task.actions}
    steps = [[by_name[n] for n in step] for step in data["actions"]]
    smap = map_for(env)
    robot = BimanualRobot(smap["env"], viewer=args.viewer)
    g = Grounding(robot, smap)
    ex = AlphaExecutor(g, task)
    belief = P.fluents(problem)
    t_wall, off = time.time(), 0
    try:
        if args.viewer and args.hold:
            run(robot, Wait(args.hold))
        print("\nexecuting in MuJoCo")
        for t, step in enumerate(steps):
            skill = ex.step(step, P.ids(task, belief))
            t0 = robot.t
            done = run(robot, skill, timeout=skill.timeout + 5.0)
            run(robot, Wait(0.3))
            predicted = P.apply(task, belief, step)
            observed = observe(g, problem, predicted)
            diff = sorted(P.primary(observed) ^ P.primary(predicted))
            off += bool(diff) or not done
            note = ("" if done else "TIMEOUT ") + ("observed != predicted: " + " ".join(
                ("+" if a in observed else "-") + "(" + " ".join(a) + ")" for a in diff) if diff else "")
            print(f"{t:>3}  {fmt(task, step)} {robot.t - t0:5.1f} s  {note or 'ok'}", flush=True)
            belief = observed
        ok = P.goal_holds(problem, belief)
        print(f"\n{'SUCCESS' if ok else 'FAIL'} | {off} step(s) off the plan | {robot.t:.1f} s sim, "
              f"{time.time() - t_wall:.1f} s wall")
        if args.viewer:
            run(robot, Wait(args.linger))
    finally:
        robot.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("env", help="env1 .. env5 (a prefix of a task in pddl/tasks)")
    ap.add_argument("--plan", help="execute this plan file instead of planning now")
    ap.add_argument("--budget", type=float, default=60.0, help="CP-SAT time budget [s]")
    ap.add_argument("--workers", type=int, default=1, help="CP-SAT search workers")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--hold", type=float, default=0.0, help="with --viewer: seconds to hold before the first step")
    ap.add_argument("--linger", type=float, default=10.0, help="seconds to keep the viewer open at the end")
    ap.add_argument("--plan-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    logging.getLogger().setLevel(logging.WARNING)

    if args.plan_only:
        plan_only(args.env, args.budget, Path(args.out), args.workers)
        return
    if args.plan:
        path = Path(args.plan)
    else:
        path = OUT / f"{task_path(args.env).stem}.json"
        if not CPSAT_PY.exists():
            sys.exit(f"{CPSAT_PY} missing: python3 -m venv ~/.venvs/cpsat && ~/.venvs/cpsat/bin/pip install ortools "
                     "z3-solver")
        subprocess.run([str(CPSAT_PY), __file__, args.env, "--plan-only", "--out", str(path),
                        "--budget", str(args.budget), "--workers", str(args.workers)], check=True)
    data = json.loads(path.read_text())
    if "cost" in data:
        c = data["cost"]
        print(f"{data['env']}: CP-SAT plan, {c['steps']} joint steps ({len(data['actions'])} PDDL steps), duration "
              f"{c['duration']}, {data['time']:.2f} s, proved {data.get('proved')}, PDDL-valid {not data['pddl_errors']}")
        for t, step in enumerate(data["minimal"]):
            print(f"  {t:>2}: " + " || ".join(step))
    else:                       # a plain plan file (z3_smt/run.py or another planner): PDDL actions only
        data["env"] = data.get("env") or Path(data["task"]).stem
        print(f"{data['env']}: plan from {path.name} ({data.get('planner', '?')}), {len(data['actions'])} PDDL steps")
    execute(data, args)


if __name__ == "__main__":
    main()
