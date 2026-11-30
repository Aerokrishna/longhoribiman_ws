#!/usr/bin/env python
"""Z3 planning with event-triggered replanning, executed in MuJoCo.

Plan once with the Z3 joint-action planner (projects/z3_smt), then run the plan one joint step at a time with the skill
silos (lockstep, the executor of sim/scripts/run_pddl_plan.py). After every step the full symbolic state is read
back from the scene (state.observe). Replanning happens only on an event:
    - the observed state differs from the state the plan predicted (a failure, or a perturbation),
    - a skill timed out,
    - a perturbation fired (also a blocked reachability, which the scene does not show),
    - the plan ran out before the goal holds.
Otherwise the current plan continues: the symbolic state only changes at step boundaries, so replanning on a timer
would add nothing.

    python projects/alphabi/exec/replan.py env4                                  # nominal
    python projects/alphabi/exec/replan.py env4 --perturb 2:move:basket:b-l      # basket moved after step 2
    python projects/alphabi/exec/replan.py env1 --perturb 3:move:p:pick-l --viewer
    python projects/alphabi/exec/replan.py env3 --objective duration --costs projects/alphabi/stage4/out/costs.json

Writes out/<env>__<tag>.json: per-step log (actions, sim time, event), replans, Z3 time, makespan, success.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "projects" / "common"), str(ROOT / "sim" / "scripts"), str(ROOT)]

import numpy as np                                                          # noqa: E402

import joint                                                                # noqa: E402
import problem as P                                                         # noqa: E402
from disturb import install                                                 # noqa: E402
from perturb import apply_sim, due, parse                                        # noqa: E402
from run_pddl_plan import HOVER, SLOW, Call, Executor, Grounding, up        # noqa: E402
from sim.skills import BimanualRobot, Wait, run                             # noqa: E402
from sim.skills.silos import Close, MoveTo, Open, Push, Sequence            # noqa: E402
from smap import map_for                                                    # noqa: E402
from state import adopt_loose, observe, rereach                                          # noqa: E402

joint.SILO["release-into-container"] = "σ3"
RIM_CLEAR = 0.01         # a dropped item's bottom is this far above the container's rim [m]
RETREAT = 0.06           # after pushing a container, back off this far before lifting [m]


class AlphaExecutor(Executor):
    """run_pddl_plan's executor plus containers: hover / drop over a container, push it from behind its wall."""

    def _container_at(self, state, region: str) -> str | None:
        o = self._item_at(state, region)
        return o if o is not None and self.g.items[o].get("container") else None

    def drop_pose(self, arm: str, item: str, c: str):
        p, _ = self.g.robot.body_pose(c)
        centre = p + np.array([0.0, 0.0, self.g.items[c]["half"][2] + self.g.rest_z(item) + RIM_CLEAR])
        return self.g.carry(arm, centre)

    def move_goal(self, arm: str, region: str, state):
        c = self._container_at(state, region)
        if c is not None:
            held = self._held_item(state, arm)
            if held is not None:
                return lambda rb: up(self.drop_pose(arm, held, c), HOVER)
            return lambda rb: up(self.g.push_start(c, region), HOVER)
        return super().move_goal(arm, region, state)

    def skill(self, action, state):
        g, a = self.g, action.args
        if action.schema == "release-into-container":
            arm, item, c = a[0], a[1], a[2]
            return Sequence(MoveTo(arm, lambda rb: self.drop_pose(arm, item, c), lin_vel=SLOW), Open(arm),
                            Call(lambda rb: g.held.pop(arm, None)),
                            MoveTo(arm, lambda rb: up(rb.target[arm], HOVER)))
        if action.schema == "push" and g.items[a[1]].get("container"):
            arm, c, frm, to = a
            d = g.push_dir(frm)
            target = g.site(to)
            reached = lambda rb: float((rb.body_pose(c)[0] - target)[:2] @ d[:2]) >= -0.005
            dist = float(np.linalg.norm((target - g.site(frm))[:2])) + 0.03
            back = lambda rb: (rb.target[arm][0] - RETREAT * d, rb.target[arm][1])
            return Sequence(Close(arm), MoveTo(arm, lambda rb: g.push_start(c, frm), lin_vel=SLOW),
                            Push(arm, d, dist, until=reached), MoveTo(arm, back, lin_vel=SLOW),
                            MoveTo(arm, lambda rb: up(rb.target[arm], HOVER)), Open(arm))
        return super().skill(action, state)


def fmt(task, step) -> str:
    row = joint.table(task, [step])[0] if task is not None else {}
    return "  ".join(f"{row.get(arm, '-'):<44}" for arm in task.arms)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("env", help="scene in sim/envs/optimality_benchmark, or a prefix (env1, env4, ...)")
    ap.add_argument("--perturb", action="append", default=[], help="<after>:<move|remove|block>:<obj>[:<where>]")
    ap.add_argument("--objective", choices=["steps", "duration"], default="steps")
    ap.add_argument("--costs", help="JSON {schema: cost} that replaces the domain's action costs")
    ap.add_argument("--disturb", action="append", default=[], help="disturbance during skills, see disturb.py "
                    "(slip|obj|dist, bounce|obj|v, miss|arm, drift|obj|v|t=..)")
    ap.add_argument("--max-steps", type=int, default=60, help="give up after this many executed joint steps")
    ap.add_argument("--tag", default=None, help="name of the output file (default: from the perturbations)")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--linger", type=float, default=10.0, help="seconds to keep the viewer open at the end")
    ap.add_argument("--hold", type=float, default=0.0,
                    help="with --viewer: seconds to hold at the start and after each perturbation")
    args = ap.parse_args()
    logging.getLogger().setLevel(logging.WARNING)

    problem = P.load_problem(args.env)
    env = next(p.stem for p in sorted(P.TASKS.glob(f"{args.env}*.pddl")))
    smap = map_for(env)
    costs = json.loads(Path(args.costs).read_text()) if args.costs else None
    perturbs = sorted((parse(s) for s in args.perturb), key=lambda p: (p.after is None, p.after or 0))
    tag = args.tag or ("__".join([str(p).replace(":", "-") for p in perturbs] +
                                 [d.replace("|", "-") for d in args.disturb]) or "nominal")

    robot = BimanualRobot(smap["env"], viewer=args.viewer)
    g = Grounding(robot, smap)
    install(robot, g, args.disturb)
    ex = AlphaExecutor(g, None)
    blocked: list[tuple[str, str]] = []
    gone: set[int] = set()         # perturbations already fired
    log, events, z3_time, t_wall = [], 0, 0.0, time.time()

    def replan(belief, why):
        nonlocal z3_time
        task = P.make_task(problem, belief, blocked, costs)
        plan, stats = P.solve(task, args.objective)
        z3_time += stats["time"]
        print(f"  [plan] {why}: {'no plan' if plan is None else f'{len(plan)} steps'} ({stats['time']:.2f} s Z3)",
              flush=True)
        return task, plan

    try:
        for p in [p for p in perturbs if p.after == 0]:
            b = apply_sim(p, robot, g, run, Open)
            blocked += [b] if b else []
        if args.viewer and args.hold:
            run(robot, Wait(args.hold))
        belief = observe(g, problem, P.fluents(problem))
        task, plan = replan(belief, "initial")
        i, executed, status = 0, 0, None
        while status is None:
            if P.goal_holds(problem, belief):
                status = "SUCCESS"
                break
            if plan is None:
                status = "FAIL (no plan)"
                break
            if executed >= args.max_steps:
                status = "FAIL (step budget)"
                break
            if i >= len(plan):
                task, plan = replan(belief, "plan ran out")
                i, events = 0, events + 1
                continue
            step = plan[i]
            ex.task = task
            skill = ex.step(step, P.ids(task, belief))
            t0 = robot.t
            done = run(robot, skill, timeout=skill.timeout + 5.0)
            run(robot, Wait(0.3))
            executed += 1
            predicted = P.apply(task, belief, step)
            fired = [p for k, p in enumerate(perturbs) if k not in gone and due(p, executed, predicted)]
            gone |= {k for k, p in enumerate(perturbs) if p in fired}
            for p in fired:
                b = apply_sim(p, robot, g, run, Open)
                blocked += [b] if b else []
                if p.kind == "shift":
                    problem = rereach(g, problem, p.obj)
            if fired and args.viewer and args.hold:
                run(robot, Wait(args.hold))
            problem = adopt_loose(g, problem)        # an item dropped between regions gets a region of its own
            observed = observe(g, problem, predicted)
            diff = sorted(P.primary(observed) ^ P.primary(predicted))
            why = ("perturbation " + ", ".join(map(str, fired)) if fired else
                   "timeout" if not done else
                   "observed != predicted: " + " ".join(("+" if a in observed else "-") + "(" + " ".join(a) + ")"
                                                         for a in diff) if diff else None)
            print(f"{executed - 1:>3}  {fmt(task, step)} {robot.t - t0:5.1f} s{'  EVENT ' + why if why else ''}",
                  flush=True)
            log.append({"step": executed - 1, "actions": [a.name for a in step], "sim_s": round(robot.t - t0, 2),
                        "event": why})
            belief = observed
            if why is not None:
                events += 1
                task, plan = replan(belief, why)
                i = 0
            else:
                i += 1
        summary = {"env": env, "tag": tag, "objective": args.objective, "perturbations": [str(p) for p in perturbs],
                   "status": status, "success": status == "SUCCESS", "steps": executed, "events": events,
                   "replans": events, "sim_makespan_s": round(robot.t, 2), "z3_s": round(z3_time, 2),
                   "makespan_with_planning_s": round(robot.t + z3_time, 2),
                   "wall_s": round(time.time() - t_wall, 1), "log": log}
        print(f"\n{status} | {executed} steps, {events} replans | sim {robot.t:.1f} s + Z3 {z3_time:.1f} s")
        out = HERE / "out" / f"{env}__{tag}.json"
        out.write_text(json.dumps(summary, indent=1) + "\n")
        print(f"-> {out.relative_to(ROOT)}")
        if args.viewer:
            run(robot, Wait(args.linger))
    finally:
        robot.close()


if __name__ == "__main__":
    main()
