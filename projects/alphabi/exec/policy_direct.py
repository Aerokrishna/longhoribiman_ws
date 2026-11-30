#!/usr/bin/env python
"""Run the trained GNN (BC) policy closed loop in MuJoCo with no PDDL actions in between.

The step the policy picks goes straight to the skill silos (silo_exec.SiloExecutor), and the scene is read
straight into the model's state (silo_exec.observe). (This replaces policy_view.py, which translated each step into
PDDL actions for the PDDL executor.) Per decision:

    1. scene -> minimal-model state s (loc / hold / q from contacts and poses, ee from the last prediction)
    2. one forward pass: the best legal joint step y, skipping steps that revisit a state, cross the arms, or go to
       a node the scene map does not have
    3. y -> silos -> run in the sim
    4. compare the scene with the model's prediction; a difference, a timeout or a perturbation is an event

The task file (pddl/tasks/<env>.pddl) is only read for what the model is built from: objects, static facts
(reach, places, spots, push paths) and the goal; no domain, no grounding, no PDDL action.

    ~/.venvs/armos_ws/bin/python projects/alphabi/exec/policy_direct.py env1 --viewer
    ~/.venvs/armos_ws/bin/python projects/alphabi/exec/policy_direct.py env1 --viewer --hold 2 \\
        --perturb hand-at,right,mid:drop:h --perturb hand-at,right,handle-r:nudge:tray:0.03,-0.02,8
"""
from __future__ import annotations

import argparse
import logging
import time

from policy_common import crossing, key, load_net, load_task      # sets up the import paths

import graph as GR                                     # noqa: E402  (bc)
import model as Mo                                     # noqa: E402  (cpsat)
import train as TR                                     # noqa: E402  (bc)
from disturb import install                            # noqa: E402
from perturb import apply_sim, due, parse              # noqa: E402
from run_pddl_plan import Grounding                    # noqa: E402  (scene map -> poses, contact checks)
from silo_exec import SiloExecutor, diff, facts, observe, task_model   # noqa: E402
from sim.skills import BimanualRobot, Wait, run        # noqa: E402
from sim.skills.silos import Open                      # noqa: E402
from smap import map_for                               # noqa: E402
from state import adopt_loose, rereach                 # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("env", help="env1 .. env3 (a prefix of a task in pddl/tasks)")
    ap.add_argument("--run", default="v1_r3", help="trained model: alphabi/bc/out/<run>/model.pt")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--perturb", action="append", default=[], help="<when>:<move|remove|drop|nudge|block>:<obj>[:<where>], see perturb.py")
    ap.add_argument("--disturb", action="append", default=[], help="disturbance during skills, see disturb.py")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--hold", type=float, default=0.0, help="with --viewer: seconds to hold at the start and after "
                                                              "each perturbation")
    ap.add_argument("--linger", type=float, default=10.0, help="seconds to keep the viewer open at the end")
    args = ap.parse_args()
    logging.getLogger().setLevel(logging.WARNING)
    net = load_net(args.run, args.hidden, args.layers)
    env, problem = load_task(args.env)
    perturbs = sorted((parse(p) for p in args.perturb), key=lambda p: (p.after is None, p.after or 0))
    robot = BimanualRobot(map_for(env)["env"], viewer=args.viewer)
    g = Grounding(robot, map_for(env))
    install(robot, g, args.disturb)
    ex = SiloExecutor(g)
    blocked: list[tuple[str, str]] = []
    gone: set[int] = set()
    seen: set[str] = set()
    executed, events, net_ms, status, t_wall = 0, 0, [], None, time.time()

    def rebuild():
        """The model (and its static graph) after a new node (a loose item) or a blocked reach."""
        M = task_model(problem, blocked)
        return M, GR.Static(M)

    print(f"{env}: BC policy {args.run}, closed loop, model steps -> silos (no PDDL)"
          + (f", perturbations {', '.join(map(str, perturbs))}" if perturbs else ""))
    try:
        for p in [p for p in perturbs if p.after == 0]:
            b = apply_sim(p, robot, g, run, Open)
            blocked += [b] if b else []
            if p.kind == "shift":
                problem = rereach(g, problem, p.obj)
        if args.viewer and args.hold:
            run(robot, Wait(args.hold))
        problem = adopt_loose(g, problem)
        M, st = rebuild()
        s, missing = observe(g, M, M.init)
        while True:
            if missing:
                status = f"FAIL ({', '.join(missing)} off every place, e.g. on the floor)"
                break
            if Mo.goal_holds(M, s):
                status = "SUCCESS"
                break
            if executed >= args.max_steps:
                status = "FAIL (step budget)"
                break
            seen.add(key(s))

            # one forward pass: the best legal joint step
            t0 = time.perf_counter()
            y = TR.act(net, M, st, s, avoid=lambda y: not ex.supported(M, s, y)
                       or key(Mo.apply_step(M, s, y)) in seen or crossing(g, M, s, y))
            net_ms.append(1000 * (time.perf_counter() - t0))
            if y is None or not ex.supported(M, s, y):
                status = "FAIL (no executable step)"
                break

            # the joint step as silos, in the sim
            skill = ex.step(M, s, y)
            t0 = robot.t
            done = run(robot, skill, timeout=skill.timeout + 5.0)
            run(robot, Wait(0.3))
            predicted = Mo.apply_step(M, s, y)
            executed += 1

            fired = [p for k, p in enumerate(perturbs) if k not in gone and due(p, executed, facts(M, predicted))]
            gone |= {k for k, p in enumerate(perturbs) if p in fired}
            for p in fired:
                b = apply_sim(p, robot, g, run, Open)
                if b:
                    blocked.append(b)
            if fired and args.viewer and args.hold:
                run(robot, Wait(args.hold))
            new = adopt_loose(g, problem)                 # an item dropped between nodes gets a node of its own
            for p in fired:
                if p.kind == "shift":                     # a moved container: who reaches its openings now
                    new = rereach(g, new, p.obj)
            if new is not problem or any(p.kind == "block" for p in fired):
                problem = new
                M, st = rebuild()
            observed, missing = observe(g, M, predicted)
            d = diff(M, observed, predicted)
            why = ("perturbation " + ", ".join(map(str, fired)) if fired else
                   "timeout" if not done else
                   "observed != predicted: " + "; ".join(d) if d else None)
            silos = " ‖ ".join(f"{x.silo(M)} {x}" for x in sorted(y, key=str))
            print(f"{executed - 1:>3}  {silos:<58} {net_ms[-1]:5.1f} ms  {robot.t - t0:5.1f} s"
                  f"{'  EVENT ' + why if why else ''}", flush=True)
            if why is not None:
                events += 1
                seen.clear()           # the scene changed under the policy: earlier states may be needed again
            s = observed
        print(f"\n{status} | {executed} joint steps | {events} event(s) | policy {sum(net_ms) / max(len(net_ms), 1):.1f}"
              f" ms/decision | {robot.t:.1f} s sim, {time.time() - t_wall:.1f} s wall")
        if args.viewer:
            run(robot, Wait(args.linger))
    finally:
        robot.close()


if __name__ == "__main__":
    main()
