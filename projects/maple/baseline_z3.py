#!/usr/bin/env python
"""Baseline: Z3 + event-triggered replanning (projects/alphabi/exec/replan.py's loop) on the MAPLE task instances.

The initial state of instance i is the one SiloEnv.reset(10000 + i) gives, the seeds of MAPLE's evaluation episodes
(train.py EVAL_SEED0), so the two are compared on the same instances. Z3 plans on the symbolic state observed from
MuJoCo, the plan runs one lockstep joint step at a time with the silos, and it replans when the observed state differs
from the prediction, a skill times out, or the plan runs out. No perturbations.

    python projects/maple/baseline_z3.py t1 -n 20                          # fewest joint steps
    python projects/maple/baseline_z3.py t1 -n 20 --objective duration     # calibrated durations (alphabi costs)

Writes out/z3_<task>__<objective>.jsonl (one line per instance) and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "projects" / "alphabi" / "exec"))
sys.path.insert(0, str(ROOT / "projects" / "common"))

import problem as P                                              # noqa: E402  (common)
from replan import AlphaExecutor, Grounding                      # noqa: E402
from smap import map_for                                         # noqa: E402
from state import observe                                        # noqa: E402

import tasks as T                                                # noqa: E402  (maple)
from env import SiloEnv                                          # noqa: E402
from sim.skills import Wait, run                                 # noqa: E402
from train import EVAL_SEED0                                     # noqa: E402

SCENES = {"t1": "archive/env5_basket_relay"}   # in sim/envs/optimality_benchmark/archive
COSTS = ROOT / "projects" / "alphabi" / "stage4" / "out" / "costs.json"


def episode(env: SiloEnv, problem, smap, seed: int, objective: str, costs, max_steps: int = 40) -> dict:
    env.reset(seed)
    robot = env.robot
    g = Grounding(robot, smap)
    ex = AlphaExecutor(g, None)
    z3_time, events, executed, status, sketch = 0.0, 0, 0, None, []

    def replan(belief):
        nonlocal z3_time
        task = P.make_task(problem, belief, (), costs)
        plan, stats = P.solve(task, objective)
        z3_time += stats["time"]
        return task, plan

    belief = observe(g, problem, P.fluents(problem))
    initial = sorted(a for a in P.primary(belief) if a[0] in ("at", "in"))
    task, plan = replan(belief)
    i = 0
    while status is None:
        if P.goal_holds(problem, belief):
            status = "SUCCESS"
        elif plan is None:
            status = "FAIL (no plan)"
        elif executed >= max_steps or robot.t - env.t0 > 3 * env.task.budget:
            status = "FAIL (step budget)"
        elif i >= len(plan):
            task, plan = replan(belief)
            i, events = 0, events + 1
        else:
            step = plan[i]
            ex.task = task
            skill = ex.step(step, P.ids(task, belief))
            done = run(robot, skill, timeout=skill.timeout + 5.0)
            run(robot, Wait(0.3))
            executed += 1
            sketch.append([a.name for a in step])
            predicted = P.apply(task, belief, step)
            observed = observe(g, problem, predicted)
            changed = (not done) or bool(P.primary(observed) ^ P.primary(predicted))
            belief = observed
            if changed:
                events += 1
                task, plan = replan(belief)
                i = 0
            else:
                i += 1
    return {"seed": seed, "initial": initial, "status": status, "success": status == "SUCCESS",
            "makespan": round(robot.t - env.t0, 2), "steps": executed, "replans": events,
            "z3_s": round(z3_time, 2), "sketch": sketch}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=list(SCENES))
    ap.add_argument("-n", type=int, default=20, help="instances (seeds 10000 .. 10000 + n - 1)")
    ap.add_argument("--objective", choices=["steps", "duration"], default="steps")
    args = ap.parse_args()
    logging.getLogger().setLevel(logging.WARNING)

    scene = SCENES[args.task]
    problem = P.load_problem(scene)
    smap = map_for(scene)
    costs = json.loads(COSTS.read_text()) if args.objective == "duration" else None
    env = SiloEnv(T.make(args.task))
    assert env.task.scene == smap["env"], (env.task.scene, smap["env"])
    out = HERE / "out" / f"z3_{args.task}__{args.objective}.jsonl"
    out.parent.mkdir(exist_ok=True)
    rows = []
    with open(out, "w") as f:
        for i in range(args.n):
            w = time.time()
            rec = episode(env, problem, smap, EVAL_SEED0 + i, args.objective, costs)
            rec["wall_s"] = round(time.time() - w, 1)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            rows.append(rec)
            print(f"{i:>3} {rec['status']:<20} {rec['makespan']:6.1f} s  {rec['steps']} steps  "
                  f"{rec['replans']} replans  Z3 {rec['z3_s']:.1f} s  {rec['initial']}", flush=True)
    env.close()
    ok = [r for r in rows if r["success"]]
    print(f"\n{args.task} / {args.objective}: success {len(ok)}/{len(rows)}, makespan "
          f"{np.mean([r['makespan'] for r in ok]) if ok else float('nan'):.1f} s (successes), "
          f"Z3 {np.mean([r['z3_s'] for r in rows]):.1f} s / instance -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
