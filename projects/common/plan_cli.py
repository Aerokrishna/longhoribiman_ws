"""Shared command line of the Boolean-PDDL planners: Z3 (projects/z3_smt) and Dijkstra (projects/search_based).

Called through z3_smt/run.py (default planner smt) or search_based/run.py (default planner oracle):

    python projects/z3_smt/run.py env2                              # SMT planner, fewest joint steps
    python projects/z3_smt/run.py env3 --objective duration --planner both
    python projects/z3_smt/run.py env3 --sequential                 # baseline: one action per step (no parallel arms)
    python projects/search_based/run.py env2                        # Dijkstra over joint states
    python projects/search_based/run.py all --planner both          # every task, SMT vs. oracle: MATCH / MISMATCH

Writes <planner folder>/out/<task>__<planner>__<objective>[__seq].{plan,json}: a sequential PDDL plan
(VAL-readable) and the joint plan with silo labels.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from pathlib import Path

from joint import format_plan, plan_cost, table, to_plan_file, validate
from pddl_ground import load

PROJECTS = Path(__file__).resolve().parents[1]
PDDL = str(PROJECTS.parent / "pddl")
DOMAIN = os.path.join(PDDL, "domains", "bimanual_silos.pddl")
FOLDER = {"smt": "z3_smt", "oracle": "search_based"}       # planner -> its project folder (code and out/)
PLANNERS = list(FOLDER)


def planner(which: str):
    """The plan() function of a planner, imported only when it is used."""
    sys.path.insert(0, str(PROJECTS / FOLDER[which]))
    if which == "smt":
        import smt_planner
        return smt_planner.plan
    import oracle
    return oracle.plan


def resolve(name: str) -> list[str]:
    if name == "all":
        return sorted(glob.glob(os.path.join(PDDL, "tasks", "*.pddl")))
    if os.path.exists(name):
        return [name]
    hits = sorted(glob.glob(os.path.join(PDDL, "tasks", f"{name}*.pddl")))
    if not hits:
        sys.exit(f"no task matches {name!r} in {os.path.join(PDDL, 'tasks')}")
    return hits


def run(problem_path: str, args) -> bool:
    task = load(args.domain, problem_path)
    name = os.path.splitext(os.path.basename(problem_path))[0]
    print(f"\n=== {name}  ({len(task.atoms)} fluent atoms, {len(task.actions)} ground actions, "
          f"arms {', '.join(task.arms)})")
    planners = list(PLANNERS) if args.planner == "both" else [args.planner]
    results = {}
    for which in planners:
        extra = {"budget": args.budget, "min_T": args.min_T} if which == "smt" else {}
        plan, stats = planner(which)(task, args.objective, args.sequential, verbose=args.verbose, **extra)
        mode = f"{which}, objective {args.objective}" + (", sequential" if args.sequential else "")
        if plan is None:
            print(f"\n[{mode}] no plan  {stats}")
            results[which] = None
            continue
        cost = plan_cost(plan)
        errors = validate(task, plan)
        results[which] = cost
        print(f"\n[{mode}]  steps {cost['steps']}  duration {cost['duration']}  energy {cost['energy']}  "
              f"time {stats['time']:.2f} s  valid {'yes' if not errors else 'NO'}")
        if which == "smt" and stats.get("T_star"):
            if stats["T_star_proved"]:
                print(f"  optimal step count: UNSAT at T={stats['T_star'] - 1}, SAT at T={stats['T_star']}")
            else:
                print(f"  step count NOT proved optimal: search started at T={args.min_T} (--min-T)")
            if not stats["costs_proved_at_T_star"]:
                print(f"  tie-break costs at T={stats['T_star']} NOT proved minimal (budget {args.budget:g} s)")
            if "T_checked_up_to" in stats:
                print(f"  {args.objective}: no cheaper plan up to T={stats['T_checked_up_to']}, a cheaper one would need "
                      f"T <= {stats['T_needed']}: {'PROVED optimal' if stats['proved_optimal'] else 'NOT proved (budget)'}")
        if which == "oracle":
            print(f"  expanded {stats['expanded']} joint states, saw {stats['seen']}")
        for e in errors:
            print("  !", e)
        print(format_plan(task, plan))

        out = args.out or str(PROJECTS / FOLDER[which] / "out")
        os.makedirs(out, exist_ok=True)
        stem = os.path.join(out, f"{name}__{which}__{args.objective}" + ("__seq" if args.sequential else ""))
        with open(stem + ".plan", "w") as f:
            f.write(to_plan_file(plan))
        with open(stem + ".json", "w") as f:
            json.dump({"task": name, "planner": which, "objective": args.objective, "sequential": args.sequential,
                       "cost": cost, "valid": not errors, "errors": errors,
                       "steps": [{arm: cell for arm, cell in row.items()} for row in table(task, plan)],
                       "actions": [[a.name for a in step] for step in plan],
                       "stats": {k: v for k, v in stats.items() if k != "horizons"}}, f, indent=1, ensure_ascii=False)

    if len(results) == 2:
        a, b = results["smt"], results["oracle"]
        order = [k for k in ("steps", "duration", "energy") if k == args.objective] + \
                [k for k in ("steps", "duration", "energy") if k != args.objective]
        key = lambda c: tuple(c[k] for k in order) if c else None
        same = key(a) == key(b)
        print(f"\nsmt vs. oracle cost {key(a)} vs. {key(b)} ({'/'.join(order)}): {'MATCH' if same else 'MISMATCH'}")
        return same
    return all(results.values())


def main(default_planner: str = "smt"):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", help="task file, a prefix of one in pddl/tasks (env1, env2, ...), or 'all'")
    ap.add_argument("--domain", default=DOMAIN)
    ap.add_argument("--planner", choices=["smt", "oracle", "both"], default=default_planner)
    ap.add_argument("--objective", choices=["steps", "duration", "energy"], default="steps")
    ap.add_argument("--sequential", action="store_true", help="at most one action per step (baseline)")
    ap.add_argument("--budget", type=float, default=120.0,
                    help="seconds for searching horizons beyond the least one (duration / energy objectives)")
    ap.add_argument("--min-T", type=int, default=0, help="first horizon to try; below it nothing is proved")
    ap.add_argument("--out", help="output folder (default: out/ of the planner's project folder)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    ok = all([run(p, args) for p in resolve(args.task)])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
