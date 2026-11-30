#!/usr/bin/env python
"""CP-SAT plans of the four YCB benchmark tasks -> exec/plans/<env>.json (for run_sim.py --plan).

Run with OR-Tools (the dqn env): env -u PYTHONNOUSERSITE ~/miniconda3/envs/dqn/bin/python projects/minimal/exec/plans.py [env ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import envs as E                                       # noqa: E402

import cpsat as C                                      # noqa: E402
from task import step_to_json                          # noqa: E402


def main():
    out = HERE / "plans"
    out.mkdir(exist_ok=True)
    only = sys.argv[1:]
    for env, build in E.ENVS.items():
        if only and env not in only:
            continue
        T = build()
        r = C.plan(T, budget=300, workers=4)
        if not r.plan:
            print(f"{env}: no plan ({r.stats.get('reason')})")
            continue
        (out / f"{env}.json").write_text(json.dumps({"task": T.name, "T_star": r.stats["T_star"],
                                                     "proved": r.stats["proved"],
                                                     "plan": [step_to_json(y) for y in r.plan]}, indent=1))
        print(f"{env}: {len(r.plan)} steps, proved {r.stats['proved']}")


if __name__ == "__main__":
    main()
