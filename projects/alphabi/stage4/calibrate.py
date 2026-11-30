#!/usr/bin/env python
"""Per-schema durations from the MuJoCo runs of exec/replan.py (exec/out/env*.json), for the outcome model and planner costs.

A step's measured time belongs to a schema only when every action in the step has that schema (a lockstep step
lasts as long as its longest action, so mixed steps are ambiguous). Schemas never measured alone get the average
seconds per domain cost unit times their domain cost.

Writes out/durations.json {schema: {mean, sd, n}} and out/costs.json {schema: ticks of 0.5 s}.

    python projects/alphabi/stage4/calibrate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECTS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_PROJECTS / "common"), str(_PROJECTS / "z3_smt")]   # problem, joint, pddl_ground; smt_planner

import json
from collections import defaultdict

import numpy as np

import problem as P
from abstract import TICK

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
RUNS = HERE.parent / "exec" / "out"   # replan.py logs


def main():
    seen = defaultdict(list)
    for f in sorted(RUNS.glob("env*__*.json")):
        for entry in json.loads(f.read_text())["log"]:
            schemas = {name[1:].split()[0] for name in entry["actions"]}
            if len(schemas) == 1 and entry["event"] is None:
                seen[schemas.pop()].append(entry["sim_s"])
    unit = np.mean([np.mean(v) / P.DOMAIN.schemas[s].cost for s, v in seen.items()])
    dur = {}
    for s, schema in P.DOMAIN.schemas.items():
        v = seen.get(s)
        if v:
            dur[s] = {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v)) if len(v) > 1 else 0.1 * np.mean(v), 2),
                      "n": len(v)}
        else:
            dur[s] = {"mean": round(float(unit * schema.cost), 2), "sd": round(float(0.15 * unit * schema.cost), 2), "n": 0}
    costs = {s: max(1, round(d["mean"] / TICK)) for s, d in dur.items()}
    (OUT / "durations.json").write_text(json.dumps(dur, indent=1) + "\n")
    (OUT / "costs.json").write_text(json.dumps(costs, indent=1) + "\n")
    print(f"{'schema':<26}{'mean s':>8}{'sd':>6}{'n':>4}{'ticks':>7}{'domain':>8}")
    for s, d in dur.items():
        print(f"{s:<26}{d['mean']:>8.2f}{d['sd']:>6.2f}{d['n']:>4}{costs[s]:>7}{P.DOMAIN.schemas[s].cost:>8}")


if __name__ == "__main__":
    main()
