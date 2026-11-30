#!/usr/bin/env python
"""Label generated tasks with the CP-SAT teacher. One JSON line per task in data/<split>.jsonl:

    task, family, seed, T, D, E (optimal steps / lockstep duration / energy), pddl (the task, to rebuild the model),
    states: [{t, state, labels (every lexicographically optimal first joint step, up to k), complete, ctg}]

States are those along one optimal plan (every suffix of an optimal plan is optimal, so its costs bound the
enumeration at each state). Tasks whose plan is not proved optimal in all three costs are skipped. Test splits can
be written without labels (--no-labels): only T*, D*, E* and the task, for rollouts.

    python bc/data.py --split train --per-family 150 -j 10
    python bc/data.py --split more --per-family 20 --no-labels
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import tasks as TK

import model as Mo                     # noqa: E402  (projects/cpsat, on the path via tasks)
import planner as Pl                   # noqa: E402
from pddl_ground import parse_problem  # noqa: E402

DATA = TK.HERE / "data"


def label(job) -> dict | None:
    family, seed, labels, k, budget = job
    t0 = time.perf_counter()
    pr, meta, text, key = TK.build(family, seed)
    M = Mo.convert(parse_problem(text), keep_retrievable=True)
    r = Pl.plan(M, budget=budget)
    if r.plan is None or not all(r.stats.get("proved", {}).values()) or not r.stats.get("T_star_proved"):
        return {"skip": f"{family}-{seed}", "reason": "no plan or not proved"}
    cost = Pl.plan_cost(M, r.plan)
    rec = {"task": f"{family}-{seed}", "family": meta.get("family", family), "seed": seed, "key": key, "T": cost["steps"],
           "D": cost["duration"], "E": cost["energy"], "items": meta["items"], "pddl": text, "states": []}
    if labels:
        s = M.init
        for t, step in enumerate(r.plan):
            c = Pl.plan_cost(M, r.plan[t:])
            labs, complete = Pl.first_steps(Mo.with_init(M, s), c["steps"], c["duration"], c["energy"], k=k,
                                            budget=budget)
            if frozenset(step) not in labs:
                labs.append(frozenset(step))
            rec["states"].append({"t": t, "state": Mo.state_to_json(s), "labels": [Mo.step_to_json(y) for y in labs],
                                  "complete": complete, "ctg": [c["steps"], c["duration"], c["energy"]]})
            s = Mo.apply_step(M, s, step)
        assert Mo.goal_holds(M, s)
    rec["time"] = round(time.perf_counter() - t0, 2)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=list(TK.SPLITS), required=True)
    ap.add_argument("--per-family", type=int, default=100)
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("-k", type=int, default=16, help="max optimal first steps per state")
    ap.add_argument("--budget", type=float, default=60.0, help="CP-SAT budget per solve [s]")
    ap.add_argument("-j", "--jobs", type=int, default=10)
    args = ap.parse_args()
    families, seed0 = TK.SPLITS[args.split]
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / f"{args.split}.jsonl"
    done = {json.loads(l)["task"] for l in out.read_text().splitlines()} if out.exists() else set()
    seen_keys = set()
    for other in DATA.glob("*.jsonl"):           # no task twice across splits
        if other != out:
            seen_keys |= {json.loads(l)["key"] for l in other.read_text().splitlines()}
    jobs = []
    for fam in families:
        for seed in range(seed0, seed0 + args.per_family):
            if f"{fam}-{seed}" not in done and TK.build(fam, seed)[3] not in seen_keys:
                jobs.append((fam, seed, not args.no_labels, args.k, args.budget))
    print(f"{args.split}: {len(jobs)} tasks to label ({len(done)} already in {out.name})", flush=True)
    t0, n_ok, n_states = time.perf_counter(), 0, 0
    keys = set()
    with Pool(args.jobs) as pool, out.open("a") as f:
        for i, rec in enumerate(pool.imap_unordered(label, jobs), 1):
            if rec is None or "skip" in rec:
                print(f"  skip {rec and rec['skip']}", flush=True)
                continue
            if rec["key"] in keys:
                continue
            keys.add(rec["key"])
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_ok += 1
            n_states += len(rec["states"])
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  kept {n_ok}  states {n_states}  {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"done: {n_ok} tasks, {n_states} labelled states, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
