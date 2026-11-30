#!/usr/bin/env python
"""One DAgger round: roll out a trained policy (greedy) on training tasks, collect the states it visits that the data
does not have yet, label them with the CP-SAT teacher (optimal plan from that state → every optimal first step),
and write them to data/dagger<round>.jsonl in the same format as data.py. Training on them teaches the policy to
recover from its own mistakes (the states the teacher's trajectories never reach).

    python bc/dagger.py --model v1_r0 --round 1 --splits train1 train --tasks 600 -j 10
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import torch

import train as TR
import model as Mo
import planner as Pl
from net import Net


def visited(net, rec, known: set) -> tuple[list[dict], bool]:
    """Distinct non-goal states of a greedy rollout that are not in `known`."""
    M, st = TR.task_model(rec)
    s, out, seen = M.init, [], set()
    limit = 2 * rec["T"] + 10
    for _ in range(limit):
        if Mo.goal_holds(M, s):
            return out, True
        key = json.dumps(Mo.state_to_json(s), sort_keys=True)
        if key not in seen and key not in known:
            out.append(Mo.state_to_json(s))
        seen.add(key)
        y = TR.act(net, M, st, s)
        if y is None:
            break
        s = Mo.apply_step(M, s, y)
    return out, Mo.goal_holds(M, s)


def label_state(job) -> dict | None:
    pddl, sj, k, budget = job
    M = Mo.convert(TR.parse_problem(pddl), keep_retrievable=True)
    Ms = Mo.with_init(M, Mo.state_from_json(sj))
    r = Pl.plan(Ms, budget=budget)
    if r.plan is None or not r.stats.get("T_star_proved") or not all(r.stats.get("proved", {}).values()):
        return None
    c = Pl.plan_cost(Ms, r.plan)
    if c["steps"] == 0:
        return None
    labs, complete = Pl.first_steps(Ms, c["steps"], c["duration"], c["energy"], k=k, budget=budget)
    if frozenset(r.plan[0]) not in labs:
        labs.append(frozenset(r.plan[0]))
    return {"state": sj, "labels": [Mo.step_to_json(y) for y in labs], "complete": complete,
            "ctg": [c["steps"], c["duration"], c["energy"]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--splits", nargs="*", default=["train1", "train"])
    ap.add_argument("--tasks", type=int, default=600, help="tasks per split (random sample)")
    ap.add_argument("-k", type=int, default=16)
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("-j", "--jobs", type=int, default=10)
    ap.add_argument("--name", default="dagger", help="output data/<name><round>.jsonl")
    args = ap.parse_args()
    torch.set_num_threads(1)
    net = Net()
    net.load_state_dict(torch.load(TR.OUT / args.model / "model.pt"))
    net.eval()
    rng = np.random.default_rng(args.round)
    known = {}
    for f in TR.DATA.glob("*.jsonl"):
        for l in f.read_text().splitlines():
            rec = json.loads(l)
            known.setdefault(rec["pddl"], set()).update(json.dumps(s["state"], sort_keys=True) for s in rec["states"])
    t0 = time.perf_counter()
    todo, recs, n_ok, n_roll = [], [], 0, 0
    for sp in args.splits:
        tasks = TR.load_tasks(sp)
        for i in rng.permutation(len(tasks))[:args.tasks]:
            rec = tasks[i]
            states, ok = visited(net, rec, known.get(rec["pddl"], set()))
            n_roll += 1
            n_ok += ok
            recs.append(rec)
            todo += [(len(recs) - 1, s) for s in states]
    print(f"round {args.round}: {n_roll} rollouts, {n_ok} successes, {len(todo)} new states "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)
    jobs = [(recs[i]["pddl"], s, args.k, args.budget) for i, s in todo]
    by_task: dict[int, list] = {}
    with Pool(args.jobs) as pool:
        for n, ((i, _), lab) in enumerate(zip(todo, pool.imap(label_state, jobs, chunksize=4)), 1):
            if lab is not None:
                by_task.setdefault(i, []).append(lab)
            if n % 500 == 0:
                print(f"  labelled {n}/{len(jobs)}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    out = TR.DATA / f"{args.name}{args.round}.jsonl"
    with out.open("w") as f:
        for i, states in by_task.items():
            rec = recs[i]
            f.write(json.dumps({"task": rec["task"], "family": rec["family"], "seed": rec["seed"],
                                "key": f"{args.name}{args.round}-{rec['key']}", "T": rec["T"], "D": rec["D"],
                                "E": rec["E"], "items": rec["items"], "pddl": rec["pddl"], "states": states}) + "\n")
    n = sum(len(v) for v in by_task.values())
    print(f"done: {n} labelled states from {len(by_task)} tasks → {out.name} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
