#!/usr/bin/env python
"""One DAgger round with perturbations and async decisions.

For each sampled training task the current policy is rolled out on the rules (greedy):
    - lockstep joint steps; with probability --p-async one arm's part of the chosen step is applied as already
      running and the other arm decides alone (as in the async training examples);
    - with probability --p-perturb per step the state is perturbed (perturb.py) and the rollout goes on from there;
    - a few states of the teacher's own plan are perturbed as well.
Every state reached that the data does not have yet is labelled by the CP-SAT teacher with the optimal first steps
from that state, and written to data/dagger<round>.jsonl in the format of data.py.
Also printed: the policy's success rate in these disturbed rollouts.

    python dagger.py --model m0 --round 1 --tasks 2500 -j 6
"""
from __future__ import annotations

import argparse
import json
import random
import time
from multiprocessing import Pool

import torch

import cpsat as C
import rules as R
import train as TR
from graph import Static
from net import Net
from perturb import perturb
from task import other, state_from_json, state_to_json, step_to_json, task_from_json

_net = None


def _init(model: str):
    global _net
    torch.set_num_threads(1)
    _net = Net()
    _net.load_state_dict(torch.load(TR.OUT / model / "model.pt"))
    _net.eval()


def collect(job) -> dict:
    """New (state, free arm) pairs from disturbed rollouts of one task."""
    rec, known, seed, p_perturb, p_async, cap = job
    rng = random.Random(seed)
    T = task_from_json(rec["task_json"])
    st = Static(T)
    known = set(known)
    out, perturbed = [], 0

    def add(s, free):
        key = json.dumps([state_to_json(s), free], sort_keys=True)
        if key not in known and len(out) < cap and not R.goal_holds(T, s):
            known.add(key)
            out.append((state_to_json(s), free))

    s = T.init
    limit = 2 * rec["T"] + 12
    for _ in range(limit):
        if R.goal_holds(T, s):
            break
        if rng.random() < p_perturb:
            s2 = perturb(T, s, rng)
            if s2 is not None and not R.goal_holds(T, s2):
                s, perturbed = s2, perturbed + 1
        add(s, None)
        cands = R.legal(T, s)
        if not cands:
            break
        y = TR.act(_net, st, s, cands)
        singles = sorted((x for x in y if x.kind != "hold" and len(x.arms) == 1), key=str)
        if singles and rng.random() < p_async:
            xb = rng.choice(singles)
            s1 = R.apply(T, s, xb)
            if R.goal_holds(T, s1):
                s = s1
                break
            a = other(xb.arms[0])
            add(s1, a)
            s = R.apply_step(T, s1, TR.act(_net, st, s1, R.legal_one(T, s1, a)))
        else:
            s = R.apply_step(T, s, y)
    ok = R.goal_holds(T, s)
    plan_states = [state_from_json(e["state"]) for e in rec["examples"] if e["free"] is None]
    for s0 in rng.sample(plan_states, min(2, len(plan_states))):       # perturbed teacher states
        s2 = perturb(T, s0, rng)
        if s2 is not None:
            add(s2, None)
    return {"task": rec["task"], "new": out, "success": ok, "perturbed": perturbed,
            "cat": "+".join(c[:5] for c in rec["categories"])}


def label_state(job):
    """The teacher's optimal first steps from one state (free: the arm that decides alone, or None)."""
    tj, sj, free, k, budget = job
    T = task_from_json(tj).with_init(state_from_json(sj))
    idle = other(free) if free else None
    r = C.plan(T, budget=budget, idle0=idle)
    if not r.plan or not r.stats.get("proved"):
        return None
    c = C.plan_cost(r.plan)
    labs, complete = C.first_steps(T, c["steps"], c["actions"], k=k, budget=budget / 2, idle0=idle)
    if r.plan[0] not in labs:
        labs.append(r.plan[0])
    return {"t": -1, "state": sj, "free": free, "complete": complete, "labels": [step_to_json(y) for y in labs],
            "ctg": c["steps"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="run whose model is rolled out")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--data", nargs="*", default=["train"], help="task files to roll out on")
    ap.add_argument("--tasks", type=int, default=2500)
    ap.add_argument("--cap", type=int, default=8, help="max new states per task")
    ap.add_argument("--p-perturb", type=float, default=0.15)
    ap.add_argument("--p-async", type=float, default=0.3)
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--budget", type=float, default=40.0)
    ap.add_argument("-j", "--jobs", type=int, default=6)
    args = ap.parse_args()
    t0 = time.perf_counter()
    recs = [r for name in args.data for r in TR.load_tasks(name)]
    known: dict = {}
    for p in sorted(TR.DATA.glob("*.jsonl")):                    # states already labelled, per task
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if "task" not in r or not r.get("examples"):           # test sets: no labelled states
                continue
            known.setdefault(r["task"], set()).update(
                json.dumps([e["state"], e["free"]], sort_keys=True) for e in r["examples"])
    random.Random(args.round).shuffle(recs)
    recs = recs[:args.tasks]
    jobs = [(r, sorted(known.get(r["task"], ())), 1000 * args.round + i, args.p_perturb, args.p_async, args.cap)
            for i, r in enumerate(recs)]
    with Pool(args.jobs, initializer=_init, initargs=(args.model,)) as pool:
        rolls = pool.map(collect, jobs, chunksize=8)
    cats: dict = {}
    for r in rolls:
        c = cats.setdefault(r["cat"], [0, 0])
        c[0] += r["success"]
        c[1] += 1
    n_new = sum(len(r["new"]) for r in rolls)
    print(f"round {args.round}: {len(rolls)} disturbed rollouts of {args.model}: success "
          f"{sum(r['success'] for r in rolls) / len(rolls):.3f}, {sum(r['perturbed'] for r in rolls)} perturbations, "
          f"{n_new} new states ({sum(1 for r in rolls for _, f in r['new'] if f)} async), "
          f"{time.perf_counter() - t0:.0f} s", flush=True)
    print("  success by category: " + ", ".join(f"{k} {a}/{n}" for k, (a, n) in sorted(cats.items())), flush=True)

    by_task = {r["task"]: r for r in recs}
    todo = [(by_task[r["task"]]["task_json"], sj, free, args.k, args.budget) for r in rolls for sj, free in r["new"]]
    owner = [r["task"] for r in rolls for _ in r["new"]]
    examples: dict = {}
    n_ok = 0
    with Pool(args.jobs) as pool:
        for i, ex in enumerate(pool.imap(label_state, todo, chunksize=4), 1):
            if ex is not None:
                examples.setdefault(owner[i - 1], []).append(ex)
                n_ok += 1
            if i % 1000 == 0 or i == len(todo):
                print(f"  labelled {i}/{len(todo)}  kept {n_ok}  {time.perf_counter() - t0:.0f} s", flush=True)
    out = TR.DATA / f"dagger{args.round}.jsonl"
    with out.open("w") as f:
        for task, exs in examples.items():
            r = by_task[task]
            f.write(json.dumps({**{k: r[k] for k in ("task", "family", "seed", "categories", "T", "A", "objects",
                                                      "task_json")}, "examples": exs}) + "\n")
    print(f"done: {out.name}: {len(examples)} tasks, {n_ok} labelled states "
          f"({len(todo) - n_ok} without a proved plan), {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
