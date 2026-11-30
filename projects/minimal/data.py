#!/usr/bin/env python
"""Label generated tasks with the CP-SAT teacher. One JSON line per solved task in data/<split>.jsonl:

    task, family, seed, categories, T (optimal joint steps), A (arm actions), task_json, examples

Examples of a task:
    lockstep   every state along one optimal plan: {t, state, free: null, labels, complete, ctg}
               labels = every optimal first joint step from that state (fewest steps, then fewest arm actions),
               up to k; ctg = remaining optimal steps
    async      for a share of those states (--async-share): one arm's action of the plan step is taken as already
               running (applied to the state), and the other arm, `free`, chooses alone: {t, state, free: arm,
               labels, complete, ctg}. labels = its best single actions, or the empty step (wait), from a plan in
               which the busy arm does nothing in the first step.
Tasks without a plan proved optimal within the budget are skipped (also tasks with no solution). --no-labels
writes only T, A and the task (for rollouts on test splits).

    python data.py --split train -j 6
    python data.py --split more --no-labels -j 6
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from multiprocessing import Pool
from pathlib import Path

import cpsat as C
import generator as G
import rules as R
import splits as S
from task import other, state_to_json, step_to_json, task_to_json

DATA = Path(__file__).resolve().parent / "data"


def label(job) -> dict:
    family, seed, labels, k, budget, async_share, no_proof = job
    t0 = time.perf_counter()
    T = G.build(family, seed)
    r = C.plan(T, budget=budget)
    if r.plan is None or not r.plan or not (no_proof or r.stats.get("proved")):
        return {"skip": T.name, "family": family, "reason": r.stats.get("reason", "not proved or empty plan")}
    cost = C.plan_cost(r.plan)
    rec = {"task": T.name, "family": family, "seed": seed, "categories": T.meta["categories"], "T": cost["steps"],
           "A": cost["actions"], "objects": T.meta["objects"], "task_json": task_to_json(T), "examples": []}
    rec["proved"] = bool(r.stats.get("proved"))
    if labels and no_proof:                       # best plan within the budget: its step is the one label per state
        s = T.init
        for t, step in enumerate(r.plan):
            rec["examples"].append({"t": t, "state": state_to_json(s), "free": None, "complete": False,
                                    "labels": [step_to_json(step)], "ctg": len(r.plan) - t})
            s = R.apply_step(T, s, step)
        assert R.goal_holds(T, s)
    elif labels:
        rng = random.Random(seed)
        s = T.init
        for t, step in enumerate(r.plan):
            c = C.plan_cost(r.plan[t:])
            Ts = T.with_init(s)
            labs, complete = C.first_steps(Ts, c["steps"], c["actions"], k=k, budget=budget / 2)
            if step not in labs:
                labs.append(step)
            rec["examples"].append({"t": t, "state": state_to_json(s), "free": None, "complete": complete,
                                    "labels": [step_to_json(y) for y in labs], "ctg": c["steps"]})
            singles = sorted((x for x in step if x.kind != "hold" and len(x.arms) == 1), key=str)
            if singles and rng.random() < async_share:
                xb = rng.choice(singles)                      # the busy arm's running action
                b, s1 = xb.arms[0], R.apply(T, s, xb)
                if not R.goal_holds(T, s1):
                    T1 = T.with_init(s1)
                    r1 = C.plan(T1, budget=budget / 2, H0=c["steps"], idle0=b)
                    if r1.plan and r1.stats.get("proved"):
                        c1 = C.plan_cost(r1.plan)
                        labs1, comp1 = C.first_steps(T1, c1["steps"], c1["actions"], k=k, budget=budget / 2, idle0=b)
                        if r1.plan[0] not in labs1:
                            labs1.append(r1.plan[0])
                        rec["examples"].append({"t": t, "state": state_to_json(s1), "free": other(b),
                                                "complete": comp1, "labels": [step_to_json(y) for y in labs1],
                                                "ctg": c1["steps"]})
            s = R.apply_step(T, s, step)
        assert R.goal_holds(T, s)
    rec["time"] = round(time.perf_counter() - t0, 2)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=list(S.SPLITS), required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of the split's task counts")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("-k", type=int, default=8, help="max optimal first steps per state")
    ap.add_argument("--budget", type=float, default=60.0, help="CP-SAT budget per task plan [s]")
    ap.add_argument("--async-share", type=float, default=0.3)
    ap.add_argument("--extra", type=float, default=1.15, help="seeds tried per wanted task (some have no solution)")
    ap.add_argument("-j", "--jobs", type=int, default=6)
    ap.add_argument("--name", help="output file name (default: the split)")
    ap.add_argument("--no-proof", action="store_true",
                    help="keep CP-SAT's best plan within the budget even if not proved optimal; label each state "
                         "with the plan's step only (large tasks)")
    args = ap.parse_args()
    quota, seed0 = S.SPLITS[args.split]
    want = {f: max(1, round(n * args.scale)) for f, n in quota.items()}
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / f"{args.name or args.split}.jsonl"
    have: dict = {}
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            rec = json.loads(line)
            have[rec["family"]] = have.get(rec["family"], 0) + 1
            done.add(rec["task"])
    skipped = out.with_suffix(".skipped")
    done |= set(skipped.read_text().split()) if skipped.exists() else set()
    jobs = []
    for f, n in want.items():
        tried = [seed0 + i for i in range(math.ceil(n * args.extra) + 3)]
        jobs += [(f, seed, not args.no_labels, args.k, args.budget, args.async_share, args.no_proof) for seed in tried
                 if f"{f}-{seed}" not in done]
    random.Random(0).shuffle(jobs)
    print(f"{args.split}: want {sum(want.values())} tasks, have {sum(have.values())}, {len(jobs)} seeds to try",
          flush=True)
    t0, n_ex, n_skip = time.perf_counter(), 0, 0
    with Pool(args.jobs) as pool, out.open("a") as f, skipped.open("a") as fs:
        for i, rec in enumerate(pool.imap_unordered(label, jobs, chunksize=1), 1):
            if "skip" in rec:
                n_skip += 1
                fs.write(rec["skip"] + "\n")
                fs.flush()
            elif have.get(rec["family"], 0) < want[rec["family"]]:
                have[rec["family"]] = have.get(rec["family"], 0) + 1
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n_ex += len(rec["examples"])
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  kept {sum(have.values())}/{sum(want.values())}  skipped {n_skip}  "
                      f"new examples {n_ex}  {time.perf_counter() - t0:.0f} s", flush=True)
            if all(have.get(q, 0) >= n for q, n in want.items()):
                pool.terminate()
                break
    print(f"done: {dict(have)}  new examples {n_ex}  skipped {n_skip}  {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
