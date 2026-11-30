#!/usr/bin/env python
"""Self-supervised training data without the CP-SAT teacher (after RoboCook, Shi et al. 2023, arXiv 2306.14447).

RoboCook samples random actions, rolls them through its dynamics model and trains a goal-conditioned policy on
(state, reached state) -> the sampled action. Here the dynamics are the exact rules (rules.py), and goals are many
steps away, so the recipe is extended with hindsight goals and plan clean-up that uses the rules only:

    1. scene     a generated task's scene (generator.build); its own goal is thrown away
    2. start     the initial state, or (--p-prefix) the state after a random prefix of 1-10 legal joint steps
    3. walk      L ~ U[--min-len, --max-len] random legal joint steps (R.legal): uniform, or with --novelty b
                 p(step) ~ exp(b * (new object placements - 2 * revisited state)) (count-based exploration)
    4. goal      hindsight: the object -> region / grasp point -> pose facts that differ between start and end
                 (objects in a hand left out); with prob --p-subset a random non-empty subset of them
    5. clean     (--raw skips this) truncate at the first state where the goal holds, cut state cycles,
                 greedy justification (drop a primitive and every later primitive that becomes illegal; keep the
                 drop if the goal still holds), then merge single-arm primitives into joint steps where legal
    6. label     every state of the cleaned plan: label = its step (one label, complete = False),
                 ctg = remaining steps (an upper bound, not the optimum)

Output: data/<out>.jsonl in the format of data.py, so train.py uses it unchanged.

    python selfsup.py --scenes train --walks 2 --out ss_train -j 10
    python selfsup.py --scenes train --walks 2 --out ss_raw --raw -j 10
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import generator as G
import rules as R
from task import ARMS, state_to_json, step_to_json, task_to_json

DATA = Path(__file__).resolve().parent / "data"


# ------------------------------------------------------------------------------------------------ plans
def legal_step(T, s, prims) -> bool:
    """prims (1 or 2 non-hold actions) form one legal joint step in s (same test as R.legal)."""
    if len(prims) == 1:
        return R.check(T, s, prims[0]) is None
    x, y = prims
    if len(x.arms) != 1 or len(y.arms) != 1 or x.arms == y.arms:
        return False
    if R.check(T, s, x) is not None or R.check(T, s, y) is not None:
        return False
    sx, sy = R.apply(T, s, x), R.apply(T, s, y)
    return R.check(T, sx, y) is None and R.check(T, sy, x) is None and R.apply(T, sx, y) == R.apply(T, sy, x)


def run(T, s, plan):
    """States along plan (list of primitive lists), or None if a step is illegal."""
    out = [s]
    for prims in plan:
        if not legal_step(T, s, prims):
            return None
        for x in sorted(prims, key=str):
            s = R.apply(T, s, x)
        out.append(s)
    return out


def holds(s, goal) -> bool:
    return all(s.loc.get(x) == r for x, r in goal.items())


def cut_cycles(states, plan):
    """Remove state cycles: if a state recurs, drop everything between its two visits."""
    S, P, idx = [states[0]], [], {states[0].key(): 0}
    for i, y in enumerate(plan):
        k = states[i + 1].key()
        if k in idx:                                  # back at S[j]: forget the loop
            j = idx[k]
            for s_ in S[j + 1:]:
                del idx[s_.key()]
            S, P = S[:j + 1], P[:j]
        else:
            idx[k] = len(S)
            S.append(states[i + 1])
            P.append(y)
    return P


def justify(T, s0, plan, goal):
    """Greedy justification on the primitive sequence: drop one primitive and, going forward, every later one that
    is no longer legal; keep the drop if the goal still holds at the end. Returns a sequential plan."""
    seq = [x for prims in plan for x in sorted(prims, key=str)]
    changed = True
    while changed:
        changed = False
        for i in range(len(seq)):
            s, kept = s0, []
            for j, x in enumerate(seq):
                if j == i or R.check(T, s, x) is not None:
                    continue
                s = R.apply(T, s, x)
                kept.append(x)
            if len(kept) < len(seq) and holds(s, goal):
                seq, changed = kept, True
                break
    return [[x] for x in seq]


def compact(T, s0, plan):
    """Pull each single-arm primitive into the earliest earlier step it can join (that step has one single-arm
    primitive of the other arm), as long as the whole plan stays legal."""
    plan = [list(p) for p in plan]
    j = 1
    while j < len(plan):
        moved = False
        if len(plan[j]) == 1 and len(plan[j][0].arms) == 1:
            x = plan[j][0]
            for k in range(j):
                if len(plan[k]) == 1 and len(plan[k][0].arms) == 1 and plan[k][0].arms != x.arms:
                    cand = plan[:k] + [plan[k] + [x]] + plan[k + 1:j] + plan[j + 1:]
                    if run(T, s0, cand) is not None:
                        plan, moved = cand, True
                        break
        if not moved:
            j += 1
    return plan


# ------------------------------------------------------------------------------------------------ one scene
def make(job) -> list[dict]:
    family, seed, walks, args = job
    rng = np.random.default_rng([seed, G.FAMILIES.index(family), 99])
    T0 = G.build(family, seed)
    recs = []
    for w in range(walks):
        for attempt in range(10):
            s0 = T0.init
            if rng.random() < args["p_prefix"]:
                for _ in range(int(rng.integers(1, 11))):
                    c = R.legal(T0, s0)
                    if not c:
                        break
                    s0 = R.apply_step(T0, s0, c[rng.integers(len(c))])
            states, plan, s = [s0], [], s0
            seen = {(x, r) for x, r in s0.loc.items()}
            visited = {s0.key()}
            for _ in range(int(rng.integers(args["min_len"], args["max_len"] + 1))):
                c = R.legal(T0, s)
                if not c:
                    break
                if args["novelty"] > 0:               # exploration bias: prefer new placements and new states
                    nxt = [R.apply_step(T0, s, y) for y in c]
                    nov = np.array([sum((x, r) not in seen for x, r in s2.loc.items() if r is not None)
                                    - 2.0 * (s2.key() in visited) for s2 in nxt], float)
                    p = np.exp(args["novelty"] * (nov - nov.max()))
                    y = c[rng.choice(len(c), p=p / p.sum())]
                else:
                    y = c[rng.integers(len(c))]
                plan.append([x for x in y if x.kind != "hold"])
                s = R.apply_step(T0, s, y)
                states.append(s)
                seen |= {(x, r) for x, r in s.loc.items()}
                visited.add(s.key())
            keys = [x for x in T0.movable if x in s.loc] + list(T0.articulated)
            facts = {x: s.loc[x] for x in keys if s.loc.get(x) is not None and s.loc.get(x) != s0.loc.get(x)}
            if not facts:
                continue
            if rng.random() < args["p_subset"] and len(facts) > 1:
                names = sorted(facts)
                pick = rng.choice(len(names), int(rng.integers(1, len(names))), replace=False)
                facts = {names[i]: facts[names[i]] for i in sorted(pick)}
            if holds(s0, facts):
                continue
            t = next(i for i, st in enumerate(states) if holds(st, facts))   # truncate at first goal state
            plan = plan[:t]
            if not args["raw"]:
                plan = cut_cycles(states[:t + 1], plan)
                plan = justify(T0, s0, plan, facts)
                plan = compact(T0, s0, plan)
            states = run(T0, s0, plan)
            assert states is not None and holds(states[-1], facts)
            T = replace(T0.with_init(s0), goal=facts)
            meta = {**T0.meta, "walk": w, "raw_len": t}
            T = replace(T, meta=meta)
            n = len(plan)
            ex = [{"t": i, "state": state_to_json(states[i]), "free": None, "complete": False,
                   "labels": [step_to_json(R.complete(states[i], plan[i]))], "ctg": n - i} for i in range(n)]
            recs.append({"task": f"{T0.name}-w{w}", "family": family, "seed": seed, "categories": T0.meta["categories"],
                         "T": n, "objects": T0.meta["objects"], "goal_facts": len(facts), "raw_len": t,
                         "task_json": task_to_json(T), "examples": ex})
            break
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default="train", help="take (family, seed) of the scenes from data/<scenes>.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="use only this many scenes")
    ap.add_argument("--walks", type=int, default=2, help="walks per scene")
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=40)
    ap.add_argument("--p-prefix", type=float, default=0.5)
    ap.add_argument("--p-subset", type=float, default=0.5)
    ap.add_argument("--novelty", type=float, default=0.0, help="exploration bias (0: uniform random walk)")
    ap.add_argument("--raw", action="store_true", help="no clean-up (truncation at the goal only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    args = ap.parse_args()
    scenes = [(r["family"], r["seed"]) for r in map(json.loads, (DATA / f"{args.scenes}.jsonl").read_text().splitlines())]
    if args.limit:
        scenes = scenes[:args.limit]
    opts = {k: getattr(args, k) for k in ("min_len", "max_len", "p_prefix", "p_subset", "raw", "novelty")}
    jobs = [(f, s, args.walks, opts) for f, s in scenes]
    t0 = time.time()
    with Pool(args.jobs) as pool, (DATA / f"{args.out}.jsonl").open("w") as fh:
        n_rec = n_ex = 0
        lens, raw = [], []
        for recs in pool.imap(make, jobs, chunksize=8):
            for r in recs:
                fh.write(json.dumps(r) + "\n")
                n_rec += 1
                n_ex += len(r["examples"])
                lens.append(r["T"])
                raw.append(r["raw_len"])
    print(f"{n_rec} walks from {len(scenes)} scenes, {n_ex} examples, plan length median {np.median(lens):.0f} "
          f"(mean {np.mean(lens):.1f}, raw {np.mean(raw):.1f}), {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
