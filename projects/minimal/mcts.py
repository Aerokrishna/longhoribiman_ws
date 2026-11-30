#!/usr/bin/env python
"""MCTS policy improvement: label tasks with a search that uses only the policy prior, the exact goal check and
masking (no value head), and write the labels in the training format of data.py.

Search (one decision, --sims simulations from the current state):
    select    PUCT: argmax  q + c * P * sqrt(N) / (1 + n), q = mean(-steps to goal) min-max normalised over the
              tree (0 for an unvisited edge), P = policy prior; successors visited in the episode or on the path are
              skipped (masking)
    evaluate  a new leaf: 0 if it is a goal state, else a greedy-prior rollout with masking (steps to the goal), or
              a penalty (limit + 10) if the rollout does not reach the goal
    act       the most visited root step; labels = every root step with that visit count
Each task is played out with MCTS from its initial state; every state of a successful episode becomes a lockstep
example (labels, ctg = remaining steps of the episode, visits = root visit counts). The greedy + masking result of
the same policy on the same task is recorded too, to check that the search is a better expert than the policy.

    python mcts.py --run m2 --tasks large_train --out mcts1 --sims 64 -j 32     -> data/mcts1.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import graph as GR
import rules as R
from net import Net
from task import state_to_json, step_to_json, task_from_json
from train import OUT, collate, load_tasks

DATA = Path(__file__).resolve().parent / "data"
NET, CFG = None, {}


def _init(run, sims, c_puct):
    global NET
    torch.set_num_threads(1)
    NET = Net(128, 5)
    NET.load_state_dict(torch.load(OUT / run / "model.pt", map_location="cpu"))
    NET.eval()
    CFG.update(sims=sims, c=c_puct)


class Episode:
    """One task: the policy prior, cached per state."""

    def __init__(self, T):
        self.T, self.st, self.cache = T, GR.Static(T), {}

    @torch.no_grad()
    def prior(self, s):
        k = s.key()
        if k not in self.cache:
            c = R.legal(self.T, s)
            if not c:
                self.cache[k] = ([], np.zeros(0))
            else:
                x = NET(collate([{**GR.featurize(self.st, s, c), "label": np.zeros(len(c), bool), "ctg": 0}]))[0]
                x = x.numpy()
                p = np.exp(x - x.max())
                self.cache[k] = (c, p / p.sum())
        return self.cache[k]

    def greedy_next(self, s, seen):
        """The top prior step whose successor is not in `seen` (or the top step if all are)."""
        c, p = self.prior(s)
        if not c:
            return None
        order = np.argsort(-p)
        for i in order:
            s2 = R.apply_step(self.T, s, c[i])
            if s2.key() not in seen:
                return s2
        return R.apply_step(self.T, s, c[order[0]])

    def rollout(self, s, seen, limit):
        """Greedy prior + masking: steps to the goal within `limit`, or None."""
        seen = set(seen)
        for n in range(limit + 1):
            if R.goal_holds(self.T, s):
                return n
            seen.add(s.key())
            s = self.greedy_next(s, seen)
            if s is None:
                return None
        return None


class Node:
    __slots__ = ("s", "steps", "P", "kids", "n", "w", "N")

    def __init__(self, s, steps, P):
        self.s, self.steps, self.P = s, steps, P
        self.kids = [None] * len(steps)
        self.n, self.w, self.N = np.zeros(len(steps)), np.zeros(len(steps)), 0


def search(ep, s0, seen, limit):
    """MCTS from s0. Returns (step to take, labels, visits) or (None, [], [])."""
    T, nodes = ep.T, {}
    pen = limit + 10
    lo, hi = [math.inf], [-math.inf]

    def node(s):
        k = s.key()
        if k not in nodes:
            nodes[k] = Node(s, *ep.prior(s))
        return nodes[k]

    root = node(s0)
    if not root.steps:
        return None, [], []
    for _ in range(CFG["sims"]):
        nd, path, on_path = root, [], {s0.key()}
        while True:
            if R.goal_holds(T, nd.s):
                g = 0
                break
            if nd.N == 0:                                   # new leaf: evaluate by a rollout
                r = ep.rollout(nd.s, seen | on_path, max(0, limit - len(path)))
                g = pen if r is None else r
                break
            best, bi = -math.inf, None
            for i in range(len(nd.steps)):
                if nd.kids[i] is None:
                    nd.kids[i] = R.apply_step(T, nd.s, nd.steps[i])
                ck = nd.kids[i].key()
                if ck in seen or ck in on_path:
                    continue
                q = 0.0
                if nd.n[i] > 0 and hi[0] > lo[0]:
                    q = (nd.w[i] / nd.n[i] - lo[0]) / (hi[0] - lo[0])
                u = q + CFG["c"] * nd.P[i] * math.sqrt(nd.N) / (1 + nd.n[i])
                if u > best:
                    best, bi = u, i
            if bi is None or len(path) >= limit:
                g = pen
                break
            path.append((nd, bi))
            nd = node(nd.kids[bi])
            on_path.add(nd.s.key())
        nd.N += 1
        for p, i in reversed(path):
            g += 1
            p.n[i] += 1
            p.w[i] -= g
            p.N += 1
            lo[0], hi[0] = min(lo[0], -g), max(hi[0], -g)
    fresh = [i for i in range(len(root.steps)) if root.kids[i] is not None and root.kids[i].key() not in seen]
    if not fresh or root.n[fresh].max() == 0:
        nxt = ep.greedy_next(s0, seen)
        step = next((root.steps[i] for i in range(len(root.steps))
                     if nxt is not None and R.apply_step(T, s0, root.steps[i]) == nxt), None)
        return step, ([step] if step else []), []
    m = max(root.n[i] for i in fresh)
    labels = [root.steps[i] for i in fresh if root.n[i] == m]
    visits = sorted(((int(root.n[i]), root.steps[i]) for i in fresh if root.n[i] > 0), key=lambda v: -v[0])[:8]
    return labels[0], labels, [[step_to_json(st), n] for n, st in visits]


def label_task(rec):
    t0 = time.perf_counter()
    T = task_from_json(rec["task_json"])
    ep = Episode(T)
    limit = 2 * (rec["T"] or 30) + 10
    greedy = ep.rollout(T.init, set(), limit)
    s, seen, exs, t = T.init, set(), [], 0
    while not R.goal_holds(T, s) and t < limit:
        seen.add(s.key())
        step, labels, visits = search(ep, s, seen, min(60, limit - t))
        if step is None:
            break
        exs.append({"t": t, "state": state_to_json(s), "free": None, "complete": True,
                    "labels": [step_to_json(y) for y in labels], "visits": visits})
        s = R.apply_step(T, s, step)
        t += 1
    ok = R.goal_holds(T, s)
    for ex in exs:
        ex["ctg"] = t - ex["t"]
    return {"task": rec["task"], "family": rec["family"], "seed": rec["seed"], "categories": rec["categories"],
            "T": t if ok else rec["T"], "T_cp": rec["T"], "proved": rec.get("proved"), "T_mcts": t if ok else None,
            "T_greedy": greedy, "seconds": round(time.perf_counter() - t0, 1), "task_json": rec["task_json"],
            "examples": exs if ok else []}


def summary(recs):
    n = len(recs)
    mc = [r for r in recs if r["T_mcts"] is not None]
    gr = [r for r in recs if r["T_greedy"] is not None]
    both = [r for r in recs if r["T_mcts"] is not None and r["T_greedy"] is not None]
    cp = [r for r in mc if r["T_cp"]]
    out = {"tasks": n, "mcts_success": len(mc), "greedy_mask_success": len(gr),
           "examples": sum(len(r["examples"]) for r in recs)}
    if both:
        out["steps_mcts_vs_greedy"] = round(float(np.mean([r["T_mcts"] / r["T_greedy"] for r in both])), 3)
        out["mcts_shorter_than_greedy"] = sum(r["T_mcts"] < r["T_greedy"] for r in both)
        out["mcts_longer_than_greedy"] = sum(r["T_mcts"] > r["T_greedy"] for r in both)
    if cp:
        out["steps_mcts_vs_cpsat"] = round(float(np.mean([r["T_mcts"] / r["T_cp"] for r in cp])), 3)
        out["mcts_at_most_cpsat"] = sum(r["T_mcts"] <= r["T_cp"] for r in cp)
    out["mean_seconds_per_task"] = round(float(np.mean([r["seconds"] for r in recs])), 1) if recs else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="m2", help="model that gives the prior")
    ap.add_argument("--tasks", default="large_train")
    ap.add_argument("--out", default="mcts1")
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--c-puct", type=float, default=2.0)
    ap.add_argument("--limit-tasks", type=int, default=0, help="only the first n tasks (smoke test)")
    ap.add_argument("-j", type=int, default=6)
    args = ap.parse_args()
    recs = load_tasks(args.tasks)
    if args.limit_tasks:
        recs = recs[:args.limit_tasks]
    out, done, t0 = DATA / f"{args.out}.jsonl", [], time.perf_counter()
    with Pool(args.j, initializer=_init, initargs=(args.run, args.sims, args.c_puct)) as pool, out.open("w") as fh:
        for i, r in enumerate(pool.imap_unordered(label_task, recs), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            done.append(r)
            if i % 10 == 0 or i == len(recs):
                print(f"{i}/{len(recs)}  {time.perf_counter() - t0:.0f} s  {json.dumps(summary(done))}", flush=True)
    s = summary(done)
    (DATA / f"{args.out}.summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
