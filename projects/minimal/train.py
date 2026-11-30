#!/usr/bin/env python
"""Behaviour cloning of the CP-SAT teacher on the minimal graph.

Loss per example: -log sum_{y in optimal first steps} p(y), p = softmax over the example's candidates (the legal
joint steps; for an async example, the free arm's choices), plus a value loss (remaining steps / 20, squared error).
Reported: accuracy = the top-scored candidate is an optimal step, separately for lockstep and async examples; and
closed-loop rollouts on the rules (no simulator): success, share of optimal-length rollouts, extra steps.

    python train.py --run m0 --train train --val val --epochs 30
    python train.py --run tiny --train train --overfit 50 --epochs 60      # can it memorise 50 states?
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import graph as GR
import rules as R
from net import Net
from task import state_from_json, step_from_json, task_from_json

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "out"


# ------------------------------------------------------------------------------------------------ data
def load_tasks(name: str) -> list[dict]:
    p = DATA / f"{name}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def _featurize_task(rec) -> tuple[list, int]:
    T = task_from_json(rec["task_json"])
    st = GR.Static(T)
    out, missing = [], 0
    for ex in rec["examples"]:
        s = state_from_json(ex["state"])
        cands = R.legal(T, s) if ex["free"] is None else R.legal_one(T, s, ex["free"])
        labels = {step_from_json(v) for v in ex["labels"]}
        mask = np.array([y in labels for y in cands])
        missing += len(labels) - int(mask.sum())
        if mask.any():
            out.append({**GR.featurize(st, s, cands), "label": mask, "ctg": ex["ctg"], "async": ex["free"] is not None,
                        "task": rec["task"], "cat": "+".join(c[:5] for c in rec["categories"])})
    return out, missing


def samples(name: str, jobs: int = 4) -> list[dict]:
    src, cache = DATA / f"{name}.jsonl", DATA / f"cache_{name}{GR.CACHE_TAG}.pkl"
    if cache.exists() and cache.stat().st_mtime > src.stat().st_mtime:
        return pickle.loads(cache.read_bytes())
    recs = load_tasks(name)
    t0 = time.perf_counter()
    with Pool(jobs) as pool:
        parts = pool.map(_featurize_task, recs, chunksize=8)
    out = [x for p, _ in parts for x in p]
    print(f"{name}: {len(recs)} tasks, {len(out)} examples ({sum(x['async'] for x in out)} async), "
          f"{sum(m for _, m in parts)} labels not among the candidates, {time.perf_counter() - t0:.0f} s", flush=True)
    cache.write_bytes(pickle.dumps(out))
    return out


def collate(batch: list[dict]) -> dict:
    xs, slots, label, cand_graph, node_graph, sizes = [], [], [], [], [], []
    edges = {r: [] for r in range(GR.R_)}
    off = 0
    for g, b in enumerate(batch):
        n = b["x"].shape[0]
        xs.append(b["x"])
        for r, e in b["edges"].items():
            edges[r].append(e + off)
        sl = b["slots"].copy()
        sl[:, :, 1:4] = np.where(sl[:, :, 1:4] >= 0, sl[:, :, 1:4] + off, -1)
        slots.append(sl)
        label.append(b["label"])
        cand_graph.append(np.full(len(sl), g))
        node_graph.append(np.full(n, g))
        sizes.append(n)
        off += n
    E = {}
    for r, es in edges.items():
        e = np.concatenate(es) if es else np.zeros((0, 2), np.int64)
        E[r] = (torch.from_numpy(e[:, 0]), torch.from_numpy(e[:, 1]))
    return {"x": torch.from_numpy(np.concatenate(xs)), "edges": E,
            "slots": torch.from_numpy(np.concatenate(slots)), "label": torch.from_numpy(np.concatenate(label)),
            "cand_graph": torch.from_numpy(np.concatenate(cand_graph)),
            "node_graph": torch.from_numpy(np.concatenate(node_graph)),
            "graph_size": torch.tensor(sizes, dtype=torch.float32),
            "ctg": torch.tensor([b["ctg"] for b in batch], dtype=torch.float32)}


def seg_lse(s, seg, G):
    """log-sum-exp of s within each segment."""
    m = torch.full((G,), -1e30).scatter_reduce(0, seg, s.detach(), "amax")
    return m + torch.log(torch.zeros(G).index_add_(0, seg, torch.exp(s - m[seg])))


def losses(net, batch):
    """Per example: policy loss, value loss, top-1 correct, value error in steps."""
    scores, value = net(batch)
    cg, lab = batch["cand_graph"], batch["label"]
    G = batch["graph_size"].numel()
    nll = seg_lse(scores, cg, G) - seg_lse(torch.where(lab, scores, torch.full_like(scores, -1e9)), cg, G)
    best = torch.full((G,), -1e30).scatter_reduce(0, cg, scores.detach(), "amax")
    correct = (torch.zeros(G).index_add_(0, cg, ((scores.detach() >= best[cg]) & lab).float()) > 0).float()
    return nll, (value - batch["ctg"] / 20.0) ** 2, correct, (value * 20 - batch["ctg"]).abs()


# ------------------------------------------------------------------------------------------------ rollouts
@torch.no_grad()
def act(net, st: GR.Static, s, cands: list):
    """The highest-scoring candidate joint step."""
    b = collate([{**GR.featurize(st, s, cands), "label": np.zeros(len(cands), bool), "ctg": 0}])
    scores, _ = net(b)
    return cands[int(scores.argmax())]


def rollout(net, rec) -> dict:
    """Closed loop on the rules, lockstep joint steps, greedy."""
    T = task_from_json(rec["task_json"])
    st = GR.Static(T)
    s, steps, t0 = T.init, 0, time.perf_counter()
    limit = 2 * rec["T"] + 10
    while not R.goal_holds(T, s) and steps < limit:
        cands = R.legal(T, s)
        if not cands:
            break
        s = R.apply_step(T, s, act(net, st, s, cands))
        steps += 1
    return {"success": R.goal_holds(T, s), "steps": steps, "T": rec["T"], "cat": "+".join(c[:5] for c in rec["categories"]),
            "family": rec["family"], "ms": 1000 * (time.perf_counter() - t0) / max(steps, 1)}


def evaluate(net, names, n_tasks: int) -> dict:
    net.eval()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                      # one small graph per call
    out = {}
    try:
        for name in names:
            recs = load_tasks(name)
            if not recs:
                continue
            step = max(1, len(recs) // n_tasks)
            rs = [rollout(net, r) for r in recs[::step][:n_tasks]]
            ok = [r for r in rs if r["success"]]
            cats: dict = {}
            for r in rs:
                c = cats.setdefault(r["cat"], [0, 0, 0])
                c[0] += r["success"]
                c[1] += r["success"] and r["steps"] == r["T"]
                c[2] += 1
            out[name] = {"tasks": len(rs), "success": len(ok) / len(rs),
                         "optimal": sum(r["steps"] == r["T"] for r in ok) / len(rs),
                         "extra_steps": float(np.mean([r["steps"] / r["T"] - 1 for r in ok])) if ok else None,
                         "decision_ms": float(np.mean([r["ms"] for r in rs])),
                         "per_category": {k: f"{a}/{b}/{n}" for k, (a, b, n) in sorted(cats.items())}}
    finally:
        torch.set_num_threads(threads)
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="m0")
    ap.add_argument("--train", nargs="*", default=["train"], help="data files to train on")
    ap.add_argument("--val", default="val")
    ap.add_argument("--eval", nargs="*", default=["val"], help="data files for rollouts")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--overfit", type=int, default=0, help="train and test on this many training examples only")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-tasks", type=int, default=120)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=4, help="processes for building the examples")
    ap.add_argument("--init", help="start from this run's model")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    out = OUT / args.run
    out.mkdir(parents=True, exist_ok=True)
    net = Net(args.hidden, args.layers)
    if args.init:
        sd, own = torch.load(OUT / args.init / "model.pt"), net.state_dict()
        for k, v in sd.items():                      # new input features (MINIMAL_RELAX) start with zero weights
            if k in own and own[k].shape != v.shape and k == "inp.weight":
                w = torch.zeros(own[k].shape)
                w[:, :v.shape[1]] = v
                sd[k] = w
        missing, unexpected = net.load_state_dict(sd, strict=False)
        print(f"init from {args.init}: missing {missing}, unexpected {unexpected}", flush=True)
    print(f"parameters: {sum(p.numel() for p in net.parameters()):,}  F={GR.F} R={GR.R_}", flush=True)
    if args.eval_only:
        net.load_state_dict(torch.load(out / "model.pt"))
        res = evaluate(net, args.eval, args.eval_tasks)
        (out / "eval.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    train = [x for name in args.train for x in samples(name, args.jobs)]
    if args.overfit:
        train = [train[i] for i in rng.permutation(len(train))[:args.overfit]]
        val = train
    else:
        val = samples(args.val, args.jobs)
    print(f"training examples: {len(train)}  validation: {len(val)}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    per_epoch = max(1, len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * per_epoch)
    log = (out / "log.jsonl").open("w")
    is_async = np.array([x["async"] for x in val])
    for ep in range(1, args.epochs + 1):
        net.train()
        t0, tot = time.perf_counter(), np.zeros(2)
        perm = rng.permutation(len(train))
        for i in range(per_epoch):
            b = collate([train[j] for j in perm[i * args.batch:(i + 1) * args.batch]])
            nll, vl, acc, _ = losses(net, b)
            loss = nll.mean() + args.value_weight * vl.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += [nll.mean().item(), acc.mean().item()]
        tot /= per_epoch
        net.eval()
        with torch.no_grad():
            parts = [losses(net, collate(val[i:i + 256])) for i in range(0, len(val), 256)]
        nll, _, acc, mae = (torch.cat([p[k] for p in parts]).numpy() for k in range(4))
        rec = {"epoch": ep, "train_nll": round(float(tot[0]), 4), "train_acc": round(float(tot[1]), 4),
               "val_nll": round(float(nll.mean()), 4), "val_acc": round(float(acc.mean()), 4),
               "val_acc_lockstep": round(float(acc[~is_async].mean()), 4) if (~is_async).any() else None,
               "val_acc_async": round(float(acc[is_async].mean()), 4) if is_async.any() else None,
               "val_value_mae_steps": round(float(mae.mean()), 3), "s": round(time.perf_counter() - t0, 1)}
        if not args.overfit and (ep % args.eval_every == 0 or ep == args.epochs):
            rec["rollouts"] = evaluate(net, args.eval, args.eval_tasks)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        torch.save(net.state_dict(), out / "model.pt")


if __name__ == "__main__":
    main()
