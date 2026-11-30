#!/usr/bin/env python
"""Behaviour cloning of the CP-SAT teacher (v0: symbolic graph).

Loss per state: −log Σ_{y ∈ optimal first steps} p(y), p = softmax over the state's legal joint steps, plus a value
loss (remaining optimal steps / 20, squared error). Evaluation: validation loss and top-1 accuracy (is the most likely
step one of the optimal ones), and greedy rollouts in the minimal-model simulator on every split: success, extra
steps over the optimum, dead ends (no legal step), time per decision.

    python bc/train.py --run v0 --epochs 30
    python bc/train.py --run overfit --overfit 64 --epochs 200      # sanity check: must reach ~100 % on 64 states
    python bc/train.py --run v0 --eval-only                          # rollouts with a saved model
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np
import torch

import tasks as TK
import graph as GR
import model as Mo
from net import Net
from pddl_ground import parse_problem

DATA = TK.HERE / "data"
OUT = TK.HERE / "out"


# ----------------------------------------------------------------------------------------------- samples
def load_tasks(split: str) -> list[dict]:
    path = DATA / f"{split}.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def task_model(rec) -> tuple[Mo.Model, GR.Static]:
    M = Mo.convert(parse_problem(rec["pddl"]), keep_retrievable=True)
    return M, GR.Static(M)


def featurize(st: GR.Static, s: Mo.State, steps: list) -> dict:
    x, edges = GR.encode(st, s)
    return {"x": x, "edges": edges, "slots": np.stack([GR.slots(st, s, y) for y in steps])}


def upgrade(M: Mo.Model, s: Mo.State) -> Mo.State:
    """States of v0 data: a tray was "down" / "up"; now it stands at its (only) home spot or is up above it."""
    for t, spots in M.bimanual.items():
        home = next(iter(spots))
        if s.loc.get(t) == "down":
            s.loc[t] = home
        elif s.loc.get(t) == "up":
            s.loc[t] = f"up@{home}"
    return s


def upgrade_step(M: Mo.Model, step) -> frozenset:
    """v0 labels: carry(t, down) is now carry(t, <home spot>)."""
    return frozenset(Mo.Act(x.kind, x.arms, x.obj, next(iter(M.bimanual[x.obj])))
                     if x.kind == "carry" and x.target == "down" else x for x in step)


def samples(split: str) -> list[dict]:
    cache = DATA / f"cache_{split}.pkl"
    src = DATA / f"{split}.jsonl"
    if cache.exists() and cache.stat().st_mtime > src.stat().st_mtime:
        return pickle.loads(cache.read_bytes())
    out, missing = [], 0
    for rec in load_tasks(split):
        M, st = task_model(rec)
        for srec in rec["states"]:
            s = upgrade(M, Mo.state_from_json(srec["state"]))
            legal = Mo.legal(M, s)
            labels = {upgrade_step(M, Mo.step_from_json(v)) for v in srec["labels"]}
            mask = np.array([y in labels for y in legal])
            missing += len(labels) - int(mask.sum())
            if not mask.any():
                continue
            out.append({**featurize(st, s, legal), "label": mask, "ctg": srec["ctg"][0], "task": rec["task"]})
    print(f"{split}: {len(out)} states ({missing} labels not in the legal set)")
    cache.write_bytes(pickle.dumps(out))
    return out


def collate(batch: list[dict]) -> dict:
    xs, slots, label, cand_graph, node_graph, sizes, ctg = [], [], [], [], [], [], []
    edges = {r: [] for r in range(GR.R)}
    off = 0
    for g, b in enumerate(batch):
        n = b["x"].shape[0]
        xs.append(b["x"])
        for r, e in b["edges"].items():
            edges[r].append(e + off)
        sl = b["slots"].copy()
        sl[:, :, 1:] = np.where(sl[:, :, 1:] >= 0, sl[:, :, 1:] + off, -1)
        slots.append(sl)
        label.append(b["label"])
        cand_graph.append(np.full(len(sl), g))
        node_graph.append(np.full(n, g))
        sizes.append(n)
        ctg.append(b["ctg"])
        off += n
    E = {}
    for r, es in edges.items():
        e = np.concatenate(es) if es else np.zeros((0, 2), np.int64)
        E[r] = (torch.from_numpy(e[:, 0]), torch.from_numpy(e[:, 1]))
    return {"x": torch.from_numpy(np.concatenate(xs)), "edges": E, "n": off,
            "slots": torch.from_numpy(np.concatenate(slots)), "label": torch.from_numpy(np.concatenate(label)),
            "cand_graph": torch.from_numpy(np.concatenate(cand_graph)),
            "node_graph": torch.from_numpy(np.concatenate(node_graph)),
            "graph_ptr": torch.arange(len(batch)), "graph_size": torch.tensor(sizes, dtype=torch.float32),
            "ctg": torch.tensor(ctg, dtype=torch.float32)}


def seg_lse(s, seg, G):
    """log-sum-exp of s within each segment."""
    m = torch.full((G,), -1e30).scatter_reduce(0, seg, s.detach(), "amax")
    return m + torch.log(torch.zeros(G).index_add_(0, seg, torch.exp(s - m[seg])))


def losses(net, batch):
    scores, value = net(batch)
    cg, lab = batch["cand_graph"], batch["label"]
    G = batch["graph_ptr"].numel()
    nll = seg_lse(scores, cg, G) - seg_lse(torch.where(lab, scores, torch.full_like(scores, -1e9)), cg, G)
    best = torch.full((G,), -1e30).scatter_reduce(0, cg, scores.detach(), "amax")
    correct = (torch.zeros(G).index_add_(0, cg, ((scores.detach() >= best[cg]) & lab).float()) > 0).float()
    vloss = (value - batch["ctg"] / 20.0) ** 2
    return nll.mean(), vloss.mean(), correct.mean(), (value * 20 - batch["ctg"]).abs().mean()


# ----------------------------------------------------------------------------------------------- rollouts
@torch.no_grad()
def act(net, M, st, s, avoid=None):
    """Highest-scoring legal joint step. avoid(step) -> True: skip it (e.g. it returns to a visited state) unless
    every legal step is avoided."""
    legal = Mo.legal(M, s)
    if not legal:
        return None
    b = collate([{**featurize(st, s, legal), "label": np.zeros(len(legal), bool), "ctg": 0}])
    with torch.no_grad():
        scores, _ = net(b)
    if avoid is not None:
        bad = torch.tensor([avoid(y) for y in legal])
        if not bad.all():
            scores = scores.masked_fill(bad, float("-inf"))
    return legal[int(scores.argmax())]


def rollout(net, rec) -> dict:
    M, st = task_model(rec)
    s, steps, t0 = M.init, 0, time.perf_counter()
    limit = 2 * rec["T"] + 10
    seen = set()
    while not Mo.goal_holds(M, s) and steps < limit:
        y = act(net, M, st, s)
        if y is None:
            return {"task": rec["task"], "success": False, "dead_end": True, "steps": steps, "T": rec["T"]}
        s = Mo.apply_step(M, s, y)
        steps += 1
        seen.add(json.dumps(Mo.state_to_json(s), sort_keys=True))
    return {"task": rec["task"], "family": rec["family"], "success": Mo.goal_holds(M, s), "dead_end": False,
            "steps": steps, "T": rec["T"], "decision_ms": 1000 * (time.perf_counter() - t0) / max(steps, 1),
            "revisits": steps - len(seen)}


def evaluate(net, splits, n_per_split: int) -> dict:
    net.eval()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                      # one small graph per call: more threads only add overhead
    try:
        return _evaluate(net, splits, n_per_split)
    finally:
        torch.set_num_threads(threads)


def _evaluate(net, splits, n_per_split: int) -> dict:
    out = {}
    for split in splits:
        recs = load_tasks(split)[:n_per_split]
        if not recs:
            continue
        rs = [rollout(net, r) for r in recs]
        ok = [r for r in rs if r["success"]]
        fam = {}
        for r in rs:
            f = fam.setdefault(r.get("family") or r["task"].rsplit("-", 1)[0], [0, 0])
            f[0] += r["success"]
            f[1] += 1
        out[split] = {"tasks": len(rs), "success": len(ok) / len(rs),
                      "optimal": sum(r["steps"] == r["T"] for r in ok) / len(rs),
                      "extra_steps": float(np.mean([r["steps"] / r["T"] - 1 for r in ok])) if ok else None,
                      "dead_ends": sum(r["dead_end"] for r in rs),
                      "decision_ms": float(np.mean([r["decision_ms"] for r in ok])) if ok else None,
                      "per_family": {k: f"{a}/{b}" for k, (a, b) in fam.items()}}
    return out


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="v0")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--overfit", type=int, default=0, help="train and evaluate on this many training states only")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-tasks", type=int, default=60, help="rollout tasks per split")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--train-splits", nargs="*", default=["train"], help="data files to train on")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--eval-splits", nargs="*", default=["val", "combo", "module", "more"])
    ap.add_argument("--init", help="start from this run's model")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)    # tiny optimizer / gradient values otherwise make CPU epochs 5x slower over time
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    out = OUT / args.run
    out.mkdir(parents=True, exist_ok=True)
    net = Net(args.hidden, args.layers)
    if args.init:
        net.load_state_dict(torch.load(OUT / args.init / "model.pt"))
    print(f"parameters: {sum(p.numel() for p in net.parameters()):,}")
    splits = args.eval_splits
    if args.eval_only:
        net.load_state_dict(torch.load(out / "model.pt"))
        res = evaluate(net, splits, args.eval_tasks)
        (out / "eval.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return

    train = [x for sp in args.train_splits for x in samples(sp)]
    print(f"training states: {len(train)}")
    val = samples(args.val_split) if not args.overfit else []
    if args.overfit:
        train = train[:args.overfit]
        val = train
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch)
    log = (out / "log.jsonl").open("w")
    for ep in range(1, args.epochs + 1):
        net.train()
        t0, tot = time.perf_counter(), np.zeros(4)
        perm = rng.permutation(len(train))
        for i in range(steps_per_epoch):
            b = collate([train[j] for j in perm[i * args.batch:(i + 1) * args.batch]])
            nll, vl, acc, mae = losses(net, b)
            loss = nll + args.value_weight * vl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += [nll.item(), vl.item(), acc.item(), mae.item()]
        tot /= steps_per_epoch
        net.eval()
        with torch.no_grad():
            vs = np.zeros(4)
            nb = max(1, len(val) // 256)
            for i in range(nb):
                vs += [t.item() for t in losses(net, collate(val[i * 256:(i + 1) * 256]))]
            vs /= nb
        rec = {"epoch": ep, "train_nll": tot[0], "train_acc": tot[2], "val_nll": vs[0], "val_acc": vs[2],
               "val_value_mae_steps": vs[3], "s": round(time.perf_counter() - t0, 1)}
        if not args.overfit and (ep % args.eval_every == 0 or ep == args.epochs):
            rec["rollouts"] = evaluate(net, splits, args.eval_tasks)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        torch.save(net.state_dict(), out / "model.pt")


if __name__ == "__main__":
    main()
