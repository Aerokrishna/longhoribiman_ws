#!/usr/bin/env python
"""Distil the search into the coordination network (coord_net.py), one round of expert iteration.

Data: the .pkl files of exec/mcts_rt.py (sweep / search: policy and value examples; eval: value examples).
    policy loss   cross-entropy to the search's target over the top-k candidates (sweep: softmax of minus cost;
                  search: visit shares) + beta * cross-entropy to the frozen anchor's (m3d4) distribution over the
                  same candidates: the pull towards the original GNN (coordination_policy_ideas.md §7.1)
    value loss    remaining time / 30 and remaining interaction / 10 (MSE, successful episodes only) + success (BCE)
Batches are balanced: half policy examples, half value examples (sampled); early stop on the validation loss.
--policy-only (puct search, 2026-12-11: full rollouts, no value head needed): policy examples only, policy loss only.
    puct target: softmax of minus the best cost found per child, ties within 0.5 s split by the prior (mcts_rt.py).
Starts from --init (m3d4 for round 0, else the previous round's model); writes out/<run>/model.pt and log.json.

    MINIMAL_BLOCKED=1 python coord_train.py --data out/coord/r0 --init m3d4 --run coord_r1
"""
from __future__ import annotations

import argparse
import glob
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import coord_net as CN
import train as TR


def load(dirs) -> tuple[list, list]:
    pol, val = [], []
    for d in dirs:
        for f in sorted(glob.glob(str(Path(d) / "*.pkl"))):
            with open(f, "rb") as fh:
                z = pickle.load(fh)
            pol += [e for e in z["policy"] if "ttg" in e]
            val += [e for e in z["value"] if "ttg" in e]
    return pol, val


def batch_loss(net, anchor, items, beta):
    b = CN.collate(items)
    scores, v = net(b)
    G = b["graph_size"].numel()
    cg = b["cand_graph"]
    logp = scores - TR.seg_lse(scores, cg, G)[cg]
    has_pi = torch.tensor([e.get("pi") is not None for e in items])
    lp = torch.zeros(())
    if has_pi.any():
        with torch.no_grad():
            sa, _ = anchor(b)
            pa = torch.exp(sa - TR.seg_lse(sa, cg, G)[cg])
        m = has_pi[cg].float()
        per = torch.zeros(G).index_add_(0, cg, -(b["pi"] + beta * pa) * logp * m)
        lp = per[has_pi].mean()
    ttg = torch.tensor([e["ttg"] for e in items], dtype=torch.float32) / CN.T_SCALE
    itg = torch.tensor([e["itg"] for e in items], dtype=torch.float32) / CN.I_SCALE
    ok = torch.tensor([float(e["ok"]) for e in items])
    okm = ok > 0.5
    lv = F.binary_cross_entropy_with_logits(v[:, 2], ok)
    if okm.any():
        lv = lv + F.mse_loss(v[okm, 0], ttg[okm]) + F.mse_loss(v[okm, 1], itg[okm])
    err = (v[okm, 0] - ttg[okm]).abs().mean().item() * CN.T_SCALE if okm.any() else float("nan")
    return lp, lv, err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="directories of mcts_rt.py output (all rounds so far)")
    ap.add_argument("--init", default="m3d4")
    ap.add_argument("--anchor", default="m3d4")
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3, help="early stop after this many epochs without a better "
                                                             "validation loss")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta", type=float, default=0.3, help="weight of the pull to the anchor")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--policy-only", action="store_true", help="no value examples and no value loss")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    pol, val = load(a.data)
    if a.policy_only:
        val = []
    if not pol:
        raise SystemExit(f"no policy examples in {a.data}")
    rng = np.random.default_rng(0)

    def split(xs):
        idx = rng.permutation(len(xs))
        nv = max(1, len(xs) // 10) if len(xs) > 1 else 0
        return [xs[i] for i in idx[nv:]], [xs[i] for i in idx[:nv]]
    ptr, pva = split(pol)
    vtr, vva = split(val) if val else ([], [])
    net, anchor = CN.load(a.init), CN.load_anchor(a.anchor)
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    out = CN.OUT / a.run
    out.mkdir(parents=True, exist_ok=True)
    half = a.batch // 2
    steps = max(1, (len(ptr) + len(vtr)) // a.batch)
    print(f"== {a.run}: {len(pol)} policy + {len(val)} value examples; batches of "
          f"{a.batch if a.policy_only else f'{half} + {a.batch - half}'}, "
          f"{steps} steps per epoch, at most {a.epochs} epochs (patience {a.patience}), init {a.init}", flush=True)

    def evaluate():
        net.eval()
        with torch.no_grad():
            lp = [batch_loss(net, anchor, pva[k:k + 64], a.beta)[0].item() for k in range(0, len(pva), 64)]
            vs = [batch_loss(net, anchor, vva[k:k + 64], a.beta) for k in range(0, len(vva), 64)]
        net.train()
        lv = [x[1].item() for x in vs]
        err = [x[2] for x in vs if not np.isnan(x[2])]
        return (float(np.mean(lp)) if lp else 0.0, float(np.mean(lv)) if lv else 0.0,
                float(np.mean(err)) if err else float("nan"))
    log, best, bad = [], None, 0
    p0, v0, e0 = evaluate()
    print(json.dumps({"epoch": 0, "val_policy": round(p0, 4), "val_value": round(v0, 4), "val_time_err_s": round(e0, 3)}),
          flush=True)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        sums = np.zeros(2)
        for _ in range(steps):
            items = [ptr[i] for i in rng.integers(len(ptr), size=a.batch if a.policy_only else half)]
            if vtr:
                items += [vtr[i] for i in rng.integers(len(vtr), size=a.batch - half)]
            lp, lv, _ = batch_loss(net, anchor, items, a.beta)
            opt.zero_grad()
            (lp if a.policy_only else lp + lv).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sums += [lp.item(), lv.item()]
        vp, vv, verr = evaluate()
        rec = {"epoch": ep, "policy": sums[0] / steps, "value": sums[1] / steps, "val_policy": vp, "val_value": vv,
               "val_time_err_s": verr, "s": round(time.time() - t0, 1)}
        log.append(rec)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        score = vp if a.policy_only else vp + vv
        if best is None or score < best - 1e-4:
            best, bad = score, 0
            torch.save(net.state_dict(), out / "model.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"   early stop (no better validation loss for {a.patience} epochs)", flush=True)
                break
    (out / "log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))
    print(f"== saved {out / 'model.pt'} (best val loss {best:.4f})", flush=True)


if __name__ == "__main__":
    main()
