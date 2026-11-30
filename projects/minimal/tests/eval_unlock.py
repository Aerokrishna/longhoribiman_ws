"""Greedy rollouts of a trained model on labelled task files, per family.

    MINIMAL_RELAX=0|1 python tests/eval_unlock.py --run m2 --sets unlock heldout_more val:120
Set MINIMAL_RELAX to match the run (m2, m2c: 0; m2rp: 1).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import torch  # noqa: E402

import graph as GR  # noqa: E402
from net import Net  # noqa: E402
from train import OUT, load_tasks, rollout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sets", nargs="+", default=["unlock"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    net = Net(128, 5)
    net.load_state_dict(torch.load(OUT / args.run / "model.pt", map_location="cpu"))
    net.eval()
    res = {"run": args.run, "relax": GR.RELAX}
    for spec in args.sets:
        name, _, n = spec.partition(":")
        recs = load_tasks(name)
        if n:
            step = max(1, len(recs) // int(n))
            recs = recs[::step][:int(n)]
        fams = {}
        for r in recs:
            o = rollout(net, r)
            f = fams.setdefault(r["family"], [0, 0, 0, []])
            f[0] += o["success"]
            f[1] += o["success"] and o["steps"] == r["T"]
            f[2] += 1
            if o["success"]:
                f[3].append(o["steps"] / r["T"] - 1)
        tot = [sum(f[i] for f in fams.values()) for i in range(3)]
        res[name] = {"success": f"{tot[0]}/{tot[2]}", "optimal": f"{tot[1]}/{tot[2]}",
                     "per_family": {k: f"{a}/{c} ok, {b} opt" for k, (a, b, c, _) in sorted(fams.items())}}
    print(json.dumps(res, indent=1))
    (OUT / args.run / f"eval_unlock_{'_'.join(s.replace(':', '') for s in args.sets)}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
