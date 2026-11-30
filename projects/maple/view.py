#!/usr/bin/env python
"""Watch a MAPLE checkpoint act in the MuJoCo viewer (real time), printing each decision.

    python projects/maple/view.py                                   # out/t1__maple__s0/ckpt.pt, greedy policy
    python projects/maple/view.py --stochastic -n 3                 # sample actions as in training
    python projects/maple/view.py --run t1__maple__s0 --seed 10003  # one evaluation instance
    python projects/maple/view.py --no-viewer                       # headless, just the printout

ckpt.pt is rewritten at every evaluation round of a running training job, so re-running this shows the latest policy.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import tasks as T                                                # noqa: E402
from env import SiloEnv                                          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="t1__maple__s0", help="run directory in projects/maple/out")
    ap.add_argument("--ckpt", default="ckpt.pt", help="ckpt.pt (latest eval round) or final.pt")
    ap.add_argument("-n", type=int, default=1, help="episodes")
    ap.add_argument("--seed", type=int, default=10000, help="first instance seed (10000+: evaluation instances)")
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of the greedy policy")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--linger", type=float, default=2.0, help="seconds to keep showing the end of an episode")
    args = ap.parse_args()

    import torch
    from sac import Agent
    run = HERE / "out" / args.run
    ck = torch.load(run / args.ckpt, weights_only=False)
    cfg = __import__("json").loads((run / "config.json").read_text())
    agent = Agent(ck["obs_dim"], ck["dims"], flat=ck["flat"])
    agent.load_state_dict(ck["agent"])
    env = SiloEnv(T.make(cfg["task"]), viewer=not args.no_viewer, lambda_aff=cfg["lambda_aff"])
    print(f"{args.run}/{args.ckpt}: checkpoint at {ck['decisions']} training decisions, "
          f"{'stochastic' if args.stochastic else 'greedy'} policy")
    try:
        for i in range(args.n):
            obs = env.reset(args.seed + i)
            basket = env.robot.body_pose("basket")[0] if "basket" in env.task.objects else None
            print(f"\n[seed {args.seed + i}]" + (f" basket at {np.round(basket, 2)}" if basket is not None else ""))
            done = False
            while not done:
                a, u = agent.act(obs[None], deterministic=not args.stochastic)
                obs, r, done, info = env.step(int(a[0]), u[0])
                print(f"  {info['t']:5.1f} s  {info['prim']:<12} x={np.round(info['x'], 2)}  aff {info['s_aff']:.2f}  "
                      f"stage {info['stage']:.2f}{'  NOOP' if info['noop'] else ''}", flush=True)
            print(f"  -> {'SUCCESS' if info['success'] else 'FAILED' if info['failed'] else 'out of time'} "
                  f"at {info['t']:.1f} s, {env.n_decisions} decisions")
            if env.robot.viewer is not None:
                from sim.skills import Wait, run as run_skill
                run_skill(env.robot, Wait(args.linger))
    finally:
        env.close()


if __name__ == "__main__":
    main()
