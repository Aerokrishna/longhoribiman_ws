#!/usr/bin/env python
"""Train MAPLE (hierarchical SAC over the silo primitives) on one task with asynchronous MuJoCo workers.

    python projects/maple/train.py t1 --seed 0                                  # full run (defaults below)
    python projects/maple/train.py t1 --decisions 400 --random-steps 200 --workers 4 --eval-every 200 \
        --eval-episodes 4 --tag smoke                                           # smoke test
    python projects/maple/train.py t1 --flat --tag flat                         # Flat ablation
    python projects/maple/train.py t1 --lambda-aff 0 --tag noaff                # No-Aff ablation

Each worker process owns one SiloEnv and runs one primitive per request. The learner polls whichever workers are
done, picks their next actions in one batch, and runs gradient updates in between, keeping updates / decisions at
--utd. Evaluation episodes (deterministic policy, fixed seeds 10000+i, not stored) are interleaved: every
--eval-every decisions the next --eval-episodes episodes that start are evaluation episodes.

Output in projects/maple/out/<task>__<tag>__s<seed>/:
    config.json      arguments
    episodes.jsonl   one line per finished episode: return, task return, normalised score, success, sim time,
                     decisions, task sketch, eval flag, decision count at its end
    progress.csv     one row per evaluation round: decisions, sim hours, wall hours, train / eval success, eval
                     score and makespan, losses, entropies, alphas
    ckpt.pt          latest networks (and final.pt at the end)
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from collections import deque
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

EVAL_SEED0 = 10000


def worker(conn, task_name: str, seed: int, lambda_aff: float):
    import logging
    logging.getLogger().setLevel(logging.ERROR)
    import tasks as T
    from env import ATOM, SiloEnv
    env = SiloEnv(T.make(task_name), seed=seed, lambda_aff=lambda_aff)
    conn.send(("ready", env.obs_dim, [p.d for p in env.prims], [p.name for p in env.prims], env.task.budget / ATOM))
    while True:
        msg = conn.recv()
        if msg[0] == "reset":
            conn.send(("obs", env.reset(msg[1])))
        elif msg[0] == "step":
            o2, r, done, info = env.step(msg[1], msg[2])
            info = {k: v for k, v in info.items() if k != "x"}
            if done:
                info["sketch"] = env.sketch
            conn.send(("step", o2, r, done, info))
        elif msg[0] == "close":
            env.close()
            conn.close()
            return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="maple")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--decisions", type=int, default=150_000, help="total training decisions (primitive calls)")
    ap.add_argument("--random-steps", type=int, default=3_000, help="uniform random actions before the policy acts")
    ap.add_argument("--explore-steps", type=int, default=30_000, help="--eps-type (and --raise-entropy) until here")
    ap.add_argument("--raise-entropy", action="store_true", help="raised entropy targets while exploring (MAPLE)")
    ap.add_argument("--utd", type=float, default=1.0, help="gradient updates per decision")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=5e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--reward-scale", type=float, default=5.0)
    ap.add_argument("--lambda-aff", type=float, default=1.0, help="affordance penalty weight (MAPLE: 3)")
    ap.add_argument("--eps-type", type=float, default=0.3,
                    help="during --explore-steps, a uniformly random primitive type with this probability "
                         "(its params still from the parameter policy)")
    ap.add_argument("--flat", action="store_true", help="Flat ablation: type and params sampled independently")
    ap.add_argument("--buffer", type=int, default=500_000)
    ap.add_argument("--eval-every", type=int, default=3_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2, help="torch threads of the learner")
    args = ap.parse_args()

    import torch
    from sac import Agent, Replay
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = HERE / "out" / f"{args.task}__{args.tag}__s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1) + "\n")

    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for w in range(args.workers):
        a, b = ctx.Pipe()
        p = ctx.Process(target=worker, args=(b, args.task, args.seed * 1000 + w, args.lambda_aff), daemon=True)
        p.start()
        conns.append(a)
        procs.append(p)
    hello = [c.recv() for c in conns]
    _, obs_dim, dims, names, max_units = hello[0]
    agent = Agent(obs_dim, dims, flat=args.flat, lr=args.lr, gamma=args.gamma, tau=args.tau,
                  reward_scale=args.reward_scale)
    agent.raise_entropy = args.raise_entropy
    buf = Replay(obs_dim, agent.D, args.buffer)
    print(f"{args.task}: obs {obs_dim}, {len(names)} types {names}, d_a {dims}; {args.workers} workers -> {out}")

    # per-worker episode state
    obs, is_eval, ep = {}, {}, {}
    eval_pending, eval_seed, eval_results = 0, 0, []
    train_hist = deque(maxlen=50)
    decisions, updates, sim_s, t0 = 0, 0, 0.0, time.time()
    last_stats, next_eval = {}, args.eval_every
    ep_log = open(out / "episodes.jsonl", "a")
    prog = open(out / "progress.csv", "a", newline="")
    pw = None

    def start_episode(c):
        nonlocal eval_pending, eval_seed
        ev = eval_pending > 0
        if ev:
            eval_pending -= 1
            seed = EVAL_SEED0 + eval_seed
            eval_seed += 1
        else:
            seed = int(rng.integers(1 << 30))
        is_eval[c] = ev
        ep[c] = {"ret": 0.0, "r_task": 0.0, "aff": 0.0, "n": 0}
        c.send(("reset", seed))

    def send_actions(ready):
        o = np.stack([obs[c] for c in ready])
        ev = np.array([is_eval[c] for c in ready])
        if decisions < args.random_steps:
            a = rng.integers(0, len(dims), len(ready))
            u = rng.uniform(-1, 1, (len(ready), agent.D)).astype(np.float32)
        else:
            a, u = agent.act(o, eps_type=args.eps_type if decisions < args.explore_steps else 0.0)
        if ev.any():
            a_d, u_d = agent.act(o[ev], deterministic=True)
            a[ev], u[ev] = a_d, u_d
        for i, c in enumerate(ready):
            ep[c]["last"] = (o[i], int(a[i]), u[i])
            c.send(("step", int(a[i]), u[i]))

    def log_eval_round():
        nonlocal pw
        rows = eval_results[:]
        eval_results.clear()
        row = {"decisions": decisions, "updates": updates, "sim_h": round(sim_s / 3600, 3),
               "wall_h": round((time.time() - t0) / 3600, 3),
               "train_success": round(float(np.mean([h[0] for h in train_hist])), 3) if train_hist else None,
               "train_score": round(float(np.mean([h[1] for h in train_hist])), 1) if train_hist else None,
               "eval_success": round(float(np.mean([r["success"] for r in rows])), 3),
               "eval_score": round(float(np.mean([r["score"] for r in rows])), 1),
               "eval_makespan": round(float(np.mean([r["t"] for r in rows if r["success"]])), 1)
               if any(r["success"] for r in rows) else None,
               **{k: round(v, 4) for k, v in last_stats.items()}}
        if pw is None:
            pw = csv.DictWriter(prog, fieldnames=list(row))
            if prog.tell() == 0:
                pw.writeheader()
        pw.writerow(row)
        prog.flush()
        torch.save({"agent": agent.state_dict(), "names": names, "dims": dims, "obs_dim": obs_dim,
                    "flat": args.flat, "decisions": decisions}, out / "ckpt.pt")
        print(" | ".join(f"{k} {v}" for k, v in row.items() if k in
                         ("decisions", "wall_h", "train_success", "eval_success", "eval_score", "eval_makespan",
                          "q", "ent_t", "alpha_t")), flush=True)

    for c in conns:
        start_episode(c)
    pending_eval_round = False
    try:
        while decisions < args.decisions:
            target = args.utd * max(decisions - args.random_steps, 0)
            can_update = buf.n >= args.batch and updates < target
            ready = wait(conns, timeout=0 if can_update else None)
            to_act = []
            for c in ready:
                msg = c.recv()
                if msg[0] == "obs":
                    obs[c] = msg[1]
                    to_act.append(c)
                    continue
                _, o2, r, done, info = msg
                o, a, u = ep[c]["last"]
                e = ep[c]
                e["ret"] += r
                e["r_task"] += info["r_task"]
                e["aff"] += info["s_aff"]
                e["n"] += 1
                if not is_eval[c]:
                    buf.add(o, a, u, r, o2, float(done))
                    decisions += 1
                    sim_s += info["dt"]
                if done:
                    score = 100.0 * e["r_task"] / max_units
                    rec = {"decisions": decisions, "eval": is_eval[c], "success": bool(info["success"]),
                           "failed": bool(info["failed"]), "t": round(info["t"], 2), "n": e["n"],
                           "ret": round(e["ret"], 2), "r_task": round(e["r_task"], 2), "score": round(score, 1),
                           "aff_mean": round(e["aff"] / e["n"], 3), "sketch": info.get("sketch"),
                           "final": info.get("final")}
                    ep_log.write(json.dumps(rec) + "\n")
                    if is_eval[c]:
                        eval_results.append(rec)
                    else:
                        train_hist.append((rec["success"], score))
                    if decisions >= next_eval and not pending_eval_round:
                        eval_pending, eval_seed, pending_eval_round = args.eval_episodes, 0, True
                        next_eval += args.eval_every
                    start_episode(c)
                else:
                    obs[c] = o2
                    to_act.append(c)
            if to_act:
                send_actions(to_act)
            if pending_eval_round and len(eval_results) >= args.eval_episodes:
                ep_log.flush()
                log_eval_round()
                pending_eval_round = False
            agent.explore = decisions < args.explore_steps
            if buf.n >= args.batch and updates < args.utd * max(decisions - args.random_steps, 0):
                last_stats = agent.update(buf.sample(args.batch, rng))
                updates += 1
    finally:
        torch.save({"agent": agent.state_dict(), "names": names, "dims": dims, "obs_dim": obs_dim,
                    "flat": args.flat, "decisions": decisions}, out / "final.pt")
        for c in conns:
            try:
                c.send(("close",))
            except (BrokenPipeError, OSError):
                pass
        for p in procs:
            p.join(timeout=5)
        ep_log.close()
        prog.close()
        print(f"done: {decisions} decisions, {updates} updates, {sim_s / 3600:.2f} sim h, "
              f"{(time.time() - t0) / 3600:.2f} wall h -> {out}")


if __name__ == "__main__":
    main()
