#!/usr/bin/env python
"""Expert iteration with a gate (mcts_ei.md §5; phase 0), 2026-11-20.

    eval      the current network, policy alone, on the eval scenes (cached per network)
    round 0   sweep with the current network (m3d4): every top-k candidate expanded once and rolled out
    round k   --later sweep (default since 2026-11-24: the same as round 0, with the current network) or search
              (MCTS: PUCT, --sims expansions per decision, short rollout + value leaves; lost env5 in the phase-0 run)
    after every round: train a candidate on all rounds' data (init: the current network), evaluate it, and
              keep it as the current network only if it wins the gate: more eval scenes solved, or as many and a
              lower mean cost (makespan + lam * interaction) on the episodes both solve
Scenes: --scenes ycb (env2 env4 env5 env6 drawer; train: seed 0 + jittered layouts, eval: seed 0 + layouts 101-103)
or --scenes gen (sim/envs/gen/index.json: train / eval split; each round takes --episodes train scenes, in turn).
State in <out>/state.json: re-running resumes.

    MINIMAL_BLOCKED=1 python coord_loop.py --scenes gen --rounds 6 --episodes 64 -j 32 --out out/coord_gen
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
YCB = ["env2", "env4", "env5", "env6", "drawer"]


def sh(cmd: list, log: Path):
    print("   $ " + " ".join(cmd[:12]) + (" ..." if len(cmd) > 12 else ""), flush=True)
    with open(log, "a") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): see {log}")


def summary(d: Path, mode: str) -> list:
    f = d / f"summary_{mode}.json"
    return [r for r in json.loads(f.read_text()) if "error" not in r] if f.exists() else []


def gate(cur: list, cand: list, lam: float) -> tuple[bool, dict]:
    key = lambda r: (r["env"], r["seed"])
    a, b = {key(r): r for r in cur}, {key(r): r for r in cand}
    both = [k for k in a if k in b and a[k]["ok"] and b[k]["ok"]]
    sa, sb = sum(r["ok"] for r in cur), sum(r["ok"] for r in cand)
    ca = float(np.mean([a[k]["makespan"] + lam * a[k]["interaction"] for k in both])) if both else float("inf")
    cb = float(np.mean([b[k]["makespan"] + lam * b[k]["interaction"] for k in both])) if both else float("inf")
    ok = sb > sa or (sb == sa and cb < ca)              # more solved wins; equal: cheaper on the common ones
    return ok, {"success_cur": sa, "success_cand": sb, "episodes": len(cur), "both_solved": len(both),
                "cost_cur": round(ca, 2), "cost_cand": round(cb, 2),
                "change_pct": round(100 * (cb - ca) / ca, 2) if both else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", choices=("ycb", "gen"), default="gen")
    ap.add_argument("--rounds", type=int, default=6, help="MCTS rounds after round 0")
    ap.add_argument("--episodes", type=int, default=64, help="gen: train scenes per round")
    ap.add_argument("--eval-n", type=int, default=0, help="gen: use only the first n eval scenes (0: all)")
    ap.add_argument("--init", default="m3d4")
    ap.add_argument("--tag", default=None, help="name stem of the trained networks (default: from --out)")
    ap.add_argument("--sims", type=int, default=32)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--later", choices=("sweep", "search"), default="sweep", help="mode of rounds 1..")
    ap.add_argument("--max-steps-factor", type=float, default=4.0,
                    help="decision budget per episode = this x the scene's plan steps (0: a flat 120)")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("-j", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = (HERE / a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or out.name
    log = out / "loop.log"
    py = sys.executable
    st_f = out / "state.json"
    st = json.loads(st_f.read_text()) if st_f.exists() else {"current": a.init, "history": [], "next_scene": 0}
    save = lambda: st_f.write_text(json.dumps(st, indent=1))

    if a.scenes == "gen":
        root = Path(os.environ.get("LHB_ROOT", HERE.parents[1]))
        idx = json.loads((root / "sim" / "envs" / "gen" / "index.json").read_text())
        train, ev = [f"gen/{n}" for n in idx["train"]], [f"gen/{n}" for n in idx["eval"]]
        if a.eval_n:
            ev = ev[:a.eval_n]
        (out / "eval_scenes.txt").write_text("\n".join(ev) + "\n")
        ev_args = ["--envs", f"@{out / 'eval_scenes.txt'}", "--seeds", "0"]
    else:
        train, ev = YCB, YCB
        ev_args = ["--envs", *YCB, "--seeds", "0", "101", "102", "103"]
    common = ["--topk", str(a.topk), "--lam", str(a.lam), "--max-steps-factor", str(a.max_steps_factor),
              "-j", str(a.j)]

    def train_args(k: int) -> list:
        if a.scenes == "ycb":
            return ["--envs", *YCB, "--seeds", "0", *[str(10 * k + i) for i in range(1, 6)]]
        n0 = st["next_scene"]
        names = [train[(n0 + i) % len(train)] for i in range(min(a.episodes, len(train)))]
        f = out / f"r{k}_scenes.txt"
        f.write_text("\n".join(names) + "\n")
        return ["--envs", f"@{f}", "--seeds", "0"]

    def evaluate(net: str) -> list:
        d = out / f"eval_{net}"
        if not summary(d, "eval"):
            sh([py, "exec/mcts_rt.py", "--mode", "eval", "--net", net, *ev_args, "--out", str(d), *common], log)
        return summary(d, "eval")

    print(f"== {tag}: scenes {a.scenes} (train {len(train)}, eval {len(ev)}), current {st['current']}", flush=True)
    evaluate(st["current"])
    for k in range(0, a.rounds + 1):
        d = out / f"r{k}"
        mode = "sweep" if k == 0 else a.later
        if not summary(d, mode):
            print(f"== round {k} ({mode}) with {st['current']}", flush=True)
            args = [py, "exec/mcts_rt.py", "--mode", mode, "--net", st["current"], *train_args(k), "--out", str(d),
                    *common]
            if mode == "search":
                args += ["--sims", str(a.sims), "--horizon", str(a.horizon)]
            sh(args, log)
            if a.scenes == "gen":
                st["next_scene"] = (st["next_scene"] + a.episodes) % max(1, len(train))
            save()
        cand = f"{tag}_c{k + 1}"
        if any(h["candidate"] == cand for h in st["history"]):
            continue
        data = [str(out / f"r{i}") for i in range(k + 1)]
        sh([py, "coord_train.py", "--data", *data, "--init", st["current"], "--run", cand, "--epochs", str(a.epochs),
            "--threads", str(min(a.j, 16))], log)
        cur_res, cand_res = evaluate(st["current"]), evaluate(cand)
        ok, g = gate(cur_res, cand_res, a.lam)
        rd = summary(d, mode)
        h = {"round": k, "mode": mode, "candidate": cand, "against": st["current"], "accepted": ok, **g,
             "search_success": sum(r["ok"] for r in rd), "search_episodes": len(rd),
             "search_makespan": round(float(np.mean([r["makespan"] for r in rd if r["ok"]])), 2) if rd else None}
        st["history"].append(h)
        if ok:
            st["current"] = cand
        save()
        print(f"== round {k}: {cand} {'ACCEPTED' if ok else 'rejected'} vs {h['against']}: success "
              f"{g['success_cand']}/{g['episodes']} vs {g['success_cur']}, cost {g['cost_cand']} vs {g['cost_cur']} "
              f"({g['change_pct']}%)", flush=True)
    base = evaluate(a.init)
    fin = evaluate(st["current"])
    ok, g = gate(base, fin, a.lam)
    st["final"] = {"network": st["current"], "vs": a.init, **g}
    save()
    print(f"== final: {st['current']} vs {a.init}: success {g['success_cand']}/{g['episodes']} vs {g['success_cur']}, "
          f"cost {g['cost_cand']} vs {g['cost_cur']} ({g['change_pct']}%)", flush=True)


if __name__ == "__main__":
    main()
