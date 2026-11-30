#!/usr/bin/env python
"""Fork-based branching test for MCTS in the real-time executor (run_sim.run_realtime), 2026-11-19.

At every decision of one real-time episode (the GNN, greedy), the process forks: one child per branch. A branch
forces one candidate at that decision, then plays the episode to the end with the GNN. Branches per decision:
    rep0, rep1   the GNN's own choice, twice                -> fork determinism (child vs child)
    c1..ck       the other top-k candidates (prior order)   -> what one different decision changes
The parent waits for its children, then continues with the GNN's choice itself, so its log after the fork point
is the un-forked reference for rep0 / rep1 (child vs parent).

Each child writes its log (from the fork on) to <out>/d<decision>_<branch>.log, ending with a JSON line: sim
makespan, wall time, fork latency, memory (Rss, Pss, Private_Dirty from /proc/self/smaps_rollup).

    MINIMAL_BLOCKED=1 ~/.venvs/armos_ws/bin/python projects/minimal/exec/fork_test.py env6 --run m3d4 --k 8 \
        --out /tmp/fork_env6 > /tmp/fork_env6/parent.log
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_sim as RS                                   # noqa: E402

ORIG = RS.choose
ST = {"d": 0, "child": None, "forced": None, "t_fork": None, "t0": None, "out": None, "k": 8}


def mem() -> dict:
    out = {}
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        k, *v = line.split()
        if k.rstrip(":") in ("Rss", "Pss", "Private_Dirty"):
            out[k.rstrip(":")] = int(v[0]) // 1024             # MB
    return out


def patched(args, net, st, T, s, cands, seen, joint=True):
    d = ST["d"]
    ST["d"] += 1
    if ST["child"] is not None:                         # a child: force its candidate once, then the GNN
        if ST["forced"] is not None:
            y, ST["forced"] = ST["forced"], None
            return y
        return ORIG(args, net, st, T, s, cands, seen, joint)
    g = ORIG(args, net, st, T, s, cands, seen, joint)
    others = [c for c in RS.ranked(net, st, T, s, cands, seen) if c != g][:ST["k"]]
    branches = [("rep0", g), ("rep1", g)] + [(f"c{i + 1}", c) for i, c in enumerate(others)]
    print(f"@@FORK d={d} cands={len(cands)} branches={len(branches)}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    pids, t_fork = [], time.perf_counter()
    for name, y in branches:
        t1 = time.perf_counter()
        pid = os.fork()
        if pid == 0:
            ST.update(child=f"d{d}_{name}", forced=y, t_fork=t1, t0=time.perf_counter())
            f = os.open(ST["out"] / f"d{d}_{name}.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.dup2(f, 1)
            os.dup2(f, 2)
            acts = " ‖ ".join(str(x) for x in sorted(y, key=str) if x.kind != "hold") or "wait"
            print(f"@@BRANCH {ST['child']} {acts}", flush=True)
            return patched(args, net, st, T, s, cands, seen, joint)
        pids.append((pid, time.perf_counter() - t1))
    for pid, _ in pids:
        os.waitpid(pid, 0)
    print(f"@@JOINED d={d} wall={time.perf_counter() - t_fork:.1f}s fork_call_ms="
          f"{1000 * max(p[1] for p in pids):.1f} parent_mem={mem()}", flush=True)
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("env")
    ap.add_argument("--run", default="m3d4")
    ap.add_argument("--k", type=int, default=8, help="other candidates per decision")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ST["out"], ST["k"] = Path(a.out), a.k
    ST["out"].mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(viewer=False, perturb=None, decide="greedy", max_steps=80, time_budget=600.0,
                              no_preempt=False, debug=False, early=False, conflict="moves", run=a.run, linger=0.0,
                              lockstep=False, plan=False)
    RS.choose = patched
    net = RS.load_net(a.run)
    t = time.perf_counter()
    ok = RS.run_realtime(a.env, args, net)
    rec = {"who": ST["child"] or "parent", "ok": ok, "wall": round(time.perf_counter() - (ST["t0"] or t), 2),
           "fork_latency_ms": round(1000 * (ST["t0"] - ST["t_fork"]), 2) if ST["child"] else None, **mem()}
    print("@@RESULT " + json.dumps(rec), flush=True)
    if ST["child"] is not None:
        os._exit(0)


if __name__ == "__main__":
    main()
