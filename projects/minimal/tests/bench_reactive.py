#!/usr/bin/env python
"""E2: recovery benchmark, GNN policy vs CP-SAT replanning, closed loop with disturbances (no durations).

Claim under test (RAL_draft.tex, "Why a learned policy", Latency): after a disturbance the policy has its next step
within milliseconds, whereas running the teacher online costs a replan. The baseline is made as strong as we can:
CP-SAT **repair** first reuses the old plan, then patches it, and replans in full (warm-started) only if both fail.

Episode (lockstep joint steps, as eval_large.py): before every step after the first, with probability p a
disturbance from perturb.py (move, drop, joint, slip, knock, block, cover) is applied. Whether step i is disturbed,
and the random choices of the disturbance, come from a seed fixed per (task, p, i), so every controller sees
disturbances at the same step indices from the same random stream. Step limit 10 x objects + 20.

Controllers:
    gnn-mask, gnn-search   the policy decides every step (eval_large.py modes)
    cpsat-scratch          executes its plan; after each disturbance replans from scratch (the paper's "replan after
                           every event")
    cpsat-repair           executes its plan; after a disturbance, in this order:
                             reuse  some suffix of the old plan is still valid from the new state and reaches the
                                    goal (replay with rules.py; e.g. the object was knocked onto its own goal)
                             patch  CP-SAT plans a bridge of at most PATCH_H steps from the new state to any later
                                    state of the old plan (or straight to the goal), minimising bridge steps + the
                                    old steps still to run, then continues with the old plan
                             replan full CP-SAT plan, hinted with the old plan
Both CP-SAT controllers start from the same initial plan (`init`: satisficing first, then minimised, 100 s, computed
once per task). A replan is satisficing first, then improved for at most POLISH s, within REPLAN_BUDGET s per
disturbance; no plan within that budget ends the episode (the robot would stand still). CP-SAT uses WORKERS threads,
the policy one.

Metrics (report): success and why not; executed steps / best of all controllers on the same (task, p); disturbances
per episode; recovery latency = time from a disturbance to the next step being chosen (p50 / p95 / max, share over
0.1 / 1 / 10 s); how CP-SAT recovered (reuse / patch / replan); total decision time per episode.

    python tests/bench_reactive.py init -j 4 --workers 8                    -> out/bench/e2_init.jsonl
    python tests/bench_reactive.py run --ctl gnn-mask gnn-search --run m3d4 -j 32
    python tests/bench_reactive.py run --ctl cpsat-repair cpsat-scratch -j 4 --workers 8
    python tests/bench_reactive.py report --run m3d4                          -> out/bench/e2_report_m3d4.txt
Every command appends per episode and resumes where it stopped. Default task sets: val:60 (1-5 objects),
unlock_heldout:60 (precedence types not in training), heldout_more (6-8 objects), large_test:50 (6-10 objects).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np  # noqa: E402

import rules as R  # noqa: E402
from perturb import perturb  # noqa: E402
from task import ARMS, act_from_json, act_to_json, task_from_json  # noqa: E402

ROOT = HERE.parent
DATA = ROOT / "data"
BENCH = Path(os.environ.get("BENCH_OUT", ROOT / "out" / "bench"))
SETS = ["val:60", "unlock_heldout:60", "heldout_more", "large_test:50"]
PS_DEFAULT = [0.0, 0.1, 0.25]
CPSAT = ("cpsat-scratch", "cpsat-repair")
GNN = ("gnn-mask", "gnn-search")


# ------------------------------------------------------------------------------------------------ tasks
def load_sets(specs) -> list[dict]:
    recs = []
    for spec in specs:
        name, _, n = spec.partition(":")
        p = DATA / f"{name}.jsonl"
        if not p.exists():
            print(f"  (no {p.name}: skipped)")
            continue
        rs = [json.loads(x) for x in p.read_text().splitlines()]
        rs = [(i, r) for i, r in enumerate(rs) if "task_json" in r]   # ids use the index in the whole file
        if n:
            rs = rs[::max(1, len(rs) // int(n))][:int(n)]
        for i, r in rs:
            T = task_from_json(r["task_json"])
            if R.validate(T, T.init) or R.goal_holds(T, T.init):
                continue
            recs.append({"id": f"{name}/{r.get('task', i)}", "set": name, "task_json": r["task_json"],
                         "objects": sum(1 for o in T.objects.values() if not o.fixed)})
    return recs


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


# ------------------------------------------------------------------------------------------------ plan checks
def step_ok(T, s, acts) -> bool:
    """acts (non-hold actions of one joint step) are a legal joint step in s (as rules.legal decides)."""
    if not acts:
        return False
    if len(acts) == 1:
        return R.check(T, s, acts[0]) is None
    x, y = acts
    if R.check(T, s, x) or R.check(T, s, y):
        return False
    sx, sy = R.apply(T, s, x), R.apply(T, s, y)
    return R.check(T, sx, y) is None and R.check(T, sy, x) is None and R.apply(T, sx, y) == R.apply(T, sy, x)


def run_plan(T, s, plan):
    """The states along plan from s ([s, ...]), or None if a step is not legal on the way."""
    out = [s]
    for acts in plan:
        if not step_ok(T, s, acts):
            return None
        s = R.apply_step(T, s, R.complete(s, acts))
        out.append(s)
    return out


# ------------------------------------------------------------------------------------------------ CP-SAT
def _hint(enc, plan):
    """Hint the encoding with plan (acts per step); steps beyond it are 'done'."""
    idx = {a: k for k, a in enumerate(enc.acts)}
    enc.m.ClearHints()
    for t in range(enc.H):
        want = {idx[a] for a in plan[t] if a in idx} if t < len(plan) else set()
        for k in range(len(enc.acts)):
            enc.m.AddHint(enc.x[k, t], int(k in want))
    for t in range(enc.H + 1):
        enc.m.AddHint(enc.z[t], int(t >= len(plan)))


def cp_plan(T, budget, workers, polish, hint=None, H=None):
    """Satisficing CP-SAT plan from T.init: any plan within horizon H (x1.5 if proved infeasible), then shortened
    for at most `polish` s. Returns (plan as lists of acts, status)."""
    from ortools.sat.python import cp_model
    import cpsat as C
    t0 = time.perf_counter()
    left = lambda: budget - (time.perf_counter() - t0)
    n = sum(1 for o in T.objects.values() if not o.fixed)
    H = max(H or 0, 3 * n + 12, len(hint) + 8 if hint else 0)
    while H <= 400 and left() > 0:
        enc = C.Encoding(T, H)
        if hint:
            _hint(enc, hint)
        s1 = C._solver(left(), workers)
        st = s1.Solve(enc.m)
        if st == cp_model.INFEASIBLE:
            H = int(math.ceil(1.5 * H))
            continue
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None, "timeout"
        best = [a for a in (enc.step_acts(s1, t) for t in range(H)) if a]
        if polish > 0 and left() > 0.05:
            enc.hint(s1)
            enc.m.Minimize(enc.steps)
            s2 = C._solver(min(polish, left()), workers)
            if s2.Solve(enc.m) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                b2 = [a for a in (enc.step_acts(s2, t) for t in range(H)) if a]
                if len(b2) <= len(best):
                    best = b2
        return best, "ok"
    return None, "timeout"


def cp_patch(T, waypoints, Hp, budget, workers):
    """A bridge of at most Hp steps from T.init to one of the waypoints [(state, steps still to run after it)] or
    to the goal, minimising bridge steps + steps still to run. Returns (bridge acts, waypoint index or -1 for the
    goal) or None."""
    from ortools.sat.python import cp_model
    import cpsat as C
    enc = C.Encoding(T, Hp, need_goal=False)
    m = enc.m
    e = [m.NewBoolVar(f"e{t}") for t in range(Hp)]                  # step t does something
    for t in range(Hp):
        xs = [enc.x[k, t] for k in range(len(enc.acts))]
        for x in xs:
            m.AddImplication(x, e[t])
        m.Add(e[t] <= sum(xs))
    choice, cost = [], []
    for j, (w, rest) in enumerate(waypoints):
        lits = [enc.loc[x][Hp].eq(w.loc.get(x)) for x in T.movable]
        lits += [enc.opn[g][Hp] if w.loc[g] == T.grasps[g].poses[1] else enc.opn[g][Hp].Not() for g in T.articulated]
        lits += [enc.hold[a][Hp].eq(w.hold[a]) for a in ARMS] + [enc.at[a][Hp].eq(w.at[a]) for a in ARMS]
        if any(x is False for x in lits):
            continue
        b = m.NewBoolVar(f"w{j}")
        enc.imply([b], lits)
        choice.append((b, j))
        cost.append(rest * b)
    g = m.NewBoolVar("goal")                                         # or reach the goal directly
    goal = []
    for x, r in T.goal.items():
        goal.append((enc.opn[x][Hp] if r == T.grasps[x].poses[1] else enc.opn[x][Hp].Not()) if x in T.grasps
                    else enc.loc[x][Hp].eq(r))
    if not any(x is False for x in goal):
        enc.imply([g], goal)
        choice.append((g, -1))
    if not choice:
        return None
    m.AddExactlyOne([b for b, _ in choice])
    m.Minimize(sum(e) + sum(cost))
    s = C._solver(budget, workers)
    if s.Solve(m) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    bridge = [a for a in (enc.step_acts(s, t) for t in range(Hp)) if a]
    j = next(j for b, j in choice if s.Value(b))
    return bridge, j


class CpController:
    def __init__(self, T, init_plan, repair, budget, workers, polish, patch_h):
        self.T, self.repair, self.budget, self.workers, self.polish, self.patch_h = \
            T, repair, budget, workers, polish, patch_h
        self.plan = None if init_plan is None else [list(a) for a in init_plan]
        self.expect = T.init                            # the state the plan expects now

    def _next(self, s, how):
        acts = self.plan.pop(0)
        self.expect = R.apply_step(self.T, s, R.complete(s, acts))
        return R.complete(s, acts), how

    def decide(self, s, disturbed):
        T = self.T
        if self.plan is None:
            return None, "no-initial-plan"
        if not disturbed and self.plan and step_ok(T, s, self.plan[0]):
            return self._next(s, "plan")
        t0 = time.perf_counter()
        left = lambda: self.budget - (time.perf_counter() - t0)
        hint = None
        if self.repair:
            for j in range(len(self.plan)):              # reuse: a suffix still valid from s that reaches the goal
                states = run_plan(T, s, self.plan[j:])
                if states and R.goal_holds(T, states[-1]):
                    self.plan = self.plan[j:]
                    return self._next(s, "reuse")
            old = run_plan(T, self.expect, self.plan) or [self.expect]   # the old plan's future states
            L = len(old) - 1
            got = cp_patch(T.with_init(s), [(w, L - j) for j, w in enumerate(old[:-1])], self.patch_h,
                           min(left(), max(1.0, self.budget / 3)), self.workers)
            if got is not None:
                bridge, j = got
                cand = bridge + ([] if j < 0 else self.plan[j:])
                states = run_plan(T, s, cand)
                if cand and states and R.goal_holds(T, states[-1]):
                    self.plan = cand
                    return self._next(s, "patch")
            hint = self.plan
        plan, status = cp_plan(T.with_init(s), left(), self.workers, self.polish, hint=hint)
        if plan is None:
            return None, "replan-timeout"
        states = run_plan(T, s, plan)
        if not plan or not states or not R.goal_holds(T, states[-1]):
            return None, "replan-invalid"
        self.plan = plan
        return self._next(s, "replan")


class GnnController:
    def __init__(self, T, mode):
        import graph as GR
        self.T, self.mode, self.st, self.seen = T, mode, GR.Static(T), set()

    def decide(self, s, disturbed):
        import prior_search as PS
        T = self.T
        self.seen.add(s.key())
        if self.mode == "search":
            step = PS.decide(T, self.st, s, self.seen)
            return step, ("policy" if step is not None else "stuck")
        c = R.legal(T, s)
        if not c:
            return None, "stuck"
        lp = PS.log_priors(self.st, [s], [c])[0]
        order = np.argsort(-lp)
        step = c[order[0]]
        if self.mode == "mask":
            for i in order:
                if R.apply_step(T, s, c[i]).key() not in self.seen:
                    step = c[i]
                    break
        return step, "policy"


# ------------------------------------------------------------------------------------------------ episode
def seed_of(task_id: str, p: float) -> int:
    return zlib.crc32(f"{task_id}|{p}".encode())


def episode(job):
    rec, ctl_name, p, cfg, init_plan = job
    T = task_from_json(rec["task_json"])
    if ctl_name in CPSAT:
        plan = None if init_plan is None else [[act_from_json(a) for a in st] for st in init_plan]
        ctl = CpController(T, plan, ctl_name == "cpsat-repair", cfg["budget"], cfg["workers"], cfg["polish"],
                           cfg["patch_h"])
    else:
        ctl = GnnController(T, ctl_name.split("-")[1])
    seed = seed_of(rec["id"], p)
    s, steps, n_dist, events, why = T.init, 0, 0, [], "step-limit"
    limit = 10 * rec["objects"] + 20
    t_start = time.perf_counter()
    while steps < limit:
        disturbed = False
        if steps > 0 and random.Random(seed * 1000 + steps).random() < p:
            s2 = perturb(T, s, random.Random(seed * 1000 + steps + 500))
            if s2 is not None:
                s, disturbed, n_dist = s2, True, n_dist + 1
        if R.goal_holds(T, s):
            why = "ok"
            break
        t0 = time.perf_counter()
        step, how = ctl.decide(s, disturbed)
        dt = time.perf_counter() - t0
        events.append([round(dt, 5), int(disturbed), how])
        if step is None:
            why = how
            break
        s = R.apply_step(T, s, step)
        steps += 1
    if R.goal_holds(T, s):
        why = "ok"
    return {"id": rec["id"], "set": rec["set"], "objects": rec["objects"], "ctl": ctl_name, "p": p,
            "ok": why == "ok", "why": why, "steps": steps, "disturbances": n_dist, "events": events,
            "wall_s": round(time.perf_counter() - t_start, 3)}


# ------------------------------------------------------------------------------------------------ commands
def _init_job(job):
    rec, budget, workers = job
    T = task_from_json(rec["task_json"])
    t0 = time.perf_counter()
    plan, status = cp_plan(T, budget, workers, polish=budget)
    return {"id": rec["id"], "status": status, "time_s": round(time.perf_counter() - t0, 2),
            "T": len(plan) if plan else None, "plan": [[act_to_json(a) for a in st] for st in plan] if plan else None}


def cmd_init(args):
    BENCH.mkdir(parents=True, exist_ok=True)
    out = BENCH / "e2_init.jsonl"
    done = {r["id"] for r in jsonl(out)}
    recs = [r for r in load_sets(args.sets) if r["id"] not in done]
    print(f"e2 init: {len(recs)} tasks to plan ({len(done)} done), {args.budget} s, {args.workers} workers x {args.j}",
          flush=True)
    t0 = time.time()
    with Pool(args.j, maxtasksperchild=1) as pool, open(out, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(_init_job, [(r, args.budget, args.workers) for r in recs]), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"  {i}/{len(recs)}  {r['id']:28s} T={r['T']} {r['time_s']} s  ({time.time() - t0:.0f} s)",
                  flush=True)


def cmd_run(args):
    BENCH.mkdir(parents=True, exist_ok=True)
    recs = load_sets(args.sets)
    init = {r["id"]: r["plan"] for r in jsonl(BENCH / "e2_init.jsonl")}
    cfg = {"budget": args.replan_budget, "workers": args.workers, "polish": args.polish, "patch_h": args.patch_h}
    for ctl in args.ctl:
        name = f"{ctl}_{args.run}" if ctl in GNN else ctl
        out = BENCH / f"e2_{name}.jsonl"
        done = {(r["id"], r["p"]) for r in jsonl(out)}
        if ctl in CPSAT:
            missing = [r["id"] for r in recs if r["id"] not in init]
            if missing:
                sys.exit(f"{len(missing)} tasks have no initial plan yet: run `init` first ({missing[:3]} ...)")
        jobs = [(r, ctl, p, cfg, init.get(r["id"])) for p in args.p for r in recs if (r["id"], p) not in done]
        jobs.sort(key=lambda j: -j[0]["objects"])
        print(f"e2 {name}: {len(jobs)} episodes ({len(done)} done)", flush=True)
        t0 = time.time()
        if ctl in GNN:
            import prior_search as PS
            pool = Pool(args.j, initializer=PS._init, initargs=(args.run, 3, 3, "prior"))
        else:
            pool = Pool(args.j, maxtasksperchild=20)
        with pool, open(out, "a") as fh:
            for i, r in enumerate(pool.imap_unordered(episode, jobs), 1):
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                if ctl in CPSAT or i % 100 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}  {r['id']:28s} p={r['p']} {r['why']:14s} steps={r['steps']} "
                          f"dist={r['disturbances']} {r['wall_s']} s  ({time.time() - t0:.0f} s)", flush=True)


def _pct(xs, q):
    return float(np.percentile(xs, q)) if xs else float("nan")


def _fmt_s(x):
    if x != x:
        return "-"
    return f"{1000 * x:.0f}ms" if x < 1 else f"{x:.1f}s"


def cmd_report(args):
    files = {c: BENCH / (f"e2_{c}_{args.run}.jsonl" if c in GNN else f"e2_{c}.jsonl") for c in GNN + CPSAT}
    res = {c: jsonl(f) for c, f in files.items()}
    ctls = [c for c in GNN + CPSAT if res[c]]
    init = {r["id"]: r for r in jsonl(BENCH / "e2_init.jsonl")}
    best = defaultdict(lambda: None)                     # (id, p) -> fewest steps of any controller that succeeded
    for c in ctls:
        for r in res[c]:
            if r["ok"]:
                k = (r["id"], r["p"])
                best[k] = r["steps"] if best[k] is None else min(best[k], r["steps"])
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    say(f"E2 recovery benchmark: GNN {args.run} vs CP-SAT replanning; controllers: {', '.join(ctls)}")
    nip = [i for i, r in init.items() if not r["plan"]]
    say(f"initial CP-SAT plan (100 s): {len(init) - len(nip)}/{len(init)} tasks, median "
        f"{_fmt_s(float(np.median([r['time_s'] for r in init.values()]))) if init else '-'}"
        + (f"; no plan for {len(nip)} (CP-SAT controllers fail these: 'no-initial-plan')" if nip else ""))
    say("recovery latency = time from a disturbance to the next chosen step; steps/best = executed steps over the "
        "fewest any controller needed on the same (task, p)")
    sets = list(dict.fromkeys(r["set"] for c in ctls for r in res[c]))
    ps = sorted({r["p"] for c in ctls for r in res[c]})
    hdr = (f"  {'controller':14s} {'success':>9s} {'steps/best':>10s} {'dist/ep':>7s} {'recov p50':>9s} "
           f"{'p95':>7s} {'max':>7s} {'>0.1s':>6s} {'>1s':>5s} {'>10s':>5s} {'decide/ep':>9s}  recovered by / failures")
    for name in sets + ["ALL"]:
        for p in ps:
            say()
            say(f"{name}  p={p}")
            say(hdr)
            for c in ctls:
                rows = [r for r in res[c] if r["p"] == p and (name == "ALL" or r["set"] == name)]
                if not rows:
                    continue
                ok = [r for r in rows if r["ok"]]
                ratio = [r["steps"] / best[(r["id"], p)] for r in ok if best[(r["id"], p)]]
                rec_t = [e[0] for r in rows for e in r["events"] if e[1]]
                tot = [sum(e[0] for e in r["events"]) for r in rows]
                hows = defaultdict(int)
                for r in rows:
                    for e in r["events"]:
                        if e[1]:
                            hows[e[2]] += 1
                fails = defaultdict(int)
                for r in rows:
                    if not r["ok"]:
                        fails[r["why"]] += 1
                share = lambda th: f"{100 * np.mean([t > th for t in rec_t]):.0f}%" if rec_t else "-"
                extra = ", ".join(f"{k} {v}" for k, v in sorted(hows.items()) if k != "policy")
                extra += ("  | " + ", ".join(f"{k} {v}" for k, v in sorted(fails.items()))) if fails else ""
                say(f"  {c:14s} {len(ok):>4d}/{len(rows):<4d} {np.mean(ratio) if ratio else float('nan'):10.3f} "
                    f"{np.mean([r['disturbances'] for r in rows]):7.2f} {_fmt_s(_pct(rec_t, 50)):>9s} "
                    f"{_fmt_s(_pct(rec_t, 95)):>7s} {_fmt_s(max(rec_t) if rec_t else float('nan')):>7s} "
                    f"{share(0.1):>6s} {share(1):>5s} {share(10):>5s} {_fmt_s(float(np.mean(tot))):>9s}  {extra}")
    # head to head on success, all sets
    if len(ctls) > 1:
        say()
        say("head to head (all sets): episodes only A solves / only B solves")
        idx = {c: {(r["id"], r["p"]): r for r in res[c]} for c in ctls}
        for a in [c for c in ctls if c in GNN]:
            for b in [c for c in ctls if c in CPSAT]:
                for p in ps:
                    ks = [k for k in idx[a] if k in idx[b] and k[1] == p]
                    oa = sum(1 for k in ks if idx[a][k]["ok"] and not idx[b][k]["ok"])
                    ob = sum(1 for k in ks if idx[b][k]["ok"] and not idx[a][k]["ok"])
                    say(f"  {a:12s} vs {b:14s} p={p:<5}  n={len(ks):4d}  only {a} {oa:4d}  only {b} {ob:4d}")
    (BENCH / f"e2_report_{args.run}.txt").write_text("\n".join(lines) + "\n")
    print(f"-> {BENCH / f'e2_report_{args.run}.txt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init")
    a.add_argument("--sets", nargs="+", default=SETS)
    a.add_argument("--budget", type=float, default=100.0)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("-j", type=int, default=4)
    a = sub.add_parser("run")
    a.add_argument("--ctl", nargs="+", required=True, choices=GNN + CPSAT)
    a.add_argument("--run", default="m3d4", help="GNN model (gnn-* controllers)")
    a.add_argument("--sets", nargs="+", default=SETS)
    a.add_argument("--p", type=float, nargs="+", default=PS_DEFAULT, help="disturbance probability per step")
    a.add_argument("--replan-budget", type=float, default=30.0, help="CP-SAT seconds per disturbance")
    a.add_argument("--polish", type=float, default=2.0, help="CP-SAT seconds to shorten a replan once found")
    a.add_argument("--patch-h", type=int, default=8, help="longest CP-SAT bridge back onto the old plan")
    a.add_argument("--workers", type=int, default=8, help="CP-SAT threads")
    a.add_argument("-j", type=int, default=4)
    a = sub.add_parser("report")
    a.add_argument("--run", default="m3d4")
    args = ap.parse_args()
    if getattr(args, "budget", 0) > 100:
        sys.exit("budget is capped at 100 s")
    {"init": cmd_init, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
