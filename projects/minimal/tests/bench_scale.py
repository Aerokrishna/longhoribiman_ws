#!/usr/bin/env python
"""E1: scale benchmark, GNN policy vs CP-SAT, on tasks larger than anything in training.

Claim under test (RAL_draft.tex, "Why a learned policy", Scale): the policy keeps solving tasks as they grow, while
CP-SAT, even when it is not asked to prove optimality, stops finding plans (or good plans) within its budget.

Tasks (`make`), all with the training module / structure types, only larger:
    mix-N        random training modules added until exactly N movable objects, N in --sizes (default 4..20)
    transfer-k   k items across the table through shared spots (stress set: k <= 4)
    swap-n       cyclic swap of n items (stress set: n <= 4)
    chain-n      make-room chain of n items (stress set: n <= 5)
    multigate-m  one joint gating m compartments (stress set: m <= 3)

Methods:
    gnn          the policy (greedy / mask / search as in eval_large.py); no reference plan is used (step limit
                 10 x objects + 20)
    teacher      cpsat.plan's first stage as used for labelling: 1 worker, horizon 12, +8 while proved infeasible
                 (H_max raised from 68 to 400 so that horizon is never the limit), minimise joint steps
    sat          the strongest plain CP-SAT found here: 8 workers, one horizon 3 x objects + 12 (x1.5 if proved
                 infeasible), first ANY plan (no objective), then minimise joint steps from it (hinted). On a
                 10-object task it found a plan in 24 s where teacher-style and larger-horizon variants found none
                 in 30 s (a 6 x objects + 12 horizon: 280k variables at 20 objects, nothing found)
CP-SAT runs once at the full budget (max 100 s) and records every improving plan with its time, so the quality at
any smaller budget (1, 3, 10, 30 s) is read from the same run. The lower bound (last infeasible horizon + 1, and the
solver's best bound) gives an optimality gap even when nothing is proved. Every final plan is replayed with rules.py.

    python tests/bench_scale.py make                                    -> data/bench_scale.jsonl
    python tests/bench_scale.py gnn --run m3d4 -j 32                    -> out/bench/gnn_m3d4.jsonl
    python tests/bench_scale.py cpsat --config teacher -j 32            -> out/bench/cpsat_teacher.jsonl
    python tests/bench_scale.py cpsat --config sat --workers 8 -j 4     -> out/bench/cpsat_sat.jsonl
    python tests/bench_scale.py report --run m3d4                       -> tables, out/bench/report_m3d4.txt
Results are appended per task, so every step resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np  # noqa: E402

import generator as G  # noqa: E402
import rules as R  # noqa: E402
from builder import Builder  # noqa: E402
from task import task_from_json, task_to_json  # noqa: E402

ROOT = HERE.parent
DATA = Path(os.environ.get("BENCH_DATA", ROOT / "data" / "bench_scale.jsonl"))     # overrides: smoke tests
BENCH = Path(os.environ.get("BENCH_OUT", ROOT / "out" / "bench"))
MIX_SIZES = (4, 6, 8, 10, 12, 15, 20)
STRUCT_SIZES = {"transfer": (4, 6, 8, 10), "swap": (4, 5, 6, 8), "chain": (5, 7, 9, 12), "multigate": (3, 4, 5)}
BUDGETS = (1, 3, 10, 30, 100)


# ------------------------------------------------------------------------------------------------ tasks
def mix_task(n: int, seed: int):
    """Training modules (no held-out container types) added one by one until exactly n movable objects."""
    rng = np.random.default_rng([seed, 9_000 + n])
    for _ in range(500):
        g = G.Gen(f"mix{n}-{seed}", rng)
        G.table(g)
        mods = []
        while sum(1 for o in g.objects.values() if not o.fixed) < n:
            m, kw = G._random_module(rng, False, bool(rng.random() < 0.5))
            G.MODULES[m](g, **kw)
            mods.append([m, kw])
        k = sum(1 for o in g.objects.values() if not o.fixed)
        if k != n:
            continue
        g.meta = {"family": f"mix-{n}", "seed": seed, "modules": mods,
                  "categories": sorted({G.category(m, kw) for m, kw in mods}), "objects": k}
        T = g.task()
        if not R.validate(T, T.init) and not R.goal_holds(T, T.init):
            return T
    raise RuntimeError(f"no mix task with {n} objects for seed {seed}")


def struct_task(fam: str, size: int, seed: int):
    import stress_set as SS
    for attempt in range(50):                           # redraw if the table runs out of spots
        rng = np.random.default_rng([seed, 9_100 + list(STRUCT_SIZES).index(fam), size, attempt])
        kw = {"transfer": lambda: dict(k=size, t=int(rng.choice([1, 2])), air=bool(rng.random() < 0.5),
                                       busy=bool(rng.random() < 0.3)),
              "swap": lambda: dict(n=size, buf=int(rng.choice([0, 1]))),
              "chain": lambda: dict(n=size, blocked=bool(rng.random() < 0.5)),
              "multigate": lambda: dict(m=size)}[fam]()
        b = Builder(f"{fam}{size}-{seed}")
        try:
            SS.BUILD[fam](b, rng, **kw)
            break
        except IndexError:
            continue
    else:
        raise RuntimeError(f"no {fam}-{size} task for seed {seed}")
    b.meta = {"family": f"{fam}-{size}", "seed": seed, "modules": [[fam, kw]], "categories": ["stress"],
              "objects": sum(1 for o in b.objects.values() if not o.fixed)}
    return b.task()


def cmd_make(args):
    recs = []
    for n in args.sizes:
        for i in range(args.per_mix):
            T = mix_task(n, 4_000_000 + 1000 * n + i)
            recs.append({"id": f"mix-{n}/{i}", "group": "mix", "size": n, "objects": T.meta["objects"],
                         "task_json": task_to_json(T)})
    for fam, sizes in STRUCT_SIZES.items():
        if fam not in args.struct:
            continue
        for size in sizes:
            for i in range(args.per_struct):
                T = struct_task(fam, size, 4_500_000 + 1000 * size + i)
                if R.validate(T, T.init) or R.goal_holds(T, T.init):
                    continue
                recs.append({"id": f"{fam}-{size}/{i}", "group": fam, "size": size, "objects": T.meta["objects"],
                             "task_json": task_to_json(T)})
    DATA.write_text("".join(json.dumps(r) + "\n" for r in recs))
    by = defaultdict(list)
    for r in recs:
        by[(r["group"], r["size"])].append(r)
    for (g, n), rs in by.items():
        T = task_from_json(rs[0]["task_json"])
        print(f"{g:10s} {n:3d}  {len(rs):3d} tasks  objects {rs[0]['objects']:3d}  regions {len(T.regions):3d}  "
              f"legal steps at s0 {len(R.legal(T, T.init))}")
    print(f"{len(recs)} tasks -> {DATA}")


def load_tasks():
    return [json.loads(x) for x in DATA.read_text().splitlines()]


def done_ids(path: Path, key=lambda r: r["id"]) -> set:
    return {key(json.loads(x)) for x in path.read_text().splitlines()} if path.exists() else set()


# ------------------------------------------------------------------------------------------------ GNN
def gnn_episode(job):
    import graph as GR
    import prior_search as PS
    rec, mode = job
    T = task_from_json(rec["task_json"])
    t0 = time.perf_counter()
    st, s, steps, seen = GR.Static(T), T.init, 0, set()
    limit = 10 * rec["objects"] + 20
    first = None
    while not R.goal_holds(T, s) and steps < limit:
        seen.add(s.key())
        if mode == "search":
            step = PS.decide(T, st, s, seen)
        else:
            c = R.legal(T, s)
            if not c:
                break
            lp = PS.log_priors(st, [s], [c])[0]
            order = np.argsort(-lp)
            step = c[order[0]]
            if mode == "mask":
                for i in order:
                    if R.apply_step(T, s, c[i]).key() not in seen:
                        step = c[i]
                        break
        if step is None:
            break
        if first is None:
            first = time.perf_counter() - t0
        s = R.apply_step(T, s, step)
        steps += 1
    wall = time.perf_counter() - t0
    return {"id": rec["id"], "mode": mode, "ok": bool(R.goal_holds(T, s)), "steps": steps,
            "time_s": round(wall, 3), "first_s": round(first or 0.0, 4), "ms": round(1000 * wall / max(steps, 1), 2)}


def cmd_gnn(args):
    import prior_search as PS
    out = BENCH / f"gnn_{args.run}.jsonl"
    BENCH.mkdir(parents=True, exist_ok=True)
    done = done_ids(out, key=lambda r: (r["id"], r["mode"]))
    recs = load_tasks()
    jobs = [(r, m) for r in recs for m in args.modes if (r["id"], m) not in done]
    print(f"gnn {args.run}: {len(jobs)} episodes to run ({len(done)} done)", flush=True)
    t0 = time.time()
    with Pool(args.j, initializer=PS._init, initargs=(args.run, 3, 3, "prior")) as pool, open(out, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(gnn_episode, jobs), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ CP-SAT
def cpsat_run(job):
    """One task, one configuration, the full budget; every improving plan is recorded with its time."""
    from ortools.sat.python import cp_model
    import cpsat as C
    rec, config, budget, workers = job
    T = task_from_json(rec["task_json"])
    t0 = time.perf_counter()
    left = lambda: budget - (time.perf_counter() - t0)

    class Incumbents(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            super().__init__()
            self.sols = []

        def on_solution_callback(self):
            self.sols.append([round(time.perf_counter() - t0, 3), int(round(self.ObjectiveValue()))])

    if config == "teacher":
        H, grow, workers = 12, (lambda h: h + 8), 1
    else:                                               # sat: one generous horizon, x1.5 if proved infeasible
        H, grow = 3 * rec["objects"] + 12, (lambda h: int(math.ceil(1.5 * h)))
    H_max, lb, horizons, build_s = 400, 1, [], 0.0
    sols, plan_steps, status, bound = [], None, "TIMEOUT", None
    while H <= H_max and left() > 0:
        tb = time.perf_counter()
        enc = C.Encoding(T, H)
        build_s += time.perf_counter() - tb
        if left() <= 0:
            status = "TIMEOUT_BUILD"
            break
        pre = []
        if config == "sat":                    # satisficing first: any plan within H, no objective
            s1 = C._solver(left(), workers)
            st1 = s1.Solve(enc.m)
            horizons.append({"H": H, "status": "feas-" + s1.StatusName(st1), "solve_s": round(s1.WallTime(), 2)})
            if st1 == cp_model.INFEASIBLE:
                lb = max(lb, H + 1)
                H = grow(H)
                continue
            if st1 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                status = "UNKNOWN"
                break
            first = [enc.step_acts(s1, t) for t in range(H)]
            first = [a for a in first if a]                 # idle steps dropped
            pre = [[round(time.perf_counter() - t0, 3), len(first)]]
            plan_steps, status = first, "FEASIBLE"
            enc.hint(s1)
            if left() <= 0:
                sols = pre
                break
        solver = C._solver(left(), workers)
        enc.m.Minimize(enc.steps)
        cb = Incumbents()
        st = solver.Solve(enc.m, cb)
        name = solver.StatusName(st)
        horizons.append({"H": H, "status": name, "vars": len(enc.m.Proto().variables),
                         "solve_s": round(solver.WallTime(), 2)})
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            sols = pre + [x for x in cb.sols if not pre or x[1] < pre[0][1]]
            Ts = int(round(solver.ObjectiveValue()))
            bound = int(math.ceil(solver.BestObjectiveBound() - 1e-6))
            lb = max(lb, bound)
            best = [a for a in (enc.step_acts(solver, t) for t in range(Ts)) if a]
            if plan_steps is None or len(best) <= len(plan_steps):
                plan_steps = best
            status = name
            break
        if pre:                                         # the satisficing plan stands
            sols = pre
            break
        if st == cp_model.INFEASIBLE:
            lb = max(lb, H + 1)
            H = grow(H)
            continue
        status = name                                   # UNKNOWN: no plan and no proof within the budget
        break
    valid, T_final = None, None
    if plan_steps is not None:
        try:
            steps = C.replay(T, plan_steps)
            s = T.init
            for x in steps:
                s = R.apply_step(T, s, x)
            valid, T_final = bool(R.goal_holds(T, s)), len(steps)
        except ValueError as e:
            valid = False
            status += f" invalid: {e}"
    if not sols and T_final is not None:
        sols = [[round(time.perf_counter() - t0, 3), T_final]]
    return {"id": rec["id"], "config": config, "budget": budget, "workers": workers, "status": status,
            "T": T_final, "valid": valid, "proved": status == "OPTIMAL", "lb": lb, "incumbents": sols,
            "time_s": round(time.perf_counter() - t0, 2), "build_s": round(build_s, 2), "horizons": horizons}


def cmd_cpsat(args):
    out = BENCH / f"cpsat_{args.config}.jsonl"
    BENCH.mkdir(parents=True, exist_ok=True)
    done = done_ids(out)
    recs = [r for r in load_tasks() if r["id"] not in done]
    recs.sort(key=lambda r: -r["objects"])              # largest first: better load balance at the end
    jobs = [(r, args.config, args.budget, args.workers) for r in recs]
    print(f"cpsat {args.config}: {len(jobs)} tasks to run ({len(done)} done), budget {args.budget} s, "
          f"{1 if args.config == 'teacher' else args.workers} worker(s) x {args.j} in parallel", flush=True)
    t0 = time.time()
    with Pool(args.j, maxtasksperchild=1) as pool, open(out, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(cpsat_run, jobs), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"  {i}/{len(jobs)}  {r['id']:16s} {r['status']:10.10s} T={r['T']} lb={r['lb']} "
                  f"{r['time_s']} s  ({time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------------------------------------------------------------ report
def at_budget(r, b):
    """CP-SAT's plan length had it been stopped at b seconds (None: no plan yet)."""
    if b > r["budget"] + 1e-9:
        return "missing"                                # the run had a smaller budget
    if not r.get("valid"):
        return None
    best = None
    for t, v in r["incumbents"]:
        if t <= b:
            best = v if best is None else min(best, v)
    return best


def cmd_report(args):
    recs = load_tasks()
    gnn = defaultdict(dict)
    p = BENCH / f"gnn_{args.run}.jsonl"
    if p.exists():
        for x in p.read_text().splitlines():
            r = json.loads(x)
            gnn[r["mode"]][r["id"]] = r
    cp = {}
    for cfg in ("teacher", "sat"):
        q = BENCH / f"cpsat_{cfg}.jsonl"
        cp[cfg] = {json.loads(x)["id"]: json.loads(x) for x in q.read_text().splitlines()} if q.exists() else {}
    modes = [m for m in ("greedy", "mask", "search") if gnn[m]]
    budgets = sorted(set(BUDGETS) | set(args.budgets))
    cfgs = [c for c in ("teacher", "sat") if cp[c]]

    # tasks CP-SAT proved to have no plan within the GNN's step limit (the generator can make unsolvable
    # combinations; training keeps only proved tasks) are left out of every table
    def impossible(rec):
        hs = [h["H"] for c in cfgs if rec["id"] in cp[c] for h in cp[c][rec["id"]]["horizons"] if "INFEAS" in h["status"]]
        return max(hs or [0]) >= 10 * rec["objects"] + 20
    dropped = [r["id"] for r in recs if impossible(r)]
    recs = [r for r in recs if not impossible(r)]

    # per task: every method's plan length (None = no plan), the best known length and the lower bound
    rows = []
    for rec in recs:
        L = {}
        for m in modes:
            g = gnn[m].get(rec["id"])
            L[f"gnn-{m}"] = (g["steps"] if g["ok"] else None) if g else "missing"
        for c in cfgs:
            r = cp[c].get(rec["id"])
            for b in budgets:
                L[f"{c}@{b}"] = at_budget(r, b) if r else "missing"
        found = [v for v in L.values() if isinstance(v, int)]
        lb = max([cp[c][rec["id"]]["lb"] for c in cfgs if rec["id"] in cp[c]] or [0])
        rows.append({"rec": rec, "L": L, "best": min(found) if found else None, "lb": lb})

    lines = []
    say = lambda s="": (print(s), lines.append(s))
    say(f"E1 scale benchmark, GNN {args.run} vs CP-SAT ({', '.join(cfgs) or 'no CP-SAT results'}); "
        f"{len(recs)} tasks")
    say(f"left out: {len(dropped)} tasks proved to have no plan within the step limit ({', '.join(dropped[:8])}"
        f"{' ...' if len(dropped) > 8 else ''})")
    say("per cell: solved/n  mean steps / best known (over solved)   [best known = shortest plan any method found]")
    show = [f"gnn-{m}" for m in modes] + [f"{c}@{b}" for c in cfgs for b in args.budgets]
    groups = list(dict.fromkeys((r["rec"]["group"], r["rec"]["size"]) for r in rows))
    for grp in dict.fromkeys(g for g, _ in groups):
        say()
        say(f"{grp:12s} " + "".join(f"{m:>17s}" for m in show) + "   best/lb  proved")
        for g, n in [x for x in groups if x[0] == grp]:
            rs = [r for r in rows if r["rec"]["group"] == g and r["rec"]["size"] == n]
            cells = []
            for m in show:
                vals = [(r["L"][m], r["best"]) for r in rs if r["L"][m] != "missing"]
                if not vals:
                    cells.append(f"{'-':>17s}")
                    continue
                ok = [(v, b) for v, b in vals if v is not None]
                ratio = f"{np.mean([v / b for v, b in ok]):.2f}" if ok else "  - "
                cells.append(f"{len(ok):>4d}/{len(vals):<3d} {ratio:>6s}   ")
            gap = [r["best"] / r["lb"] for r in rs if r["best"] and r["lb"]]
            proved = sum(1 for r in rs for c in cfgs if cp[c].get(r["rec"]["id"], {}).get("proved"))
            say(f"{'n=' + str(n):12s} " + "".join(cells) + f"   {np.mean(gap) if gap else float('nan'):6.2f}  "
                f"{proved:4d}")

    # head to head: the GNN's best runtime mode against each CP-SAT configuration at each budget
    if modes and cfgs:
        g_m = "gnn-search" if "search" in modes else f"gnn-{modes[-1]}"
        say()
        say(f"head to head, {g_m} vs CP-SAT (all tasks): only GNN solves / only CP-SAT solves / both: GNN shorter, "
            f"equal, CP-SAT shorter")
        for c in cfgs:
            for b in budgets:
                m = f"{c}@{b}"
                pairs = [(r["L"][g_m], r["L"][m]) for r in rows if "missing" not in (r["L"][g_m], r["L"][m])]
                og = sum(1 for a, z in pairs if a is not None and z is None)
                oc = sum(1 for a, z in pairs if a is None and z is not None)
                both = [(a, z) for a, z in pairs if a is not None and z is not None]
                say(f"  {m:12s} n={len(pairs):4d}  only GNN {og:4d}  only CP-SAT {oc:4d}  "
                    f"GNN shorter {sum(a < z for a, z in both):4d}  equal {sum(a == z for a, z in both):4d}  "
                    f"CP-SAT shorter {sum(a > z for a, z in both):4d}")
        say()
        say("decision / planning time (median over tasks; GNN: whole episode and per decision, CP-SAT: first plan)")
        for m in modes:
            keep = {r["id"] for r in recs}
            ts = [r["time_s"] for i, r in gnn[m].items() if i in keep]
            ms = [r["ms"] for i, r in gnn[m].items() if i in keep]
            say(f"  gnn-{m:8s} episode {np.median(ts):7.2f} s (max {max(ts):.1f})   per decision {np.median(ms):6.1f} ms "
                f"(max {max(ms):.0f})")
        for c in cfgs:
            keep = {r["id"] for r in recs}
            fs = [r["incumbents"][0][0] for i, r in cp[c].items() if i in keep and r["incumbents"] and r.get("valid")]
            nf = sum(1 for i, r in cp[c].items() if i in keep and not (r["incumbents"] and r.get("valid")))
            bud = max(r["budget"] for r in cp[c].values())
            say(f"  {c:12s} first plan {np.median(fs) if fs else float('nan'):7.2f} s (max "
                f"{max(fs) if fs else float('nan'):.1f}), no plan within {bud:g} s: {nf}")
    invalid = [(c, i) for c in cfgs for i, r in cp[c].items() if r.get("valid") is False]
    if invalid:
        say(f"INVALID CP-SAT plans (should be none): {invalid[:10]}")
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / f"report_{args.run}.txt").write_text("\n".join(lines) + "\n")
    print(f"-> {BENCH / f'report_{args.run}.txt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("--sizes", type=int, nargs="+", default=list(MIX_SIZES))
    a.add_argument("--per-mix", type=int, default=30)
    a.add_argument("--per-struct", type=int, default=10)
    a.add_argument("--struct", nargs="*", default=list(STRUCT_SIZES))
    a = sub.add_parser("gnn")
    a.add_argument("--run", required=True)
    a.add_argument("--modes", nargs="+", default=["greedy", "mask", "search"])
    a.add_argument("-j", type=int, default=8)
    a = sub.add_parser("cpsat")
    a.add_argument("--config", choices=("teacher", "sat"), required=True)
    a.add_argument("--budget", type=float, default=100.0)
    a.add_argument("--workers", type=int, default=8, help="CP-SAT workers per task (sat only; teacher uses 1)")
    a.add_argument("-j", type=int, default=4, help="tasks in parallel")
    a = sub.add_parser("report")
    a.add_argument("--run", required=True)
    a.add_argument("--budgets", type=int, nargs="+", default=[10, 100], help="CP-SAT budgets shown in the tables")
    args = ap.parse_args()
    if getattr(args, "budget", 0) > 100:
        sys.exit("budget is capped at 100 s")
    {"make": cmd_make, "gnn": cmd_gnn, "cpsat": cmd_cpsat, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
