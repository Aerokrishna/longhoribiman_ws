#!/usr/bin/env python
"""Benchmark: CP-SAT on the minimal model vs the Boolean Z3 planner on the alphabi PDDL tasks (common/domain.pddl).

Solvers (objective "steps" for all: fewest joint steps, then lockstep duration, then energy):
    z3     projects/z3_smt/smt_planner.py on the alphabi domain (16 operators, Boolean atoms)
    cp1    projects/cpsat: CP-SAT, minimal model, 1 worker, deep-bin rule dropped (the agreed default)
    cp1k   CP-SAT, minimal model, 1 worker, deep-bin rule kept (same rules as the PDDL domain: compare T* with z3)
    cp8    CP-SAT, minimal model, 8 workers, rule dropped

Task sets: env (pddl/tasks env1-5), gen (projects/common/tasks/gen), new (generator families, new seeds), scale
(rearrange with k = 2..10 items). New and scale tasks are written to projects/alphabi/benchmark/tasks/.

    python bench.py make                       # write the new / scale tasks
    python bench.py run --budget 180 -j 4      # every job, one subprocess each, results in out/bench/
    python bench.py job <solver> <task.pddl>   # one job (used by run)
    python bench.py report                     # out/summary.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "out" / "bench"
GEN = ROOT / "projects" / "common" / "tasks" / "gen"
sys.path[:0] = [str(ROOT / "projects" / d) for d in ("common", "z3_smt", "cpsat")]

SOLVERS = ("z3", "cp1", "cp1k", "cp8")


def task_sets() -> dict[str, list[Path]]:
    return {"env": sorted((ROOT / "pddl" / "tasks").glob("env*.pddl")),
            "gen": sorted(GEN.glob("*.pddl")),
            "new": sorted((HERE / "tasks" / "new").glob("*.pddl")),
            "scale": sorted((HERE / "tasks" / "scale").glob("*.pddl"))}


def make(per_family: int, seed0: int, scale_k: range, scale_seeds: int):
    import generator as G
    seen = {G.key(G.build(f, s)[0]) for f in G.FAMILIES for s in range(0, 40)
            if (GEN / f"{f}-{s}.pddl").exists()}
    out = HERE / "tasks" / "new"
    out.mkdir(parents=True, exist_ok=True)
    for fam in G.FAMILIES:
        for s in range(seed0, seed0 + per_family):
            pr, meta = G.build(fam, s)
            if G.key(pr) not in seen:
                (out / f"{meta['name']}.pddl").write_text(G.to_pddl(pr, meta))
    out = HERE / "tasks" / "scale"
    out.mkdir(parents=True, exist_ok=True)
    for k in scale_k:
        G.FAMILIES[f"rearrange{k}"] = ([("rearrange", k)], (0, 99))
        for s in range(scale_seeds):
            pr, meta = G.build(f"rearrange{k}", s)
            (out / f"{meta['name']}.pddl").write_text(G.to_pddl(pr, meta))
    for name, paths in task_sets().items():
        print(f"{name}: {len(paths)} tasks")


def items_of(path: Path) -> int:
    from pddl_ground import parse_problem
    return sum(1 for _, t in parse_problem(path.read_text()).objects if t == "item")


def job(solver: str, path: Path, budget: float) -> dict:
    t0 = time.perf_counter()
    rec = {"task": path.stem, "solver": solver, "items": items_of(path)}
    if solver == "z3":
        import problem as P
        import smt_planner
        from joint import plan_cost
        pr = P.parse_problem(path.read_text())
        task = P.make_task(pr, P.fluents(pr))
        rec.update(atoms=len(task.atoms), ground_actions=len(task.actions))
        plan, st = smt_planner.plan(task, "steps", max_T=72, budget=budget)
        rec.update(ok=plan is not None, time=time.perf_counter() - t0, time_T_star=st.get("horizons", [[0, 0, None]])[-1][2])
        if plan is not None:
            rec.update(plan_cost(plan), T_star_proved=st.get("T_star_proved"),
                       costs_proved=st.get("costs_proved_at_T_star"),
                       plan=[[a.name for a in s] for s in plan])
        return rec
    import check
    import model as Mo
    import planner as Pl
    M = Mo.load(path, keep_retrievable=solver == "cp1k")
    r = Pl.plan(M, budget=budget, workers=8 if solver == "cp8" else 1)
    st = r.stats
    rec.update(ok=r.plan is not None, time=time.perf_counter() - t0, time_T_star=st.get("time_T_star"),
               state_variables=st["state_variables"], lifted_actions=st["lifted_actions"],
               model_vars=st.get("model_vars"), model_constraints=st.get("model_constraints"),
               horizons=st["horizons"], reason=st.get("reason"))
    if r.plan is not None:
        rec.update(Pl.plan_cost(M, r.plan), T_star_proved=st["T_star_proved"], proved=st.get("proved"),
                   sim_errors=Mo.simulate(M, r.plan), pddl_errors=check.pddl_check(path, M, r.plan),
                   plan=[[f"{x.silo(M)} {x}" for x in s] for s in r.plan])
    return rec


def run(budget: float, jobs: int, solvers, sets):
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(s, p) for name in sets for p in task_sets()[name] for s in solvers
            if not (OUT / f"{p.stem}__{s}.json").exists()]
    single = [j for j in todo if j[0] != "cp8"]
    multi = [j for j in todo if j[0] == "cp8"]
    print(f"{len(todo)} jobs ({len(single)} single-thread, {len(multi)} cp8)", flush=True)

    def one(item):
        s, p = item
        out = OUT / f"{p.stem}__{s}.json"
        t0 = time.perf_counter()
        try:
            proc = subprocess.run([sys.executable, __file__, "job", s, str(p), "--budget", str(budget)],
                                  capture_output=True, text=True, timeout=budget + 60)
            rec = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 else \
                {"task": p.stem, "solver": s, "ok": False, "error": proc.stderr[-2000:]}
        except subprocess.TimeoutExpired:
            rec = {"task": p.stem, "solver": s, "ok": False, "timeout": True, "time": time.perf_counter() - t0}
        rec.setdefault("items", items_of(p))
        out.write_text(json.dumps(rec) + "\n")
        print(f"{p.stem:<28} {s:<5} {'ok' if rec.get('ok') else 'FAIL'}  T {rec.get('steps', '-'):>3}  "
              f"{rec.get('time', 0):7.1f} s", flush=True)

    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, single))
    with ThreadPoolExecutor(1) as ex:
        list(ex.map(one, multi))


def report():
    recs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    by = {}
    for r in recs:
        by.setdefault(r["task"], {})[r["solver"]] = r
    sets = {p.stem: name for name, ps in task_sets().items() for p in ps}
    lines = ["# CP-SAT (minimal model) vs Z3 (PDDL) benchmark", "",
             "Objective for all: fewest joint steps T, then lockstep duration D, then energy. Times in s (wall, "
             "including model building). `-` = no plan within the budget. cp1 = rule \"deep bins\" dropped, cp1k = "
             "kept (same rules as PDDL), cp8 = cp1 with 8 workers.", "",
             "| set | task | items | z3 atoms / actions | cp vars / actions | T z3 | T cp1k | T cp1 | D z3 | D cp1k "
             "| t z3 | t cp1k | t cp1 | t cp8 | cp1 PDDL-valid | notes |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda r, k, d=1: ("-" if not r or not r.get("ok") else
                           (f"{r[k]:.{d}f}" if isinstance(r.get(k), float) else str(r.get(k, "-"))))
    summary = {}
    for task in sorted(by, key=lambda t: (list(task_sets()).index(sets.get(t, "env")), t)):
        R = by[task]
        z, c1, k1, c8 = (R.get(s) for s in ("z3", "cp1", "cp1k", "cp8"))
        notes = []
        for s, r in R.items():
            if r.get("ok") and s != "z3" and r.get("sim_errors"):
                notes.append(f"{s} sim error")
            if r.get("ok") and s == "cp1k" and r.get("pddl_errors"):
                notes.append("cp1k not PDDL-valid")
            if r.get("ok") and s.startswith("cp") and r.get("proved") and not all(r["proved"].values()):
                notes.append(f"{s} not all proved")
            if r.get("timeout") or (not r.get("ok")):
                notes.append(f"{s} no plan")
        if z and k1 and z.get("ok") and k1.get("ok") and z["steps"] != k1["steps"]:
            notes.append(f"T differs z3 {z['steps']} vs cp1k {k1['steps']}")
        valid = "-" if not c1 or not c1.get("ok") else ("yes" if not c1.get("pddl_errors") else "no")
        size_z = f"{z.get('atoms', '-')} / {z.get('ground_actions', '-')}" if z else "-"
        size_c = f"{k1.get('state_variables', '-')} / {k1.get('lifted_actions', '-')}" if k1 else "-"
        lines.append(f"| {sets.get(task, '?')} | {task} | {R[next(iter(R))].get('items', '-')} | {size_z} | {size_c} | "
                     f"{f(z, 'steps')} | {f(k1, 'steps')} | {f(c1, 'steps')} | {f(z, 'duration')} | "
                     f"{f(k1, 'duration')} | {f(z, 'time')} | {f(k1, 'time')} | {f(c1, 'time')} | {f(c8, 'time')} | "
                     f"{valid} | {'; '.join(sorted(set(notes)))} |")
        g = summary.setdefault(sets.get(task, "?"), {s: {"n": 0, "ok": 0, "time": []} for s in SOLVERS})
        for s in SOLVERS:
            if s in R:
                g[s]["n"] += 1
                if R[s].get("ok"):
                    g[s]["ok"] += 1
                    g[s]["time"].append(R[s]["time"])
    lines += ["", "## Summary per task set", "", "| set | solver | solved | median t | max t |", "|---|---|---|---|---|"]
    for name, g in summary.items():
        for s in SOLVERS:
            ts = sorted(g[s]["time"])
            med = f"{ts[len(ts) // 2]:.2f}" if ts else "-"
            mx = f"{ts[-1]:.2f}" if ts else "-"
            lines.append(f"| {name} | {s} | {g[s]['ok']}/{g[s]['n']} | {med} | {mx} |")
    (OUT.parent / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("--per-family", type=int, default=5)
    a.add_argument("--seed0", type=int, default=100)
    a.add_argument("--scale-seeds", type=int, default=2)
    a = sub.add_parser("run")
    a.add_argument("--budget", type=float, default=180)
    a.add_argument("-j", "--jobs", type=int, default=4)
    a.add_argument("--solvers", nargs="*", default=list(SOLVERS))
    a.add_argument("--sets", nargs="*", default=["env", "gen", "new", "scale"])
    a = sub.add_parser("job")
    a.add_argument("solver", choices=SOLVERS)
    a.add_argument("task")
    a.add_argument("--budget", type=float, default=180)
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "make":
        make(args.per_family, args.seed0, range(2, 11), args.scale_seeds)
    elif args.cmd == "run":
        run(args.budget, args.jobs, args.solvers, args.sets)
    elif args.cmd == "job":
        print(json.dumps(job(args.solver, Path(args.task), args.budget)))
    else:
        report()


if __name__ == "__main__":
    main()
