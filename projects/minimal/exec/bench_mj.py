#!/usr/bin/env python
"""Baselines in MuJoCo: m3d4 vs CP-SAT controllers, async vs strict lockstep, on the same scenes (docs/ral_plan.md
§2.1, E4/E5), 2026-11-25.

Controllers (name:exec, exec = async | lockstep; see exec/baselines.py):
    gnn              m3d4, greedy (async: run_sim.run_realtime; lockstep: run_sim.run_env)
    gnn-mask         m3d4, masked: the best-scored step whose successor was not visited in the episode
    gnn-search       m3d4, prior search (tests/prior_search.py: depth 3, top 3, leaf prior) for joint steps; a lone
                     free arm decides masked
    cpsat-open       the step-optimal CP-SAT plan, no recovery (offline plan, as TOM / SDAR / MODAP)
    cpsat-scratch    step-optimal plan, a new plan from scratch whenever the rest is invalid
    cpsat-repair     step-optimal plan, reuse / patch / hinted replan (tests/bench_reactive.py's repair)
    cpsat-makespan   plan for the estimated lockstep makespan (durations fitted to MuJoCo runs), repair on failure
Sync vs async: each controller under both executions (cpsat-open:async is MODAP's synchronous plan executed
asynchronously; cpsat-open:lockstep is the strict lockstep plan).

Per episode (out/bench_mj/<run>/episodes.jsonl): success and the executor's final status, makespan (sim s), interaction
cost (as exec/mcts_rt.py: hands closer than 0.18 m, + 1 s per executor back-out), decisions, events, CP-SAT time
(initial plan, recoveries; the sim waits meanwhile), recoveries by kind. Logs per episode in <run>/logs/.

    python exec/bench_mj.py durations collect --scenes @train20.txt -j 8      # m3d4 async runs, measured action times
    python exec/bench_mj.py durations fit                                    # -> out/bench_mj/durations.json
    python exec/bench_mj.py run --scenes @eval.txt --ctl gnn:async gnn:lockstep cpsat-repair:async ... -j 8 --workers 4
    python exec/bench_mj.py report --run main
Default scenes: the eval split of sim/envs/gen/index.json. Runs resume (episodes already in episodes.jsonl are skipped).

Unbiased set (2026-11-25): --split eval-all takes every checked generated scene with seed % 5 == 4, whether or not
its CP-SAT plan passed in MuJoCo (index.json keeps only those that passed, which favours the plan). The report splits
the scenes by plan_ok. The sim is deterministic, so --seeds K repeats each episode with the movable objects' start
poses jittered (seed 0: no jitter; seed s > 0: +-JITTER_XY in x, y and +-JITTER_YAW about z, per object, for objects
resting on a surface with nothing in or on them).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "tests")]

OUT = HERE.parent / "out" / "bench_mj"
CTLS = ("gnn", "gnn-mask", "gnn-search", "cpsat-open", "cpsat-scratch", "cpsat-repair", "cpsat-makespan")
DECIDE = {"gnn": "greedy", "gnn-mask": "mask", "gnn-search": "search"}
CP = {"cpsat-open": ("steps", "none"), "cpsat-scratch": ("steps", "scratch"), "cpsat-repair": ("steps", "repair"),
      "cpsat-makespan": ("makespan", "repair")}
DEFAULT = [f"{c}:{e}" for c in ("gnn", *CP) for e in ("async", "lockstep")]          # the 10 of run main


def root() -> Path:
    return Path(os.environ.get("LHB_ROOT", HERE.parents[2]))


def scene_meta() -> dict:
    """gen/<name> -> its .meta.json (plan_ok, seed, modules, ...)."""
    out = {}
    for f in sorted((root() / "sim" / "envs" / "gen").glob("*.meta.json")):
        m = json.loads(f.read_text())
        out[f"gen/{m['name']}"] = m
    return out


def scene_list(spec: list[str] | None, split: str = "eval") -> list[str]:
    if spec and len(spec) == 1 and spec[0].startswith("@"):
        return [ln.strip() for ln in Path(spec[0][1:]).read_text().splitlines() if ln.strip()]
    if spec:
        return spec
    if split == "eval-all":                       # every checked scene of the eval seeds, plan_ok or not
        return [e for e, m in scene_meta().items() if m.get("stage") == "checked" and m["seed"] % 5 == 4]
    idx = json.loads((root() / "sim" / "envs" / "gen" / "index.json").read_text())
    return [f"gen/{n}" for n in idx[split]]


def stored_plan(env: str):
    """The scene's stored step-optimal CP-SAT plan (joint steps), or None."""
    from task import step_from_json
    f = (root() / "sim" / "envs" / f"{env}.json") if env.startswith("gen/") else HERE / "plans" / f"{env}.json"
    if not f.exists():
        return None
    return [step_from_json(v) for v in json.loads(f.read_text())["plan"]]


JITTER_XY, JITTER_YAW = 0.01, np.radians(5.0)       # [m], [rad]: start-pose jitter for seeds > 0


def jitter_scene(robot, env: str, seed: int, xy: float, yaw: float) -> list[str]:
    """Shift and turn the movable objects that rest on a surface with nothing in or on them (free joints only)."""
    import mujoco
    import run_sim as RS
    T = RS.E.ENVS[env]()
    bind = json.loads((root() / "sim" / "envs" / f"{env}.bind.json").read_text())
    kinds = {r: v.get("kind") for r, v in bind["regions"].items()}
    owner = {r: T.regions[r].owner for r in T.regions}
    loaded = {owner[r] for o, r in T.init.loc.items() if r in owner and owner[r] is not None}
    rng = np.random.default_rng(seed * 1_000_003 + sum(map(ord, env)))
    moved = []
    m, d = robot.m, robot.d
    for o in sorted(T.movable):
        r = T.init.loc.get(o)
        if o not in bind["objects"] or kinds.get(r) != "surface" or o in loaded:
            continue
        body = m.body(bind["objects"][o]["body"])
        j = body.jntadr[0] if body.jntnum[0] > 0 else -1
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        a = m.jnt_qposadr[j]
        d.qpos[a:a + 2] += rng.uniform(-xy, xy, 2)
        th = rng.uniform(-yaw, yaw)
        q = np.empty(4)
        mujoco.mju_mulQuat(q, np.array([np.cos(th / 2), 0.0, 0.0, np.sin(th / 2)]), d.qpos[a + 3:a + 7].copy())
        d.qpos[a + 3:a + 7] = q
        moved.append(o)
    mujoco.mj_forward(m, d)
    return moved


# ------------------------------------------------------------------------------------------------ one episode
def episode(job: dict) -> dict:
    """Runs in its own process (the pool's maxtasksperchild=1): patches run_sim / sim_exec freely."""
    env, ctl, exe, a = job["env"], job["ctl"], job["exec"], job["opts"]
    logd = Path(a["out"]) / "logs"
    logd.mkdir(parents=True, exist_ok=True)
    seed = job.get("seed", 0)
    tag = f"{env.replace('/', '_')}__{ctl}__{exe}" + (f"__s{seed}" if seed else "")
    fd = os.open(str(logd / f"{tag}.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    t_wall = time.time()
    rec = {"env": env, "ctl": ctl, "exec": exe, "seed": seed}
    try:
        rec.update(_episode(env, ctl, exe, a, logd / f"{tag}.log", seed))
    except Exception:                                                # noqa: BLE001
        rec.update(ok=False, status="ERROR", error=traceback.format_exc()[-2000:])
    rec["wall"] = round(time.time() - t_wall, 1)
    sys.stdout.flush()
    return rec


def _episode(env, ctl, exe, a, logf, seed: int = 0) -> dict:
    import logging
    import run_sim as RS
    import sim_exec as X
    import mcts_rt as MR
    import baselines as B
    import graph as GR
    import train as TR
    from sim import skills as SK
    from task import ARMS
    logging.getLogger().setLevel(logging.WARNING)

    W = types.SimpleNamespace(sc=None, robot=None, t_end=None, step=None, acts={}, durs=[], running=None)
    MR.G.inter, MR.G.seed, MR.G.k = 0.0, 0, 0
    X.Executor.backout = MR.backout                                  # + BACKOUT interaction per back-out
    _init = X.Scene.__init__

    def scene_init(self, robot, bind, T):
        _init(self, robot, bind, T)
        W.sc, W.robot = self, robot
        MR.G.robot, MR.G.sc = robot, self
    X.Scene.__init__ = scene_init
    _close = SK.BimanualRobot.close

    def close(self):
        W.t_end = self.t
        return _close(self)
    SK.BimanualRobot.close = close

    jittered = []
    if seed:
        _reset = SK.BimanualRobot.reset

        def reset(self, init_state=None):
            _reset(self, init_state)
            jittered[:] = jitter_scene(self, env, seed, a["jitter_xy"], np.radians(a["jitter_yaw"]))
        SK.BimanualRobot.reset = reset

    ctrl = None
    if ctl.startswith("gnn"):
        net = RS.load_net(a["net"])
        if DECIDE[ctl] == "search":
            import prior_search as PS
            PS.NET = net[0]
            PS.CFG.update(k=3, depth=3, leaf="prior")                # as run_sim.main and tests/eval_large.py
    else:
        src, rec_mode = CP[ctl]
        dur = B.DurationModel.load(a["durations"]) if src == "makespan" else None
        T0 = RS.E.ENVS[env]()
        ctrl = B.PlanCtl(T0, stored_plan(env), source=src, recovery=rec_mode, lockstep=exe == "lockstep", dur=dur,
                         budget=a["budget"], workers=a["workers"], polish=a["polish"], ms_budget=a["ms_budget"])
        net = (None, GR, TR)
        RS.choose = ctrl.choose
    _choose = RS.choose

    def choose(*args, **kw):                                         # remember the step (lockstep interaction)
        if ctrl is not None and ctrl.sc is None and W.sc is not None:
            ctrl.attach(W.sc, W.robot, W.running)
        y = _choose(*args, **kw)
        W.step = y
        return y
    RS.choose = choose

    home = {}

    def log_durations(robot, sc, running):
        """Measured action times: start when run_sim starts the action, end when it leaves `running`."""
        if not home:
            home.update({x: np.asarray(robot.tcp(x)[0], float) for x in ARMS})
        live = {id(v): v for v in running.values()}
        for k, r in live.items():
            if k not in W.acts:
                x = r["x"]
                W.acts[k] = (x, robot.t, B.act_dist(sc, home, x, dict(r["before"].at)))
        for k in [k for k in W.acts if k not in live]:
            x, t0, dist = W.acts.pop(k)
            W.durs.append({"kind": x.kind, "arms": list(x.arms), "act": str(x), "dist": round(dist, 4),
                           "dur": round(robot.t - t0, 3)})

    def tick(robot, sc, running):
        W.running = running
        if ctrl is not None:
            if ctrl.running is None:
                ctrl.attach(sc, robot, running)
            if getattr(ctrl, "T_cur", None) is not None:
                ctrl._sync()                                         # every start, even of actions that end before
                #                                                      the next decision
        MR.tick(robot, sc, running)
        log_durations(robot, sc, running)
    RS.TICK = tick
    if exe == "lockstep":                                            # run_env has no tick hook: wrap the robot step
        _step = SK.BimanualRobot.step

        def step(self):
            _step(self)
            if W.sc is None or W.step is None:
                return
            fake = {}
            for x in W.step:
                if x.kind != "hold":
                    for b in x.arms:
                        fake[b] = {"x": x}
            MR.tick(self, W.sc, fake)
        SK.BimanualRobot.step = step

    steps_plan = MR.plan_steps(env)
    max_dec = 120 if steps_plan is None else int(min(120, max(30, round(a["max_steps_factor"] * steps_plan))))
    if exe == "lockstep":
        max_dec = int(min(120, max(20, round(a["max_steps_factor"] / 2 * (steps_plan or 30)))))
    args = argparse.Namespace(viewer=False, perturb=None, decide=DECIDE.get(ctl, "greedy"), max_steps=max_dec,
                              time_budget=a["time_budget"], no_preempt=False, debug=False, early=False,
                              conflict="moves", run=a["net"], linger=0.0, lockstep=exe == "lockstep", plan=False)
    status = None
    try:
        ok = RS.run_realtime(env, args, net) if exe == "async" else RS.run_env(env, args, net)
    except B.PlanBroken as e:
        ok, status = False, f"FAIL (plan broken: {e})"
    sys.stdout.flush()
    if status is None:
        lines = [ln for ln in Path(logf).read_text().splitlines() if ln.startswith(("SUCCESS", "FAIL"))]
        status = lines[-1].split(" | ")[0] if lines else ("SUCCESS" if ok else "FAIL")
    out = {"ok": bool(ok), "status": status, "makespan": round(W.t_end or 0.0, 2),
           "interaction": round(MR.G.inter, 3), "max_decisions": max_dec, "durations": W.durs,
           "jittered": jittered}
    if ctrl is not None:
        out.update(plan_s=round(ctrl.stats["plan_s"], 3), init_s=round(ctrl.stats["init_s"], 3),
                   init_steps=ctrl.stats.get("init_steps"), recoveries=ctrl.stats["replans"],
                   broken=ctrl.stats["broken"], ms_status=ctrl.stats["ms_status"],
                   recover_s=ctrl.stats.get("recover_s", []))
    return out


# ------------------------------------------------------------------------------------------------ commands
def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def run_jobs(jobs: list[dict], out: Path, j: int, keep_durations: bool):
    f = out / "episodes.jsonl"
    key = lambda r: (r["env"], r["ctl"], r["exec"], r.get("seed", 0))
    done = {key(r) for r in jsonl(f)}
    todo = [jb for jb in jobs if key(jb) not in done]
    print(f"== {len(todo)} episodes to run ({len(jobs) - len(todo)} done) -> {f}", flush=True)
    todo.sort(key=lambda jb: (jb["ctl"].startswith("gnn"), jb["ctl"] != "cpsat-makespan"))   # slow ones first
    with mp.get_context("fork").Pool(j, maxtasksperchild=1) as pool, open(f, "a") as fh:
        for r in pool.imap_unordered(episode, todo):
            durs = r.pop("durations", [])
            if keep_durations:
                with open(out / "durations.jsonl", "a") as fd:
                    for d in durs:
                        fd.write(json.dumps({"env": r["env"], **d}) + "\n")
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"   {r['env']:<12} s{r.get('seed', 0)} {r['ctl']}:{r['exec']:<9} {'ok  ' if r.get('ok') else 'FAIL'} "
                  f"{r.get('makespan', 0):6.1f} s  inter {r.get('interaction', 0):5.2f}  "
                  f"cp {r.get('plan_s', 0):5.1f} s  {r.get('status', '')[:60]}", flush=True)


def opts_of(a) -> dict:
    return {"out": str(OUT / a.run), "net": a.net, "budget": a.budget, "workers": a.workers, "polish": a.polish,
            "ms_budget": a.ms_budget, "max_steps_factor": a.max_steps_factor, "time_budget": a.time_budget,
            "durations": str(OUT / "durations.json"), "jitter_xy": getattr(a, "jitter_xy", JITTER_XY),
            "jitter_yaw": getattr(a, "jitter_yaw", 5.0)}


def cmd_run(a):
    out = OUT / a.run
    out.mkdir(parents=True, exist_ok=True)
    ctls = a.ctl or DEFAULT
    for c in ctls:
        name, _, exe = c.partition(":")
        if name not in CTLS or exe not in ("async", "lockstep"):
            raise SystemExit(f"bad controller {c} (names {', '.join(CTLS)}; exec async | lockstep)")
    if any(c.startswith("cpsat-makespan") for c in ctls) and not (OUT / "durations.json").exists():
        raise SystemExit("cpsat-makespan needs out/bench_mj/durations.json: run `durations collect` and `durations fit`")
    envs = scene_list(a.scenes, a.split)
    jobs = [{"env": e, "ctl": c.split(":")[0], "exec": c.split(":")[1], "seed": k, "opts": opts_of(a)}
            for k in range(a.seeds) for e in envs for c in ctls]
    run_jobs(jobs, out, a.j, keep_durations=False)


def cmd_durations(a):
    out = OUT / "durations"
    out.mkdir(parents=True, exist_ok=True)
    if a.what == "collect":
        envs = scene_list(a.scenes, "train")[:a.n]
        jobs = [{"env": e, "ctl": "gnn", "exec": "async", "opts": {**opts_of(a), "out": str(out)}} for e in envs]
        run_jobs(jobs, out, a.j, keep_durations=True)
        return
    import baselines as B
    eps = {(r["env"]): r["ok"] for r in jsonl(out / "episodes.jsonl")}
    rows = [r for r in jsonl(out / "durations.jsonl") if eps.get(r["env"])]          # successful episodes only
    if not rows:
        raise SystemExit("no measured actions: run `durations collect` first")
    m = B.DurationModel.fit(rows)
    m["source"] = {"episodes": sum(eps.values()), "actions": len(rows)}
    (OUT / "durations.json").write_text(json.dumps(m, indent=1))
    print(f"== {len(rows)} actions from {sum(eps.values())} successful episodes -> {OUT / 'durations.json'}")
    for k, v in m["fit"].items():
        c = m["coef"][k]
        print(f"   {k:<9} n {v['n']:4d}  a {c['a']:5.2f} s  b {c['b']:5.2f} s/m  MAE {v['mae_s']:.2f} s  "
              f"R2 {v['r2']}  median {v['median_s']:.2f} s")


def cmd_report(a):
    """Per controller over the (scene, seed) episodes every controller ran: all scenes, then by plan_ok group."""
    allr = jsonl(OUT / a.run / "episodes.jsonl")
    rs = [r for r in allr if r.get("status") != "ERROR"]
    errs = len(allr) - len(rs)
    by = defaultdict(dict)
    for r in rs:
        by[f"{r['ctl']}:{r['exec']}"][(r["env"], r.get("seed", 0))] = r
    names = sorted(by, key=lambda k: (not k.startswith("gnn"), k))
    keys = sorted(set.intersection(*(set(v) for v in by.values()))) if by else []
    meta = scene_meta()
    seeds = sorted({k[1] for k in keys})
    groups = [("all scenes", keys)]
    if any(not meta.get(e, {}).get("plan_ok", True) for e, _ in keys):
        groups += [("plan_ok (CP-SAT plan passed the MuJoCo check)", [k for k in keys if meta.get(k[0], {}).get("plan_ok")]),
                   ("plan failed the MuJoCo check", [k for k in keys if not meta.get(k[0], {}).get("plan_ok")])]
    base = by.get("gnn:async")
    lines = [f"== {a.run}: {len({e for e, _ in keys})} scenes x seeds {seeds} = {len(keys)} episodes per controller"
             + (f"; {errs} episode errors (left out)" if errs else "")]
    for title, ks in groups:
        if not ks:
            continue
        ok_all = [k for k in ks if all(by[n][k]["ok"] for n in names)]
        envs = sorted({e for e, _ in ks})
        lines += ["", f"-- {title}: {len(envs)} scenes, {len(ks)} episodes, {len(ok_all)} solved by every controller", "",
                  f"{'controller':<24} {'success':>14} {'all seeds':>10} {'makespan*':>10} {'vs gnn:async':>16} "
                  f"{'interaction*':>13} {'CP-SAT s/ep':>12}"]
        for n in names:
            v = by[n]
            sol = sum(v[k]["ok"] for k in ks)
            every = sum(all(v[(e, s)]["ok"] for s in seeds if (e, s) in v) for e in envs)
            ms = np.mean([v[k]["makespan"] for k in ok_all]) if ok_all else float("nan")
            it = np.mean([v[k]["interaction"] for k in ok_all]) if ok_all else float("nan")
            rel = ""
            if base is not None:
                both = [k for k in ks if v[k]["ok"] and base[k]["ok"]]
                if both:
                    rel = f"{100 * (np.median([v[k]['makespan'] / base[k]['makespan'] for k in both]) - 1):+.1f}% ({len(both)})"
            cp = np.mean([v[k].get("plan_s", 0.0) for k in ks])
            mss = f"{ms:.1f}s" if ok_all else "-"
            its = f"{it:.2f}" if ok_all else "-"
            lines.append(f"{n:<24} {sol:>5}/{len(ks):<4} {100 * sol / len(ks):3.0f}% {every:>5}/{len(envs):<4} "
                         f"{mss:>10} {rel:>16} {its:>13} {cp:>12.2f}")
        if base is not None:
            lines += ["", "head to head vs gnn:async (episodes only gnn:async solves / only the other solves):"]
            lines += ["  " + "  ".join(f"{n} {sum(base[k]['ok'] and not by[n][k]['ok'] for k in ks)}/"
                                         f"{sum(by[n][k]['ok'] and not base[k]['ok'] for k in ks)}"
                                         for n in names if n != "gnn:async")]
    lines += ["", "success: episodes solved / run; all seeds: scenes solved in every seed. * mean over the episodes every "
              "controller solves; 'vs gnn:async': median makespan ratio on the episodes both solve. The sim waits while "
              "CP-SAT plans: add 'CP-SAT s/ep' for a world that does not wait."]
    fails = defaultdict(lambda: defaultdict(int))
    for n in names:
        for k in keys:
            r = by[n][k]
            if not r["ok"]:
                st = r["status"]
                kind = ("act failed 3x" if "failed 3 times" in st else "object at no place" if "no place" in st
                        else "decision / step budget" if "budget" in st else "plan broken" if "plan broken" in st
                        else st.split(":")[0][:40])
                fails[n][kind] += 1
    if fails:
        lines += ["", "failures by kind:"]
        for n in names:
            if fails[n]:
                lines.append(f"  {n:<24} " + "; ".join(f"{k} {c}" for k, c in sorted(fails[n].items(), key=lambda t: -t[1])))
    txt = "\n".join(lines)
    print(txt)
    (OUT / a.run / "report.txt").write_text(txt + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--scenes", nargs="*", help="gen/<name> ..., or @file (default: the index split)")
        p.add_argument("--split", default="eval", choices=("train", "eval", "eval-all"))
        p.add_argument("--run", default="main", help="output under out/bench_mj/<run>")
        p.add_argument("--net", default="m3d4")
        p.add_argument("--budget", type=float, default=30.0, help="CP-SAT replan budget [s wall]")
        p.add_argument("--polish", type=float, default=2.0, help="CP-SAT: shorten a satisficing replan for this long")
        p.add_argument("--ms-budget", type=float, default=30.0, help="CP-SAT makespan plan budget [s wall]")
        p.add_argument("--workers", type=int, default=4, help="CP-SAT threads per episode")
        p.add_argument("--max-steps-factor", type=float, default=4.0, help="decision budget = this x plan steps")
        p.add_argument("--time-budget", type=float, default=300.0, help="[s sim]")
        p.add_argument("-j", type=int, default=4, help="episodes in parallel")

    p = sub.add_parser("run")
    common(p)
    p.add_argument("--ctl", nargs="+", help=f"name:exec (default: {' '.join(DEFAULT)})")
    p.add_argument("--seeds", type=int, default=1, help="repeats per episode; seed s > 0 jitters the start poses")
    p.add_argument("--jitter-xy", type=float, default=JITTER_XY, help="[m]")
    p.add_argument("--jitter-yaw", type=float, default=5.0, help="[deg]")
    p = sub.add_parser("durations")
    common(p)
    p.add_argument("what", choices=("collect", "fit"))
    p.add_argument("-n", type=int, default=40, help="collect: number of train scenes")
    p = sub.add_parser("report")
    p.add_argument("--run", default="main")
    a = ap.parse_args()
    os.environ.setdefault("MINIMAL_BLOCKED", "1")
    os.environ.setdefault("MINIMAL_RELAX", "0")
    {"run": cmd_run, "durations": cmd_durations, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
