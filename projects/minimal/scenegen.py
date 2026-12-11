#!/usr/bin/env python
"""Random MuJoCo scenes with their symbolic tasks (mcts_ei.md, phase 1), 2026-11-20.

A scene is put together from the templates of sim/tools/build_ycb_envs.py (the same geometry, grasps and bind
entries as env1-6) and, from the same sampler, the symbolic task (builder.py, as exec/envs.py writes env1-6 by hand):

    container (at most one)  tray carried by both arms between two spots (env1/2) | tray pushed from one side to the
                             middle (env6) | cupboard with a sliding top board, two compartments (env5) | drawer unit
                             at the back of the table (env1, drawer example)
    push                     sugar box pushed along a path on one side (env1/2)
    assembly                 0-2 socket + peg pairs: one arm holds the socket by its handle, the other inserts (env4)
    items                    1-4 YCB fruits, each from a surface to another surface or into the container
    free surfaces, handover point `mid`
Reach is computed from the layout: an arm reaches a point if it is within REACH_MIN..REACH_MAX (horizontal) of the
arm's base and on its side of the table or in the middle band (|y| < band, band random per scene); handles of
articulated objects get a random reach among the arms that physically reach them (as generator.py randomises roles).

Stages:
    make    sample, write sim/envs/gen/<name>.{xml,yaml,bind.json,task.json}, solve with CP-SAT
            (<name>.json: the plan, as exec/plans/); keep only solvable tasks of MIN_STEPS..MAX_STEPS joint steps.
            Needs OR-Tools + MuJoCo (laptop: the dqn env; server: the venv).
    check   run the CP-SAT plan open loop in MuJoCo (run_sim.run_env --plan): the scene, grasps and executor work;
            optionally m3d4 in real time (--gnn). Needs MuJoCo + armos (+ torch) (laptop: armos venv; server: venv).
    index   sim/envs/gen/index.json: the scenes that passed, split into train / eval (every 5th seed is eval);
            with --test-from N, scenes of seed >= N form a separate test split (final report only, never gated
            or trained on). Stats by category: rearrangement (tray, pushtray, push, handover, plain), articulation
            (drawer, cupboard), assembly; a scene can be in several.

    python scenegen.py make --seeds 0 200 -j 12
    python scenegen.py make --seeds 1500 6000 --balance -j 30      # 2026-12-11: equal categories
    python scenegen.py index --test-from 5400                         # seeds >= 5400: the test split
    MINIMAL_BLOCKED=1 python scenegen.py check --gnn -j 12
    python scenegen.py index
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LHB_ROOT", HERE.parents[1]))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exec"))
sys.path.insert(0, str(ROOT / "sim" / "tools"))
GEN = ROOT / "sim" / "envs" / "gen"

from builder import BOTH, Builder                      # noqa: E402
from task import step_to_json, task_to_json            # noqa: E402

L, R = ("left",), ("right",)
BASE = {"left": np.array([0.0, 0.3]), "right": np.array([0.0, -0.3])}
REACH_MIN, REACH_MAX = 0.28, 0.78                       # [m] horizontal, from the arm's base
X_LO, X_HI, Y_MAX = 0.33, 0.76, 0.58                    # where table surfaces are put
XB_LO, XB_HI = 0.45, 0.65                               # middle band (both arms): nearer the robot, 12 of 26 grasps
#                                                         failed (first 73 scenes; side surfaces: 0 of 128)
FRUITS = ["lemon", "peach", "plum", "apple", "strawberry", "pear", "ball"]
HANDOVER_OK = {"banana"}       # objects the executor hands over reliably (bar grasp); fruits held at the fingertips
#                                slip out after a handover (25 of 35 failures of the first 57 scenes)
MIN_STEPS, MAX_STEPS = 4, 40


# ------------------------------------------------------------------------------------------------ sampling
class Layout:
    def __init__(self, rng, band):
        self.rng, self.band, self.rects = rng, band, []

    def free(self, x0, x1, y0, y1, margin=0.03) -> bool:
        return all(x1 + margin <= a or x0 - margin >= b or y1 + margin <= c or y0 - margin >= d
                   for a, b, c, d in self.rects)

    def take(self, x0, x1, y0, y1):
        self.rects.append((x0, x1, y0, y1))

    def arms(self, x, y) -> tuple:
        out = []
        for a, b in BASE.items():
            d = float(np.hypot(x - b[0], y - b[1]))
            side = y > -self.band if a == "left" else y < self.band
            if side and REACH_MIN <= d <= REACH_MAX:
                out.append(a)
        return tuple(out)

    def spot(self, want: str, half=0.06, tries=200):
        """A free point for a small surface whose reach is `want` (L, R, B or any), or None."""
        b = self.band
        for _ in range(tries):
            k = want if want != "any" else self.rng.choice(["L", "R", "B"])
            y = {"L": lambda: self.rng.uniform(b + 0.03, Y_MAX), "R": lambda: -self.rng.uniform(b + 0.03, Y_MAX),
                 "B": lambda: self.rng.uniform(-b + 0.03, b - 0.03)}[k]()
            x = self.rng.uniform(X_LO, X_HI) if k != "B" else self.rng.uniform(XB_LO, XB_HI)
            arms = self.arms(x, y)
            ok = {"L": arms == L, "R": arms == R, "B": len(arms) == 2}[k]
            if ok and self.free(x - half, x + half, y - half, y + half):
                self.take(x - half, x + half, y - half, y + half)
                return round(float(x), 3), round(float(y), 3), arms
        return None


BALANCE = False   # --balance: the seed picks the scene's main category (seed % 3), see build


def build(seed: int):
    """(scene, builder, info) of one random scene, or raises ValueError if the sampler gets stuck."""
    import build_ycb_envs as B
    rng = np.random.default_rng(seed)
    name = f"g{seed:05d}"
    band = float(rng.uniform(0.10, 0.20))
    lay = Layout(rng, band)
    s = B.Scene(name, f"  <!-- generated by projects/minimal/scenegen.py, seed {seed} -->")
    s.bind["env"] = f"gen/{name}"
    b = Builder(f"gen/{name}")
    info = {"seed": seed, "band": round(band, 3), "modules": []}
    nsurf = [0]

    def surface(x, y, arms, goal=False, **kw):
        nsurf[0] += 1
        r = f"s{nsurf[0]}"
        s.surface(r, x, y, goal=goal, **kw)
        b.region(r, arms)
        return r

    def new_surface(want="any", goal=False, half=0.06, long=False):
        p = lay.spot(want, half=half if not long else 0.13)
        if p is None:
            raise ValueError("no room for a surface")
        return surface(*p, goal=goal, **({"size": (0.03, 0.11)} if long else {}))

    # ---------------------------------------------------------------- container (at most one)
    cat = seed % 3 if BALANCE else None                 # --balance: 0 rearrangement, 1 articulation, 2 assembly
    if cat == 0:
        container = rng.choice(["none", "tray", "pushtray"], p=[0.25, 0.4, 0.35])
    elif cat == 1:
        container = rng.choice(["cupboard", "drawer"], p=[0.45, 0.55])
    elif cat == 2:                                       # the socket needs room in the middle band
        container = rng.choice(["none", "tray", "pushtray"], p=[0.5, 0.25, 0.25])
    else:
        container = rng.choice(["none", "tray", "pushtray", "cupboard", "drawer"], p=[0.2, 0.25, 0.2, 0.15, 0.2])
    info["category"] = ["rearrangement", "articulation", "assembly"][cat] if cat is not None else None
    sinks: dict = {}                                     # interior region -> capacity left
    tray_items: list = []
    pending: list = []                                   # container code to run once its items are known
    if container == "tray":                              # carried by both arms between spot-l and spot-r
        xs = float(rng.uniform(0.34, 0.40))
        yl, yr = float(rng.uniform(0.22, 0.27)), -float(rng.uniform(0.23, 0.28))
        lay.take(xs - 0.09, xs + 0.09, yr - 0.16, yl + 0.16)
        start = str(rng.choice(["spot-l", "spot-r"]))
        goal = "spot-r" if start == "spot-l" else "spot-l"
        s.spot("spot-l", xs, yl, goal=goal == "spot-l")
        s.spot("spot-r", xs, yr, goal=goal == "spot-r")
        s.tray(xs, yl if start == "spot-l" else yr)
        sinks["tray-in"] = 3
        pending.append(lambda items, st=start, gl=goal: E._tray(b, tuple(items), start=st, goal=gl))
        info["modules"].append(f"tray {start}->{goal}")
    elif container == "pushtray":                        # pushed from one side (one arm) to the middle (both)
        side = 1.0                                       # pushed by the left arm (env6); from the right, all 4
        x = float(rng.uniform(0.40, 0.46))               # pushes of the first scenes failed
        lay.take(x - 0.09, x + 0.09, min(0.0, side * 0.46), max(0.0, side * 0.46))
        s.surface("tl", x, side * 0.30, (0.08, 0.15), radius=0.06)
        s.surface("tm", x, 0.0, (0.08, 0.15), radius=0.06)
        s.tray(x, side * 0.30, pushable=True)
        b.obj("tray", "p", at="tl")
        b.region("tl", L if side > 0 else R, accepts=("tray",))
        b.region("tm", BOTH, accepts=("tray",))
        b.path("tl", "tm")
        sinks["tray-in"] = 3

        def _push(items):
            b.region("tray-in", owner="tray", role="interior", cap=len(items), accepts=list(items))
        pending.append(_push)
        info["modules"].append(f"pushtray {'left' if side > 0 else 'right'}")
    elif container == "cupboard":                        # sliding top board (towards +y), two compartments
        x, y = float(rng.uniform(0.60, 0.66)), float(rng.uniform(-0.05, 0.05))
        lay.take(x - 0.15, x + 0.15, y - 0.21, y + 0.66)
        s.cupboard(x, y)
        if "left" not in lay.arms(x, y):                 # the board slides towards the left arm, which alone works
            raise ValueError("cupboard handle out of reach")   # its handle (env5; the right arm failed to let go)
        h_arms = L
        b.obj("shelf")
        b.region("shelf-l", lay.arms(x, y + 0.097), owner="shelf", role="interior", cap=2)
        b.region("shelf-r", lay.arms(x, y - 0.097), owner="shelf", role="interior", cap=2)
        b.grasp("shelf-h", "shelf", "prismatic", arms=h_arms, gates=("shelf-l", "shelf-r"))
        b.goal["shelf-h"] = "shelf-h:closed"
        sinks.update({"shelf-l": 2, "shelf-r": 2})
        info["modules"].append(f"cupboard handle {'+'.join(h_arms)}")
    elif container == "drawer":                          # the drawer unit at the back (fixed place)
        lay.take(0.48, 1.12, -0.23, 0.23)
        dy = float(rng.choice([0.06, -0.06]))
        s.cabinet(0.18, {"drawer-in": [0.58, dy, B.DRAWER_FLOOR]})
        pick = lambda: (BOTH, L, R)[int(rng.integers(3))]
        h_arms, in_arms = pick(), pick()
        sinks["drawer-in"] = 1
        pending.append(lambda items, h=h_arms, i=in_arms: E._drawer(b, h, i, tuple(items)))
        info["modules"].append(f"drawer handle {'+'.join(h_arms)} inside {'+'.join(in_arms)}")

    # ---------------------------------------------------------------- sugar box pushed on one side
    if rng.random() < 0.3:
        side = float(rng.choice([1.0, -1.0]))
        x0, y = float(rng.uniform(0.50, 0.56)), side * float(rng.uniform(0.36, 0.46))
        arms = lay.arms(x0, y)
        if len(arms) == 1 and lay.arms(x0 + 0.18, y) == arms and lay.free(x0 - 0.10, x0 + 0.28, y - 0.07, y + 0.07):
            lay.take(x0 - 0.10, x0 + 0.28, y - 0.07, y + 0.07)
            s.surface("kz0", x0, y, (0.09, 0.05))
            s.surface("kz", x0 + 0.18, y, (0.095, 0.055), goal=True)
            s.ycb("sugar", "sugar", x0, y)
            b.region("kz0", arms, accepts=("sugar",))
            b.region("kz", arms, accepts=("sugar",))
            b.path("kz0", "kz", both=False)
            b.obj("sugar", "p", at="kz0")
            b.goal["sugar"] = "kz"
            info["modules"].append(f"push sugar {arms[0]}")

    # ---------------------------------------------------------------- assembly pairs
    colours = [("0.25 0.45 0.8 1", False), ("0.85 0.55 0.15 1", True)]
    n_asm = ([0, 1], [0.85, 0.15]) if cat == 0 else ([1, 2], [0.7, 0.3]) if cat == 2 else ([0, 1, 2], [0.6, 0.3, 0.1])
    for k in range(int(rng.choice(n_asm[0], p=n_asm[1]))):
        sock, peg = f"sock{k + 1}", f"peg{k + 1}"
        rgba, rnd = colours[k]
        peg_side = str(rng.choice(["L", "R"]))
        p = None
        for _ in range(100):                              # the socket in the middle band (both reach), its handle
            x, y = float(rng.uniform(0.42, 0.62)), float(rng.uniform(-0.05, 0.05))    # towards the holding arm
            if len(lay.arms(x, y)) == 2 and lay.free(x - 0.05, x + 0.05, y - 0.14, y + 0.14):
                p = (x, y)
                break
        if p is None:
            if cat == 2 and k == 0:
                raise ValueError("no room for the socket")
            break
        lay.take(p[0] - 0.05, p[0] + 0.05, p[1] - 0.14, p[1] + 0.14)
        m = surface(p[0], p[1], BOTH)
        s.socket(sock, p[0], p[1], 180.0 if peg_side == "L" else 0.0, rnd, rgba, peg)
        ps = lay.spot(peg_side)
        if ps is None:
            raise ValueError("no room for a peg")
        start = surface(*ps)
        s.peg(peg, ps[0], ps[1], rnd, rgba)
        goal = new_surface("any", goal=True, half=0.13)          # room for the socket and its handle
        b.obj(sock, "1", at=m)
        b.region(f"{sock}-s1", owner=sock, role="slot", accepts=(peg,))
        b.obj(peg, "1", at=start)
        b.goal[peg] = f"{sock}-s1"
        b.goal[sock] = goal
        info["modules"].append(f"assembly {sock} peg {peg_side}")

    # ---------------------------------------------------------------- items
    n_items = int(rng.integers(1, 5))
    fruits = [str(f) for f in rng.permutation(FRUITS)][:n_items]
    banana = rng.random() < 0.35                         # the banana, handed over at `mid` (env1 / env2)
    into: dict = {r: [] for r in sinks}
    crossing = False
    for f in fruits + (["banana"] if banana else []):
        p = lay.spot("any" if f != "banana" else str(rng.choice(["L", "R"])), half=0.06 if f != "banana" else 0.13)
        if p is None:
            raise ValueError("no room for an item")
        start = surface(*p, **({"size": (0.03, 0.11)} if f == "banana" else {}))
        s.ycb(f, f, p[0], p[1])
        b.obj(f, "1", at=start)
        open_sinks = [r for r, c in sinks.items() if len(into[r]) < c]
        if f != "banana" and open_sinks and (rng.random() < 0.6 or (not any(into.values()) and f == fruits[-1])):
            r = str(rng.choice(open_sinks))
            into[r].append(f)
            b.goal[f] = r
        elif f == "banana":                              # to the other side: a handover (or a relay surface)
            b.goal[f] = new_surface("R" if p[2] == L else "L", goal=True, long=True)
        else:
            b.goal[f] = new_surface("any", goal=True)
    arms_of = lambda r: {a for a in ("left", "right") if r in b.reach[a]}
    for f in fruits + (["banana"] if banana else []):
        g = b.goal[f]
        if g in b.regions and b.regions[g].owner is None and not (arms_of(b.loc[f]) & arms_of(g)):
            crossing = True
    for r in list(sinks):
        if r in ("tray-in", "drawer-in") and not into[r]:
            raise ValueError(f"nothing for {r}")
    for fn in pending:
        fn(into.get("tray-in") or into.get("drawer-in") or [])
    if crossing or sinks or rng.random() < 0.7:          # a relay surface both arms reach (env4 / env5: m1, m2)
        p = lay.spot("B")
        if p is not None:
            surface(*p)
    for _ in range(int(rng.integers(0, 3))):              # free surfaces (room to put things down)
        p = lay.spot("any")
        if p is not None:
            surface(*p)
    if banana:
        s.air("mid", 0.36, 0.0, 1.25)
        b.region("mid", BOTH, role="air", cap=None)
        info["modules"].append("handover mid")
        fruits.append("banana")
    info["items"] = {f: b.goal[f] for f in fruits}
    return s, b, info


import envs as E                                       # noqa: E402  (after sys.path; its _tray / _drawer helpers)


# ------------------------------------------------------------------------------------------------ make
def _handed_over(T, plan) -> set:
    """Objects the plan hands over."""
    import rules as Rl
    s, out = T.init, set()
    for y in plan:
        for x in y:
            if x.kind == "handover" and s.hold[x.arms[0]] is not None:
                out.add(s.hold[x.arms[0]])
        s = Rl.apply_step(T, s, y)
    return out


def make_one(spec):
    seed, budget = spec
    import build_ycb_envs as B
    import cpsat as C
    name = f"g{seed:05d}"
    t0 = time.time()
    try:
        s, b, info = build(seed)
    except ValueError as e:
        return {"name": name, "ok": False, "stage": "sample", "why": str(e)}
    T = b.task()
    r = C.plan(T, budget=budget, workers=1)
    if not r.plan:
        return {"name": name, "ok": False, "stage": "cpsat", "why": r.stats.get("reason"), **info}
    n = len(r.plan)
    held = _handed_over(T, r.plan)
    if held - HANDOVER_OK:
        return {"name": name, "ok": False, "stage": "cpsat", "why": f"handover of {sorted(held - HANDOVER_OK)}", **info}
    if not MIN_STEPS <= n <= MAX_STEPS:
        return {"name": name, "ok": False, "stage": "cpsat", "why": f"{n} steps", **info}
    B.SUITE = GEN
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        s.write()
    (GEN / f"{name}.task.json").write_text(json.dumps(task_to_json(T), indent=1))
    (GEN / f"{name}.json").write_text(json.dumps({"task": T.name, "T_star": r.stats["T_star"],
                                                  "proved": r.stats["proved"],
                                                  "plan": [step_to_json(y) for y in r.plan]}, indent=1))
    rec = {"name": name, "ok": True, "stage": "made", "steps": n, "proved": r.stats["proved"],
           "objects": len(T.objects), "regions": len(T.regions), "s": round(time.time() - t0, 1), **info}
    (GEN / f"{name}.meta.json").write_text(json.dumps(rec, indent=1))
    return rec


# ------------------------------------------------------------------------------------------------ check
def check_one(spec):
    name, gnn, run = spec
    import run_sim as RS
    import sim_exec as X
    box = {}
    _init = X.Scene.__init__

    def init(self, robot, bind, T):
        _init(self, robot, bind, T)
        box["robot"] = robot
    X.Scene.__init__ = init
    RS.PLANS = GEN.parent                                # run_env reads PLANS / "gen/<name>.json"
    logs = GEN / "logs"
    logs.mkdir(exist_ok=True)
    env = f"gen/{name}"
    meta_f = GEN / f"{name}.meta.json"
    rec = json.loads(meta_f.read_text())
    a = argparse.Namespace(plan=True, viewer=False, max_steps=200, linger=0.0, run=run, lockstep=True,
                           decide="greedy", perturb=None, time_budget=400.0, no_preempt=False, debug=False,
                           early=False, conflict="moves")
    fd = os.open(logs / f"{name}.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    t0 = time.time()
    try:
        ok = RS.run_env(env, a)
        rec.update(plan_ok=bool(ok), plan_sim_s=round(box["robot"].t, 1))
    except Exception:                                    # noqa: BLE001
        print(traceback.format_exc(), flush=True)
        rec.update(plan_ok=False, plan_sim_s=None)
    if gnn and rec["plan_ok"]:
        a.plan, a.lockstep = False, False
        try:
            ok = RS.run_realtime(env, a, RS.load_net(run))
            rec.update(gnn_ok=bool(ok), gnn_sim_s=round(box["robot"].t, 1))
        except Exception:                                # noqa: BLE001
            print(traceback.format_exc(), flush=True)
            rec.update(gnn_ok=False, gnn_sim_s=None)
    rec.update(stage="checked", check_s=round(time.time() - t0, 1))
    meta_f.write_text(json.dumps(rec, indent=1))
    return {k: rec.get(k) for k in ("name", "steps", "plan_ok", "plan_sim_s", "gnn_ok", "gnn_sim_s", "modules")}


CATEGORY = {"tray": "rearrangement", "pushtray": "rearrangement", "push": "rearrangement", "handover": "rearrangement",
            "drawer": "articulation", "cupboard": "articulation", "assembly": "assembly"}


def categories(modules) -> set:
    c = {CATEGORY.get(m.split()[0], "rearrangement") for m in modules}
    return c or {"rearrangement"}                       # no module: plain pick-place


def index(test_from=None):
    recs = [json.loads(f.read_text()) for f in sorted(GEN.glob("g*.meta.json"))]
    good = [r for r in recs if r.get("plan_ok")]
    is_test = (lambda r: test_from is not None and r["seed"] >= test_from)
    te = [r["name"] for r in good if is_test(r)]
    ev = [r["name"] for r in good if not is_test(r) and r["seed"] % 5 == 4]
    tr = [r["name"] for r in good if not is_test(r) and r["seed"] % 5 != 4]
    stats = {"made": len(recs), "checked": sum(r.get("stage") == "checked" for r in recs), "plan_ok": len(good),
             "gnn_ok": sum(bool(r.get("gnn_ok")) for r in good),
             "steps_mean": round(float(np.mean([r["steps"] for r in good])), 1) if good else None}
    mods: dict = {}
    for r in good:
        for m in r["modules"]:
            k = m.split()[0]
            mods[k] = mods.get(k, 0) + 1
    stats["modules"] = mods
    cats: dict = {}
    for r in good:
        split = "test" if is_test(r) else ("eval" if r["seed"] % 5 == 4 else "train")
        for c in categories(r["modules"]):
            cats.setdefault(c, {"train": 0, "eval": 0, "test": 0})[split] += 1
    stats["categories"] = cats
    out = {"train": tr, "eval": ev, "stats": stats}
    if test_from is not None:
        out["test"] = te
        stats["test_from_seed"] = test_from
    (GEN / "index.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(stats, indent=1))
    print(f"train {len(tr)}, eval {len(ev)}, test {len(te)} -> {GEN / 'index.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("make", "check", "index"))
    ap.add_argument("--seeds", nargs=2, type=int, default=[0, 100], help="make: seeds lo hi (hi excluded)")
    ap.add_argument("--budget", type=float, default=60.0, help="make: CP-SAT seconds per task")
    ap.add_argument("--gnn", action="store_true", help="check: also run the GNN (--run) in real time")
    ap.add_argument("--run", default="m3d4")
    ap.add_argument("--redo", action="store_true", help="check: also scenes checked already")
    ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--test-from", type=int, default=None, help="index: seeds >= this form the test split")
    ap.add_argument("--balance", action="store_true",
                    help="make: seed %% 3 sets the main category (rearrangement / articulation / assembly) so the "
                         "three are equally common (default: the original mix, about 80 / 20 / 17%%)")
    a = ap.parse_args()
    global BALANCE
    BALANCE = a.balance
    GEN.mkdir(parents=True, exist_ok=True)
    ctx = get_context("fork")
    if a.stage == "make":
        specs = [(s, a.budget) for s in range(*a.seeds)]
        why: dict = {}
        n_ok = 0
        with ctx.Pool(a.j, maxtasksperchild=20) as pool:
            for r in pool.imap_unordered(make_one, specs):
                if r["ok"]:
                    n_ok += 1
                    print(f"{r['name']}  {r['steps']:>2} steps  {', '.join(r['modules'])}  items {r['items']}", flush=True)
                else:
                    k = f"{r['stage']}: {str(r['why']).split(':')[0][:40]}"
                    why[k] = why.get(k, 0) + 1
        print(f"== made {n_ok} of {len(specs)}; rejected: {json.dumps(why)}")
    elif a.stage == "check":
        names = [f.name[:-10] for f in sorted(GEN.glob("g*.meta.json"))
                 if a.redo or json.loads(f.read_text()).get("stage") != "checked"]
        print(f"== check {len(names)} scenes{' + ' + a.run if a.gnn else ''}", flush=True)
        n = [0, 0, 0]
        with ctx.Pool(a.j, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(check_one, [(nm, a.gnn, a.run) for nm in names]):
                n[0] += 1
                n[1] += bool(r["plan_ok"])
                n[2] += bool(r.get("gnn_ok"))
                print(json.dumps(r), flush=True)
        print(f"== plan ok {n[1]} of {n[0]}" + (f"; {a.run} ok {n[2]}" if a.gnn else ""))
        index(a.test_from)
    else:
        index(a.test_from)


if __name__ == "__main__":
    main()
