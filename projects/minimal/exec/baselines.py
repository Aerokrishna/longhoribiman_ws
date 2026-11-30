#!/usr/bin/env python
"""CP-SAT baselines inside the MuJoCo executor (docs/ral_plan.md §2.1), 2026-11-25.

Every baseline runs in the same executor, on the same scenes, as m3d4: it replaces run_sim.choose (the decision the
policy makes whenever an arm is free) with a controller that follows a CP-SAT plan. The world waits while CP-SAT
plans (the sim does not advance); the planning time is recorded and reported next to the makespan.

Plan source
    steps       the step-optimal plan (fewest joint steps, then fewest arm actions; the teacher's objective), as stored
                with the scene (sim/envs/gen/<name>.json) or from cpsat.plan
    makespan    Behrens-style allocation + ordering for time: CP-SAT over the same rules, horizon T* + MS_SLACK,
                minimising the sum over joint steps of the longest estimated action in the step (the lockstep
                makespan), hinted with the step-optimal plan. Durations come from a model fitted to measured MuJoCo
                action times (DurationModel, bench_mj.py durations); there is no hand-set duration table.
Recovery (when the rest of the plan is no longer valid from the observed state: a failed or preempted action, a drop)
    none        the episode fails (an offline plan, as TOM / SDAR / MODAP execute)
    scratch     a new plan from the observed state (the plan source's objective)
    repair      tests/bench_reactive.py's order: reuse a still-valid suffix, else patch (a CP-SAT bridge of at most
                PATCH_H steps to a later state of the old plan), else a full replan hinted with the old plan
Execution (run_sim)
    async       run_sim.run_realtime: the plan's partial order is dispatched per arm (MODAP-style "synchronous plan,
                asynchronous execution"): a free arm starts the next action of its own queue as soon as it is legal and
                commutes with every action of the other arm that comes before it in the plan and has not started
    lockstep    run_sim.run_env: both arms start and end every joint step together, the plan's steps as they are

Controllers in bench_mj.py: cpsat-open (steps, none), cpsat-scratch (steps, scratch), cpsat-repair (steps, repair),
cpsat-makespan (makespan, repair); each with async or lockstep execution.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys                                                           # noqa: E402
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "tests")]

import rules as R                                                    # noqa: E402
from task import ARMS                                                # noqa: E402

PATCH_H = 8              # repair: longest bridge back to the old plan [joint steps]
MS_SLACK = 4             # makespan plan: extra joint steps allowed over the step-optimal plan
DS = 10                  # durations in CP-SAT: integer units of 1 / DS s


class PlanBroken(Exception):
    """The rest of the plan is not valid from the observed state and the controller does not recover."""


# ------------------------------------------------------------------------------------------------ durations
class DurationModel:
    """Estimated duration [s] of an action from measured MuJoCo runs: per action kind, a + b x distance [m] between
    where the hand starts (its node, or its home pose) and the action's target node; kinds without a distance (grasp,
    release, ...) use the median. Fitted by bench_mj.py durations fit (out/bench_mj/durations.json)."""

    def __init__(self, coef: dict):
        self.coef = coef                                             # kind -> {"a": s, "b": s / m}

    @classmethod
    def load(cls, path: Path) -> "DurationModel":
        return cls(json.loads(Path(path).read_text())["coef"])

    def __call__(self, kind: str, dist: float) -> float:
        c = self.coef.get(kind) or self.coef.get("default", {"a": 3.0, "b": 0.0})
        return max(0.1, c["a"] + c["b"] * dist)

    @staticmethod
    def fit(rows: list[dict]) -> dict:
        """rows: {"kind", "dist", "dur"} of measured actions -> {"coef", "fit"}."""
        coef, fit = {}, {}
        for kind in sorted({r["kind"] for r in rows}):
            rs = [r for r in rows if r["kind"] == kind]
            d = np.array([r["dist"] for r in rs])
            y = np.array([r["dur"] for r in rs])
            if len(rs) >= 8 and np.ptp(d) > 0.05:
                A = np.c_[np.ones_like(d), d]
                (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
                if b < 0:
                    a, b = float(np.median(y)), 0.0
            else:
                a, b = float(np.median(y)), 0.0
            pred = a + b * d
            ss = float(((y - y.mean()) ** 2).sum())
            coef[kind] = {"a": round(float(a), 3), "b": round(float(b), 3)}
            fit[kind] = {"n": len(rs), "mae_s": round(float(np.abs(y - pred).mean()), 3),
                         "r2": round(1 - float(((y - pred) ** 2).sum()) / ss, 3) if ss > 0 else None,
                         "median_s": round(float(np.median(y)), 3)}
        coef["default"] = {"a": round(float(np.median([r["dur"] for r in rows])), 3), "b": 0.0}
        return {"coef": coef, "fit": fit}


def node_pos(sc, home: dict, arm: str, n) -> np.ndarray:
    """Position of node n in the live scene (a region's site, a grasp point's site); the arm's home pose for None."""
    try:
        if n is None:
            return home[arm]
        if n in sc.regions:
            return np.asarray(sc.region_site(n), float)
        if n in sc.grasps:
            return np.asarray(sc.site(sc.grasps[n]["site"]), float)
        if n in sc.objects:
            return np.asarray(sc.pose(sc.objects[n]["body"])[0], float)
    except Exception:                                                # noqa: BLE001
        pass
    return home[arm]


def act_dist(sc, home, x, frm: dict) -> float:
    """The distance feature of action x: from the hand's start node to the action's target node (0 if none)."""
    tgt = x.target if x.kind in ("move", "carry", "push", "handover") else None
    if tgt is None:
        return 0.0
    a = x.arms[0]
    return float(np.linalg.norm(node_pos(sc, home, a, tgt) - node_pos(sc, home, a, frm.get(a))))


# ------------------------------------------------------------------------------------------------ CP-SAT plans
def _acts(step) -> list:
    return [x for x in step if x.kind != "hold"]


def plan_makespan(T, dur_of, budget: float, workers: int, hint=None, H=None):
    """A plan minimising the lockstep makespan sum_t max_{action in step t} dur (dur_of(x, from_node) [s]).
    Returns (plan as lists of acts, status)."""
    from ortools.sat.python import cp_model
    import cpsat as C
    from bench_reactive import _hint, cp_plan
    t0 = time.perf_counter()
    left = lambda: budget - (time.perf_counter() - t0)
    if hint is None:
        hint, st = cp_plan(T, left(), workers, polish=min(2.0, budget / 4))
        if hint is None:
            return None, st
    H = H or len(hint) + MS_SLACK
    enc = C.Encoding(T, H)
    m = enc.m
    hi = int(DS * 600)
    D = [m.NewIntVar(0, hi, f"D{t}") for t in range(H)]
    for (k, t), lit in enc.x.items():
        x = enc.acts[k]
        if x.kind == "move":
            a = x.arms[0]
            for n1 in enc.at[a][t].values:
                e = enc.at[a][t].eq(n1)
                if e is False:
                    continue
                d = int(round(DS * dur_of(x, None if n1 == "-" else n1)))
                m.Add(D[t] >= d).OnlyEnforceIf([lit] if e is True else [lit, e])
        else:
            m.Add(D[t] >= int(round(DS * dur_of(x, None)))).OnlyEnforceIf(lit)
    _hint(enc, hint)
    m.Minimize(sum(D) + enc.steps)                                   # time first; one unit per step breaks ties
    s = C._solver(max(0.5, left()), workers)
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return hint, "hint"                                          # nothing better in time: the step plan
    return [a for a in (enc.step_acts(s, t) for t in range(H)) if a], "ok"


# ------------------------------------------------------------------------------------------------ controller
class PlanCtl:
    """Follows a CP-SAT plan in run_sim (replaces run_sim.choose). See the module docstring."""

    def __init__(self, T, plan, source="steps", recovery="repair", lockstep=False, dur: DurationModel | None = None,
                 budget=30.0, workers=4, polish=2.0, ms_budget=30.0):
        self.T0, self.source, self.recovery, self.lockstep = T, source, recovery, lockstep
        self.dur, self.budget, self.workers, self.polish, self.ms_budget = dur, budget, workers, polish, ms_budget
        self.plan = None if plan is None else [list(_acts(y)) for y in plan]
        self.plan = [y for y in (self.plan or []) if y] if plan is not None else None
        self.expect = T.init                                          # the state the plan expects now
        self.running: dict | None = None                              # run_sim's running dict (async; via tick)
        self.sc, self.home = None, {}
        self.started_ids: set = set()
        self.stats = {"plan_s": 0.0, "init_s": 0.0, "replans": {}, "broken": 0, "ms_status": None}
        self._init_done = False

    # -- hooks
    def attach(self, sc, robot, running=None):
        self.sc = sc
        if not self.home:
            self.home = {a: np.asarray(robot.tcp(a)[0], float) for a in ARMS}
        if running is not None:
            self.running = running

    def dur_of(self, x, frm_node) -> float:
        a = x.arms[0]
        frm = {a: frm_node}
        return self.dur(x.kind, act_dist(self.sc, self.home, x, frm)) if self.dur else 1.0

    # -- planning
    def _count(self, how):
        self.stats["replans"][how] = self.stats["replans"].get(how, 0) + 1

    def _new_plan(self, T, s, hint=None):
        """A full plan from s with the source's objective (time is counted by the caller)."""
        from bench_reactive import cp_plan
        if self.source == "makespan":
            plan, st = plan_makespan(T.with_init(s), self.dur_of, self.ms_budget, self.workers, hint=None)
            self.stats["ms_status"] = st
        else:
            plan, st = cp_plan(T.with_init(s), self.budget, self.workers, self.polish, hint=hint)
        return plan

    def _init(self, T, s):
        """At the first decision: the makespan plan (from the stored step plan as hint), or a step plan if none."""
        self._init_done = True
        t0 = time.perf_counter()
        if self.source == "makespan":
            plan, st = plan_makespan(T.with_init(s), self.dur_of, self.ms_budget, self.workers, hint=self.plan)
            self.stats["ms_status"] = st
            self.plan = [list(a) for a in plan] if plan else None
        elif self.plan is None:
            plan = self._new_plan(T, s)
            self.plan = [list(a) for a in plan] if plan else None
        self.stats["init_s"] = time.perf_counter() - t0
        self.stats["plan_s"] += self.stats["init_s"]
        self.stats["init_steps"] = len(self.plan or [])

    def _valid(self, T, s) -> bool:
        from bench_reactive import run_plan
        if R.goal_holds(T, s):
            return True
        seq = [[x] for y in self.plan for x in y]                    # one action at a time: partial steps are fine
        states = run_plan(T, s, seq)
        return bool(states) and R.goal_holds(T, states[-1])

    def _recover(self, T, s):
        """A new plan from s, or PlanBroken."""
        self.stats["broken"] += 1
        if self.recovery == "none":
            raise PlanBroken("plan no longer valid and no recovery")
        t0 = time.perf_counter()
        try:
            self._recover_inner(T, s)
        finally:
            dt = time.perf_counter() - t0
            self.stats["plan_s"] += dt
            self.stats["recover_s"] = self.stats.get("recover_s", []) + [round(dt, 3)]

    def _recover_inner(self, T, s):
        from bench_reactive import cp_patch, run_plan
        if self.recovery == "repair":
            flat = self.plan
            for j in range(len(flat)):                            # reuse a suffix
                st = run_plan(T, s, flat[j:])
                if st and R.goal_holds(T, st[-1]):
                    self.plan = flat[j:]
                    self._count("reuse")
                    return
            old = run_plan(T, self.expect, flat) or [self.expect]
            L = len(old) - 1
            got = cp_patch(T.with_init(s), [(w, L - j) for j, w in enumerate(old[:-1])], PATCH_H,
                           max(1.0, self.budget / 3), self.workers)
            if got is not None:
                bridge, j = got
                cand = bridge + ([] if j < 0 else flat[j:])
                st = run_plan(T, s, cand)
                if cand and st and R.goal_holds(T, st[-1]):
                    self.plan = cand
                    self._count("patch")
                    return
        plan = self._new_plan(T, s, hint=self.plan if self.recovery == "repair" else None)
        if not plan:
            raise PlanBroken("replan failed")
        self.plan = [list(a) for a in plan]
        self._count("replan")

    # -- bookkeeping
    def _started(self, x):
        for i, y in enumerate(self.plan):
            if x in y:
                y.remove(x)
                if not y:
                    self.plan.pop(i)
                if R.check(self.T_cur, self.expect, x) is None:
                    self.expect = R.apply(self.T_cur, self.expect, x)
                return

    def _sync(self):
        """Mark the actions run_sim actually started (async: an action can be chosen and then wait for a clash)."""
        if self.running is None:
            return
        for rec in {id(v): v for v in self.running.values()}.values():
            if id(rec) not in self.started_ids:
                self.started_ids.add(id(rec))
                self._started(rec["x"])

    # -- dispatch
    def _head(self, a):
        """(plan index, first pending action) of arm a, or None."""
        for i, y in enumerate(self.plan):
            for x in y:
                if a in x.arms:
                    return i, x
        return None

    def _free_to_start(self, T, s, a) -> object | None:
        """Arm a's next action if it can start now in s: legal, and it commutes with every pending action of the other
        arm that comes before it in the plan."""
        h = self._head(a)
        if h is None:
            return None
        i, x = h
        if len(x.arms) == 2 or R.check(T, s, x) is not None:
            return None
        before = [y for k in range(i) for y in self.plan[k] if a not in y.arms]
        if not before:
            return x
        s1, s2 = R.apply(T, s, x), s
        for y in before:
            if R.check(T, s1, y) is not None:
                return None
            s1 = R.apply(T, s1, y)
        for y in before:
            if R.check(T, s2, y) is not None:
                return None
            s2 = R.apply(T, s2, y)
        if R.check(T, s2, x) is not None:
            return None
        return x if R.apply(T, s2, x) == s1 else None

    @staticmethod
    def _match(cands, acts):
        want = frozenset(acts)
        for c in cands:
            if frozenset(_acts(c)) == want:
                return c
        return None

    def choose(self, args, net, st, T, s, cands, seen, joint=True):
        self.T_cur = T
        if not self._init_done:
            self._init(T, s)
            if self.plan is None:
                raise PlanBroken("no initial plan")
        self._sync()
        if not self._valid(T, s):
            self._recover(T, s)
        if self.lockstep:                                             # the plan's next step as it is
            acts = self.plan[0]
            y = self._match(cands, acts)
            if y is None:
                self._recover(T, s)
                acts = self.plan[0]
                y = self._match(cands, acts) or R.complete(s, acts)
            self.plan.pop(0)
            for x in acts:
                if R.check(T, self.expect, x) is None:
                    self.expect = R.apply(T, self.expect, x)
            return y
        if joint:
            first = self.plan[0]
            two = [x for x in first if len(x.arms) == 2]
            if two:
                return self._match(cands, two) or R.complete(s, two)
            pick = [x for x in (self._free_to_start(T, s, a) for a in ARMS) if x is not None]
            if len(pick) == 2:
                y = self._match(cands, pick)
                if y is not None:
                    return y
                pick = sorted(pick, key=lambda x: self._head(x.arms[0])[0])[:1]
            if not pick:                                              # the plan is valid from s: its first action is
                pick = [first[0]]                                     # legal now
            return self._match(cands, pick) or R.complete(s, pick)
        free = [a for a in ARMS if self.running is None or a not in self.running]
        a = free[0] if len(free) == 1 else None
        x = self._free_to_start(T, s, a) if a else None
        if x is not None:
            y = self._match(cands, [x])
            if y is not None:
                return y
        return self._match(cands, []) or cands[-1]                   # wait
