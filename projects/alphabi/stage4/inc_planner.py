"""Z3 planning from many start states on one encoding.

smt_planner.plan builds the bounded-planning formula for one initial state, and most of its time is spent building
it in Python. The formula's layers depend only on the grounded actions, not on the initial state, so here they are
built once per task (unrolled to `max_T`), and each query passes its start state as assumptions on the time-0
atoms. Queries are then SAT calls only. Same encoding (smt_planner.Encoding), same objectives:

    steps      least T, then least lockstep duration at that T
    duration   least lockstep duration; longer horizons are searched while T * (cheapest action) < best, as in
               smt_planner.plan, all within `budget` seconds per query

State invariants (smt_planner.invariants) are derived from the real initial state: they hold in every state the
abstract simulator can reach (an item is in one place, a hand at one region), so they stay valid for every query.
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECTS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_PROJECTS / "common"), str(_PROJECTS / "z3_smt")]   # problem, joint, pddl_ground; smt_planner

import time

import z3

from joint import Plan, plan_cost
from pddl_ground import Task
from smt_planner import Encoding

FIND = 300.0     # extra seconds, beyond the budget, to find a first plan


class IncPlanner:
    def __init__(self, task: Task, init: frozenset, objective: str = "duration", max_T: int = 40,
                 budget: float = 5.0):
        self.task, self.objective, self.max_T, self.budget = task, objective, max_T, budget
        wide, task.init = task.init, frozenset(init)
        try:
            self.enc = Encoding(task)
        finally:
            task.init = wide
        self.solver = z3.Solver()
        self.depth, self.goals = 0, {}
        self.f0 = [self.enc.f(0, i) for i in range(len(task.atoms))]
        self.calls, self.time = 0, 0.0
        self.timed_out = False      # the last plan() gave up before finding any plan (not: no plan exists)

    def _horizon(self, T: int) -> z3.BoolRef:
        while self.depth < T:
            self.solver.add(self.enc.layer(self.depth))
            self.depth += 1
        if T not in self.goals:
            self.goals[T] = z3.Bool(f"goal{T}")
            self.solver.add(z3.Implies(self.goals[T], self.enc.goal(T)))
        return self.goals[T]

    def _check(self, assumptions, deadline: float) -> bool | None:
        left = deadline - time.perf_counter()
        if left <= 0:
            return None
        self.solver.set(timeout=max(1, int(left * 1000)))
        r = self.solver.check(*assumptions)
        return None if r == z3.unknown else r == z3.sat

    def plan(self, s: frozenset, min_T: int = 0) -> Plan | None:
        t0 = time.perf_counter()
        deadline = t0 + self.budget
        self.calls += 1
        self.timed_out = False
        try:
            return self._plan(s, min_T, deadline)
        finally:
            self.time += time.perf_counter() - t0

    def _plan(self, s, min_T, deadline) -> Plan | None:
        init = [f if i in s else z3.Not(f) for i, f in enumerate(self.f0)]
        if self.task.goal <= s and not (self.task.goal_neg & s):
            return []
        T_star, best = None, None
        for T in range(min_T, self.max_T + 1):
            r = self._check(init + [self._horizon(T)], deadline + FIND)   # finding a plan gets extra time
            if r is None:
                self.timed_out = True
                return None
            if r:
                T_star, best = T, self.enc.decode(self.solver.model(), T)
                break
        if T_star is None:
            return None
        # least duration at T* (and, for "duration", at longer horizons that can still be cheaper)
        horizons = [T_star]
        while horizons:
            T = horizons.pop(0)
            fixed = init + [self._horizon(T)]
            if T > T_star:
                lit, c = self.enc.busy(T)
                self.solver.add(c)
                fixed.append(lit)
            bound = plan_cost(best)["duration"] - 1 if T > T_star else None
            while True:
                b = plan_cost(best)["duration"] - 1 if bound is None else bound
                lit, c = self.enc.at_most("duration", T, b)
                self.solver.add(c)
                r = self._check(fixed + [lit], deadline)
                if not r:
                    break
                best, bound = self.enc.decode(self.solver.model(), T), None
            if r is None:
                break
            if self.objective == "duration" and (T + 1) * self.enc.cmin < plan_cost(best)["duration"] \
                    and T + 1 <= self.max_T:
                horizons.append(T + 1)
        return best

    def first_steps(self, s: frozenset, k: int, T: int, extra: int = 1, budget: float = 3.0) -> list[Plan]:
        """Up to k plans of T .. T+extra steps (no idle step beyond T) with pairwise different first steps: each
        found first step is excluded by a guarded clause before the next search."""
        t0 = time.perf_counter()
        deadline = t0 + budget
        init = [f if i in s else z3.Not(f) for i, f in enumerate(self.f0)]
        index = {id(a): j for j, a in enumerate(self.task.actions)}
        x0 = [self.enc.x(0, j) for j in range(len(self.task.actions))]
        found, guards = [], []
        try:
            for h in range(max(T, 1), T + extra + 1):
                fixed = init + [self._horizon(h)]
                if h > T:
                    lit, c = self.enc.busy(h)
                    self.solver.add(c)
                    fixed.append(lit)
                while len(found) < k:
                    if not self._check(fixed + guards, deadline):
                        break
                    plan = self.enc.decode(self.solver.model(), h)
                    found.append(plan)
                    first = {index[id(a)] for a in plan[0]}
                    g = z3.Bool(f"alt{next(self.enc.fresh)}")
                    self.solver.add(z3.Implies(g, z3.Or([z3.Not(x0[j]) if j in first else x0[j]
                                                         for j in range(len(x0))])))
                    guards.append(g)
        finally:
            self.calls += 1
            self.time += time.perf_counter() - t0
        return found
