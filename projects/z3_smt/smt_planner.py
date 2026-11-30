"""Joint-action task planner on Z3: bounded planning with an incremental horizon.

For a horizon T there is one Bool per fluent atom per time 0..T and one Bool per ground action per step 0..T-1:
  init      atoms at t = 0 are fixed (closed world)
  pre/eff   x[t,a] -> pre(a) at t, add(a) at t+1, not del(a) at t+1
  frame     an atom changes between t and t+1 only if an action at t adds / deletes it
  slots     at most one action per arm per step; a bimanual action takes both slots
  joint     actions on different arms that interfere are never in the same step (joint.interference)
  goal      at T
plus redundant state invariants (an item is in exactly one place, a hand at one region), which only speed up the
solver. T = 0, 1, 2, ... until SAT: the first SAT T* is the least number of joint steps, and UNSAT at T*-1 proves it.

Costs are then minimized lexicographically on the same incremental solver: find a plan, require the cost to be one
lower (a pseudo-Boolean bound behind an assumption), repeat until UNSAT, which proves the optimum; then fix that cost
and do the same for the next one. Duration uses Bools y[t,k] = "step t lasts at least level k", so everything stays
Boolean.

Objectives (plan cost = steps T, duration D = sum over steps of the longest action, energy E = sum of action costs):
  steps     (T, D, E)
  duration  (D, T, E)   both need longer horizons than T*; the search stops once no longer plan can be cheaper:
  energy    (E, T, D)   a plan with an all-idle step is no better than a shorter one, so a better plan of length T
                        costs at least T * (cheapest action), and T stops growing when that reaches the best cost.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))  # joint, pddl_ground

import itertools
import time
from collections import defaultdict

import z3

from joint import Plan, interference, plan_cost
from pddl_ground import Task


def invariants(task: Task) -> list[tuple[frozenset[int], bool]]:
    """Atom groups of which at most one is true in every reachable state, and whether exactly one is.

    Candidates: atoms of one predicate that differ in a single argument, and all atoms that mention one object. A
    candidate is kept if init has at most one of it true and every action that makes one true requires and deletes
    another (so parallel steps keep it too: two such actions would delete the same atom and interfere).
    """
    candidates = defaultdict(set)
    for i, atom in enumerate(task.atoms):
        for pos in range(1, len(atom)):
            candidates[("pred", atom[0], pos, atom[1:pos] + atom[pos + 1:])].add(i)
            candidates[("obj", atom[pos])].add(i)
    out, seen = [], set()
    for group in map(frozenset, candidates.values()):
        if len(group) < 2 or group in seen:
            continue
        seen.add(group)
        if len(task.init & group) > 1:
            continue
        ok = True
        for a in task.actions:
            added = a.add & group
            if added and (len(added) > 1 or not (added <= a.pre or a.dele & group & a.pre)):
                ok = False
                break
        if ok:
            exact = len(task.init & group) == 1 and all(a.add & group for a in task.actions if a.dele & group)
            out.append((group, exact))
    return out


class Encoding:
    def __init__(self, task: Task, sequential: bool = False):
        self.task, self.sequential = task, sequential
        self.pairs = interference(task)
        self.groups = invariants(task)
        self.adders, self.deleters, self.slots = defaultdict(list), defaultdict(list), defaultdict(list)
        for k, a in enumerate(task.actions):
            for i in a.add:
                self.adders[i].append(k)
            for i in a.dele:
                self.deleters[i].append(k)
            for arm in a.arms:
                self.slots[arm].append(k)
        self.levels = sorted({a.cost for a in task.actions})  # step durations a step can have
        self.cmin = self.levels[0]
        self.fresh = itertools.count()

    def f(self, t: int, i: int) -> z3.BoolRef:
        return z3.Bool(f"f{t}_{i}")

    def x(self, t: int, k: int) -> z3.BoolRef:
        return z3.Bool(f"x{t}_{k}")

    def y(self, t: int, level: int) -> z3.BoolRef:
        return z3.Bool(f"y{t}_{level}")

    def init(self) -> list:
        return [self.f(0, i) if i in self.task.init else z3.Not(self.f(0, i)) for i in range(len(self.task.atoms))]

    def layer(self, t: int) -> list:
        """Constraints of step t, between times t and t+1."""
        out = []
        f, x, y = self.f, self.x, self.y
        for k, a in enumerate(self.task.actions):
            body = [f(t, i) for i in a.pre] + [z3.Not(f(t, i)) for i in a.pre_neg]
            body += [f(t + 1, i) for i in a.add] + [z3.Not(f(t + 1, i)) for i in a.dele]
            body.append(y(t, self.levels.index(a.cost)))
            out.append(z3.Implies(x(t, k), z3.And(body)))
        out += [z3.Implies(y(t, n), y(t, n - 1)) for n in range(1, len(self.levels))]
        for i in range(len(self.task.atoms)):
            out.append(z3.Implies(z3.And(f(t, i), z3.Not(f(t + 1, i))), z3.Or([x(t, k) for k in self.deleters[i]])))
            out.append(z3.Implies(z3.And(z3.Not(f(t, i)), f(t + 1, i)), z3.Or([x(t, k) for k in self.adders[i]])))
        if self.sequential:
            out.append(z3.AtMost(*[x(t, k) for k in range(len(self.task.actions))], 1))
        else:
            out += [z3.AtMost(*[x(t, k) for k in ks], 1) for ks in self.slots.values()]
            out += [z3.Not(z3.And(x(t, i), x(t, j))) for i, j in self.pairs]
        for group, exact in self.groups:
            out.append(z3.AtMost(*[f(t + 1, i) for i in group], 1))
            if exact:
                out.append(z3.Or([f(t + 1, i) for i in group]))
        return out

    def goal(self, T: int) -> z3.BoolRef:
        return z3.And([self.f(T, i) for i in self.task.goal] + [z3.Not(self.f(T, i)) for i in self.task.goal_neg])

    def at_most(self, cost: str, T: int, bound: int) -> z3.BoolRef:
        """A fresh literal that, when assumed, bounds `cost` of the first T steps by `bound`."""
        if cost == "energy":
            terms = [(self.x(t, k), a.cost) for t in range(T) for k, a in enumerate(self.task.actions)]
        else:  # duration: step t lasts levels[n] if y[t, 0..n] are true
            steps = [self.levels[0]] + [b - a for a, b in zip(self.levels, self.levels[1:])]
            terms = [(self.y(t, n), w) for t in range(T) for n, w in enumerate(steps)]
        lit = z3.Bool(f"bound{next(self.fresh)}")
        return lit, z3.Implies(lit, z3.PbLe(terms, bound) if terms else z3.BoolVal(bound >= 0))

    def busy(self, T: int) -> tuple[z3.BoolRef, z3.BoolRef]:
        """A fresh literal that, when assumed, makes every one of the first T steps run an action."""
        lit = z3.Bool(f"busy{next(self.fresh)}")
        acts = range(len(self.task.actions))
        return lit, z3.Implies(lit, z3.And([z3.Or([self.x(t, k) for k in acts]) for t in range(T)]))

    def decode(self, model: z3.ModelRef, T: int) -> Plan:
        acts = self.task.actions
        return [[a for k, a in enumerate(acts) if z3.is_true(model.eval(self.x(t, k)))] for t in range(T)]


OBJECTIVES = {"steps": ("duration", "energy"), "duration": ("duration", "energy"), "energy": ("energy", "duration")}


def plan(task: Task, objective: str = "steps", sequential: bool = False, max_T: int = 60,
         budget: float = 120.0, min_T: int = 0, verbose: bool = False) -> tuple[Plan | None, dict]:
    """`budget` [s] caps the search of horizons beyond T* (duration / energy only); the stats say how far it got.
    `min_T` starts the horizon search there, so T* is only the least step count if no plan is shorter than min_T."""
    t0 = time.perf_counter()
    enc = Encoding(task, sequential)
    stats = {"atoms": len(task.atoms), "actions": len(task.actions), "interfering_pairs": len(enc.pairs),
             "invariants": len(enc.groups), "horizons": [], "sat_calls": 0}
    log = (lambda msg: print(f"  {msg}  ({time.perf_counter() - t0:.2f} s)")) if verbose else (lambda msg: None)
    solver = z3.Solver()
    solver.add(enc.init())
    goals, depth = {}, [0]

    def horizon(T: int) -> z3.BoolRef:
        """Unroll the solver to T steps; returns the literal that switches on the goal at T."""
        while depth[0] < T:
            solver.add(enc.layer(depth[0]))
            depth[0] += 1
        if T not in goals:
            goals[T] = z3.Bool(f"goal{T}")
            solver.add(z3.Implies(goals[T], enc.goal(T)))
        return goals[T]

    deadline = [None]  # set for phase 2: cost minimization stops at the budget, keeping the best plan so far

    def check(*assumptions) -> bool:
        stats["sat_calls"] += 1
        if deadline[0] is not None:
            left = deadline[0] - time.perf_counter()
            if left <= 0:
                raise TimeoutError
            solver.set(timeout=max(1, int(left * 1000)))
        res = solver.check(*assumptions)
        if res == z3.unknown:
            raise TimeoutError(solver.reason_unknown())
        return res == z3.sat

    def cheapest(T: int, costs: tuple[str, ...], below: int | None, found: list) -> bool:
        """Lexicographically cheapest plan of T steps; appends each improvement to `found`. Returns whether every
        cost was proved minimal. With `below`, only plans with costs[0] < below and without an all-idle step are
        searched (one with such a step is no cheaper than a shorter plan)."""
        fixed = [horizon(T)]
        if below is not None:
            for lit, c in (enc.at_most(costs[0], T, below - 1), enc.busy(T)):
                solver.add(c)
                fixed.append(lit)
        try:
            if not check(*fixed):
                return True
            found.append(enc.decode(solver.model(), T))
            for cost in costs:
                while True:
                    lit, c = enc.at_most(cost, T, plan_cost(found[-1])[cost] - 1)
                    solver.add(c)
                    if not check(*fixed, lit):
                        break
                    found.append(enc.decode(solver.model(), T))
                log(f"T={T:>2}: {cost} {plan_cost(found[-1])[cost]} is optimal")
                lit, c = enc.at_most(cost, T, plan_cost(found[-1])[cost])
                solver.add(c)
                fixed.append(lit)
            return True
        except TimeoutError:
            log(f"T={T:>2}: budget used up")
            return False

    # 1. least T with a plan
    T_star = None
    for T in range(min_T, max_T + 1):
        res = check(horizon(T))
        stats["horizons"].append((T, res, round(time.perf_counter() - t0, 3)))
        log(f"T={T:>2}: {'sat' if res else 'unsat'}")
        if res:
            T_star = T
            break
    if T_star is None:
        stats["time"] = time.perf_counter() - t0
        return None, stats
    stats["T_star"] = T_star
    stats["T_star_proved"] = T_star > min_T or min_T == 0
    first_plan = enc.decode(solver.model(), T_star)

    # 2. cheapest plan by the objective, within the budget; for duration / energy also longer horizons while a
    # longer plan can still be cheaper
    deadline[0] = time.perf_counter() + budget
    costs = OBJECTIVES[objective]
    found = [first_plan]
    stats["costs_proved_at_T_star"] = cheapest(T_star, costs, None, found)
    if objective != "steps":
        T = T_star + 1
        while T * enc.cmin < plan_cost(found[-1])[costs[0]] and T <= max_T:
            n = len(found)
            if not cheapest(T, costs, plan_cost(found[-1])[costs[0]], found):
                break
            log(f"T={T:>2}: {'cheaper plan' if len(found) > n else 'nothing cheaper'}")
            T += 1
        stats["T_checked_up_to"] = T - 1
        # horizons past this cannot hold a cheaper plan; if T_checked_up_to is below it, optimality is not proved
        stats["T_needed"] = -(-plan_cost(found[-1])[costs[0]] // enc.cmin) - 1
        stats["proved_optimal"] = stats["costs_proved_at_T_star"] and stats["T_checked_up_to"] >= stats["T_needed"]
    stats["time"] = time.perf_counter() - t0
    return found[-1], stats
