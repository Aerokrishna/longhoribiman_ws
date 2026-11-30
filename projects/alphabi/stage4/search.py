"""Policies over the abstract simulator: Z3 + event replanning, and MCTS guided by Z3 (phase P3, no networks).

Planner      Z3 on one incremental encoding of the simulator's grounding (inc_planner.IncPlanner), with this
             planner's own action costs; a query passes the start state as assumptions. Plans are cached per state,
             and so is every suffix of a plan (a state on a known plan reuses the rest of it). `hint` starts the
             horizon search near the expected plan length. cost_to_go is a plan's expected duration under retries
             (OutcomeModel.expected), the leaf value of the search. With a blocked reachability (statics change) it
             falls back to a fresh grounding per query.
Z3Replan     follow the current plan while the observed state is the one it predicted, replan otherwise.
MCTS         PUCT over joint steps from the current state. Root children: the planner's next step and the first
             steps of up to `k_alt` alternative plans of the same or one more step (Z3 with the found first steps
             excluded), each valued by a one-step lookahead -(expected step time + planner cost-to-go of its
             successor); these values start the children's estimates and, through a softmax, give the prior.
             Deeper nodes: `prior_w` on the planner's next step, the rest uniform over the legal steps. Transitions are
             sampled from the outcome model (failures, drops), leaves are valued by the planner, values are min-max
             normalized per node. Acts on the root child with the best mean return among those visited at least
             `min_visits` times. It differs from Z3Replan only where sampled outcomes change which step is best.
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECTS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_PROJECTS / "common"), str(_PROJECTS / "z3_smt")]   # problem, joint, pddl_ground; smt_planner

import math
import time
from dataclasses import dataclass, field

import numpy as np

import problem as P
from abstract import AbstractSim
from inc_planner import IncPlanner

NO_PLAN = 300.0        # cost-to-go of a state with no plan [s]


class Planner:
    def __init__(self, sim: AbstractSim, objective: str, costs: dict[str, int] | None, budget: float = 10.0,
                 leaf_budget: float | None = None, max_T: int = 40):
        self.sim, self.objective, self.costs = sim, objective, costs
        self.budget, self.leaf_budget = budget, leaf_budget or budget
        task = P.make_task(sim.problem, sim.wide, sim.blocked, costs)
        assert task.atoms == sim.task.atoms, "the planner's grounding must match the simulator's"
        self.inc = IncPlanner(task, sim.init, objective, max_T, budget)
        self.cache: dict = {}
        self._fresh_calls, self._fresh_time = 0, 0.0

    @property
    def calls(self) -> int:
        return self.inc.calls + self._fresh_calls

    @property
    def time(self) -> float:
        return self.inc.time + self._fresh_time

    def _sim_step(self, step) -> tuple:
        out = []
        for a in step:
            b = self.sim.by_name.get(a.name)
            if b is None:          # a duplicate merged under another name, e.g. (lift right left t)
                b = next(x for x in self.sim.task.actions if x.schema == a.schema and set(x.args) == set(a.args))
            out.append(b)
        return tuple(out)

    def _store(self, s, plan) -> None:
        state = s
        for k, step in enumerate(plan):
            self.cache.setdefault((state, ()), plan[k:])
            state = self.sim.apply(state, step)
        self.cache.setdefault((state, ()), [])

    def plan(self, s, blocked=(), hint: int = 0, leaf: bool = False) -> list[tuple] | None:
        key = (s, tuple(blocked))
        if key in self.cache:
            return self.cache[key]
        if blocked:
            task = P.make_task(self.sim.problem, self.sim.atoms(s), blocked, self.costs)
            raw, stats = P.solve(task, self.objective, budget=self.budget)
            self._fresh_calls += 1
            self._fresh_time += stats["time"]
            self.cache[key] = None if raw is None else [self._sim_step(st) for st in raw if st]
            return self.cache[key]
        self.inc.budget = self.leaf_budget if leaf else self.budget
        raw = self.inc.plan(s, min_T=max(0, hint))
        if raw is None:
            if not self.inc.timed_out:      # a timeout is not cached as "no plan"
                self.cache[key] = None
            return None
        plan = [self._sim_step(st) for st in raw if st]
        self._store(s, plan)
        return plan

    def cost_to_go(self, s, blocked=(), hint: int = 0, leaf: bool = True) -> float:
        if self.sim.is_goal(s):
            return 0.0
        plan = self.plan(s, blocked, hint, leaf)
        return NO_PLAN if plan is None else sum(self.sim.expected_duration(step) for step in plan)

    def alternatives(self, s, k: int, T: int) -> list[list[tuple]]:
        plans = self.inc.first_steps(s, k, T, extra=1, budget=self.leaf_budget)
        return [[self._sim_step(st) for st in p if st] for p in plans]


class Z3Replan:
    """`hint0`: plan length expected from the initial state (the horizon search starts there)."""
    name = "z3+replan"

    def __init__(self, planner: Planner, hint0: int = 0):
        self.planner, self.hint0 = planner, hint0
        self.reset()

    def reset(self):
        self.steps, self.i, self.predicted = None, 0, None

    def act(self, s, blocked=()):
        if self.steps is None or s != self.predicted or self.i >= len(self.steps):
            hint = max(0, len(self.steps) - self.i - 1) if self.steps else self.hint0
            self.steps, self.i = self.planner.plan(s, blocked, hint=hint), 0
            if not self.steps:
                return None
        step = self.steps[self.i]
        self.i += 1
        self.predicted = self.planner.sim.apply(s, step)
        return step


@dataclass
class Node:
    steps: list
    prior: np.ndarray
    q0: np.ndarray | None = None      # starting value of unvisited children (root lookahead)
    hint: int = 0                     # expected remaining plan length at this node
    n: np.ndarray = None
    w: np.ndarray = None
    visits: int = 0

    def __post_init__(self):
        self.n = np.zeros(len(self.steps))
        self.w = np.zeros(len(self.steps))


class MCTS:
    name = "mcts(z3 prior+leaf)"

    def __init__(self, planner: Planner, n_sim: int = 32, c: float = 1.25, prior_w: float = 0.6, depth: int = 6,
                 temp: float = 2.0, min_visits: int = 4, k_alt: int = 4, hint0: int = 0, seed: int = 0):
        self.planner, self.sim = planner, planner.sim
        self.n_sim, self.c, self.prior_w, self.depth, self.temp = n_sim, c, prior_w, depth, temp
        self.min_visits, self.k_alt = min_visits, k_alt
        self.rng = np.random.default_rng(seed)
        self.nodes: dict = {}
        self.hint0 = hint0
        self.last_plan_len = hint0 + 1

    def reset(self):
        self.nodes, self.last_plan_len = {}, self.hint0 + 1

    def _node(self, s, blocked, hint: int) -> Node:
        steps = self.sim.legal(s)
        prior = np.full(len(steps), (1.0 - self.prior_w) / max(len(steps), 1))
        plan = self.planner.plan(s, blocked, hint=hint, leaf=True)
        if plan:
            names = {a.name for a in plan[0]}
            hit = [k for k, st in enumerate(steps) if {a.name for a in st} == names]
            if hit:
                prior[hit[0]] += self.prior_w
        return Node(steps, prior / prior.sum(), hint=len(plan) if plan else hint)

    def _root(self, s, blocked) -> Node | None:
        plan = self.planner.plan(s, blocked, hint=max(0, self.last_plan_len - 1))
        if not plan:
            return None
        T = len(plan)
        cands = [plan[0]]
        if not blocked and self.k_alt > 0:
            for alt in self.planner.alternatives(s, self.k_alt, T):
                if alt and {a.name for a in alt[0]} not in [{a.name for a in c} for c in cands]:
                    cands.append(alt[0])
        q0 = np.array([-(self.sim.expected_duration(c)
                         + self.planner.cost_to_go(self.sim.apply(s, c), blocked, hint=max(0, T - 2)))
                       for c in cands])
        p = np.exp((q0 - q0.max()) / self.temp)
        return Node(cands, p / p.sum(), q0, hint=T)

    def _select(self, node: Node) -> int:
        q = np.where(node.n > 0, node.w / np.maximum(node.n, 1), np.nan if node.q0 is None else node.q0)
        seen = q[~np.isnan(q)]
        if seen.size and seen.max() > seen.min():
            qn = (q - seen.min()) / (seen.max() - seen.min())
        else:
            qn = np.where(np.isnan(q), 0.0, 0.5)
        qn = np.nan_to_num(qn, nan=0.0)
        u = self.c * node.prior * math.sqrt(node.visits + 1) / (1.0 + node.n)
        return int(np.argmax(qn + u))

    def _simulate(self, s, blocked, d: int, hint: int) -> float:
        if self.sim.is_goal(s):
            return 0.0
        key = (s, tuple(blocked))
        node = self.nodes.get(key)
        if node is None or d >= self.depth or not node.steps:
            if node is None:
                self.nodes[key] = self._node(s, blocked, hint)
            return -self.planner.cost_to_go(s, blocked, hint=hint)
        k = self._select(node)
        s2, dt, _ = self.sim.sample(s, node.steps[k], self.rng)
        g = -dt + self._simulate(s2, blocked, d + 1, max(0, node.hint - 2))
        node.n[k] += 1
        node.w[k] += g
        node.visits += 1
        return g

    def act(self, s, blocked=()):
        key = (s, tuple(blocked))
        root = self._root(s, blocked)
        if root is None:
            return None
        self.nodes[key] = root
        self.last_plan_len = root.hint
        if len(root.steps) > 1:
            for _ in range(self.n_sim):
                self._simulate(s, blocked, 0, root.hint)
        q = np.where(root.n >= self.min_visits, root.w / np.maximum(root.n, 1), -np.inf)
        if not np.isfinite(q).any():
            q = root.q0
        return root.steps[int(np.argmax(q))]


@dataclass
class Episode:
    success: bool
    makespan: float
    steps: int
    failures: int
    decisions_s: float
    trace: list = field(default_factory=list)


def run_episode(sim: AbstractSim, policy, perturbs=(), seed: int = 0, max_steps: int = 80) -> Episode:
    """One episode; outcomes and perturbations are drawn from a generator seeded by `seed` (the same for every
    policy)."""
    rng = np.random.default_rng(seed)
    prng = np.random.default_rng(seed + 7919)
    policy.reset()
    s, blocked, t, fails, think, trace = sim.init, [], 0.0, 0, 0.0, []
    for p in [p for p in perturbs if p.after == 0]:
        s, b = sim.perturb(s, p, prng)
        blocked += [b] if b else []
    for k in range(max_steps):
        if sim.is_goal(s):
            return Episode(True, t, k, fails, think, trace)
        t0 = time.perf_counter()
        step = policy.act(s, tuple(blocked))
        think += time.perf_counter() - t0
        if step is None:
            break
        s, dt, ok = sim.sample(s, step, rng)
        t += dt
        fails += ok.count(False)
        trace.append(" ".join(a.name for a in step) + ("" if all(ok) else "  FAILED"))
        for p in [p for p in perturbs if p.after == k + 1]:
            s, b = sim.perturb(s, p, prng)
            blocked += [b] if b else []
            trace.append(f"  perturbation {p}")
    return Episode(sim.is_goal(s), t, len([x for x in trace if not x.startswith("  ")]), fails, think, trace)
