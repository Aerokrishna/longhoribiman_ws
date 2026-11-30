"""Abstract simulator: the symbolic successor plus sampled outcomes.

A state is a frozenset of atom ids of one grounding of the problem (made from its initial state, so every atom a
real execution can reach has an id: grounding keeps everything reachable in the delete relaxation). A joint step is
a tuple of ground actions on disjoint arms that do not interfere (the planner's step semantics, joint.py).

Outcome model, per action schema:
    duration   normal(mean, sd) [s], clipped at 30 % of the mean; a lockstep step lasts as long as its longest
               action, plus the executor's 0.3 s settle (already in the measured means)
    p_fail     probability that the action fails. A failure costs the full duration and
                 retry  has no effect (missed grasp, short push)
                 drop   (handover) the giver's item falls to the env's drop region, if that region is clear
Means and sds come from MuJoCo runs (calibrate.py -> out/durations.json); failure rates are set per experiment.
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECTS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_PROJECTS / "common"), str(_PROJECTS / "z3_smt")]   # problem, joint, pddl_ground; smt_planner

import json
from dataclasses import dataclass, field

import numpy as np

import problem as P
from joint import _conflict

HERE = Path(__file__).resolve().parent
DROP_REGION = {"env4_basket_push": "md", "env1_long_horizon": "lg"}   # where a failed handover drops the item
TICK = 0.5                                                             # planner cost unit [s]


@dataclass
class OutcomeModel:
    mean: dict[str, float]
    sd: dict[str, float]
    p_fail: dict[str, float] = field(default_factory=dict)
    drop: tuple[str, ...] = ("handover",)

    @classmethod
    def load(cls, p_fail: dict[str, float] | None = None, path: Path = HERE / "out" / "durations.json"):
        d = json.loads(path.read_text())
        return cls({k: v["mean"] for k, v in d.items()}, {k: v["sd"] for k, v in d.items()}, dict(p_fail or {}))

    def fail(self, schema: str) -> float:
        return self.p_fail.get(schema, self.p_fail.get("*", 0.0))

    def expected(self, schema: str) -> float:
        """Expected time to get the action done when failures are simply retried."""
        return self.mean[schema] / max(1.0 - self.fail(schema), 1e-3)

    def costs(self, expected: bool = True) -> dict[str, int]:
        """Integer planner costs [ticks]: mean durations, or expected durations under retries."""
        f = self.expected if expected else (lambda s: self.mean[s])
        return {s: max(1, round(f(s) / TICK)) for s in self.mean}


class AbstractSim:
    def __init__(self, problem, model: OutcomeModel, env: str, blocked=()):
        self.problem, self.model, self.env = problem, model, env
        # ground on the initial state plus every item at every placeable region, so states a perturbation creates
        # (an item put where no action could take it) have ids too. Grounding compiles atoms no action changes into
        # constants evaluated against its init, so a second pass adds only the atoms some action changes.
        st = P.statics(problem)
        places = [r for r in P.objects(problem, "region") if ("placeable", r) in st]
        extra = {("at", o, r) for o in P.objects(problem, "item") for r in places} | {("clear", r) for r in places}
        touched = P.make_task(problem, P.fluents(problem) | extra, blocked).index
        self.wide = P.fluents(problem) | {a for a in extra if a in touched}     # planners ground on this too
        self.blocked = tuple(blocked)
        self.task = P.make_task(problem, self.wide, blocked)
        self.by_name = {a.name: a for a in self.task.actions}
        self.init = frozenset(P.ids(self.task, P.fluents(problem)))
        self.general: list[str] = []                    # surfaces a random displacement may use
        self.drop_region = DROP_REGION.get(env)        # a region, a list of regions (first clear one), or "lost"
        self._legal: dict[frozenset, list] = {}

    # ------------------------------------------------------------------ states
    def atoms(self, s) -> set[tuple]:
        return {self.task.atoms[i] for i in s} | {a for a in self.task.static if a[0] in P.CHANGING}

    def from_atoms(self, atoms) -> frozenset:
        return frozenset(P.ids(self.task, atoms))

    def is_goal(self, s) -> bool:
        return self.task.goal <= s and not (self.task.goal_neg & s)

    def legal(self, s) -> list[tuple]:
        if s not in self._legal:
            app = [a for a in self.task.actions if a.pre <= s and not (a.pre_neg & s)]
            arms = self.task.arms
            single = {arm: [a for a in app if a.arms == (arm,)] for arm in arms}
            out = [(a,) for a in app if len(a.arms) > 1]
            out += [(a,) for arm in arms for a in single[arm]]
            out += [(a, b) for a in single[arms[0]] for b in single[arms[1]]
                    if not (_conflict(a, b) or _conflict(b, a))]
            self._legal[s] = out
        return self._legal[s]

    # ------------------------------------------------------------------ transitions
    def apply(self, s, step) -> frozenset:
        for a in step:
            s = (s - a.dele) | a.add
        return frozenset(s)

    def _drop(self, s, a) -> frozenset:
        giver, item = a.args[0], a.args[2]
        r = self.drop_region
        idx = self.task.index
        if r == "lost":          # the item falls where neither arm reaches: the task can no longer be solved
            return frozenset((s - {idx[("holding", giver, item)]}) | {idx[("handempty", giver)]})
        if isinstance(r, (list, tuple)):
            r = next((x for x in r if ("clear", x) in idx and idx[("clear", x)] in s), None)
        need = [("at", item, r), ("clear", r), ("holding", giver, item), ("handempty", giver)]
        if r is None or any(x not in idx for x in need) or idx[("clear", r)] not in s:
            return s
        return frozenset((s - {idx[("holding", giver, item)], idx[("clear", r)]})
                         | {idx[("at", item, r)], idx[("handempty", giver)]})

    def sample(self, s, step, rng: np.random.Generator) -> tuple[frozenset, float, list[bool]]:
        """Sampled next state, step duration [s] and per-action success."""
        ok, dur = [], 0.0
        for a in step:
            m, sd = self.model.mean[a.schema], self.model.sd[a.schema]
            dur = max(dur, max(0.3 * m, rng.normal(m, sd)))
            ok.append(rng.random() >= self.model.fail(a.schema))
        out = s
        for a, good in zip(step, ok):
            if good:
                out = (out - a.dele) | a.add
            elif a.schema in self.model.drop:
                out = self._drop(out, a)
        return frozenset(out), dur, ok

    def expected_duration(self, step) -> float:
        return max(self.model.expected(a.schema) for a in step)

    # ------------------------------------------------------------------ perturbations
    def perturb(self, s, p, rng: np.random.Generator | None = None) -> tuple[frozenset, tuple | None]:
        """`move` / `remove` an item, `displace` a random loose item onto a random clear surface of
        `self.general` (with `rng`), or `block` a reachability (returned: the planner must drop that fact)."""
        if p.kind == "block":
            return s, (p.obj, p.where)
        atoms = self.atoms(s)
        obj, where = p.obj, p.where
        if p.kind == "displace":
            st = P.statics(self.problem)
            fixed = {a[1] for a in st if a[0] in ("heavy", "container")}
            loose = sorted(a for a in atoms if a[0] == "at" and a[1] not in fixed and a[2] in self.general)
            if not loose:
                return s, None
            obj = loose[rng.integers(len(loose))][1]
            goals = {a[2] for _, a in self.problem.goal if a[0] == "at" and a[1] == obj}
            free = sorted(r for r in self.general if ("clear", r) in atoms and r not in goals)
            if not free:
                return s, None
            where = free[rng.integers(len(free))]
        prim = {a for a in P.primary(atoms)
                if not (a[0] == "at" and a[1] == obj) and not (a[0] == "holding" and a[2] == obj)}
        if p.kind in ("move", "displace"):
            prim.add(("at", obj, where))
        return self.from_atoms(P.derive(self.problem, prim)), None
