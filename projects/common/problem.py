"""Grounded tasks from symbolic states, for replanning.

A state is a set of fluent atoms (tuples such as ("at", "x", "xr")). A problem file gives the objects, the goal and
the static facts (`reachable`, `placeable`, `push-path`, ...); `make_task` grounds the alphabi domain on (state +
statics, goal) in memory, so the planner can start from any observed state. Static facts can be blocked (a
perturbation that takes a region out of an arm's reach).

Derived fluents (handempty, free, clear, sealed) follow from the primary ones (hand-at, holding, gripping, at, in,
lifted, closed) and the statics; `derive` recomputes them, so an observed state only needs the primary atoms.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from joint import Plan                                                     # noqa: E402
from pddl_ground import Problem, Task, ground, parse_domain, parse_problem  # noqa: E402

DOMAIN_PATH = HERE / "domain.pddl"
TASKS = ROOT / "pddl" / "tasks"
DOMAIN = parse_domain(DOMAIN_PATH.read_text())
CHANGING = {lit[0] for s in DOMAIN.schemas.values() for lit in s.add + s.dele}   # fluent predicates
PRIMARY = ("hand-at", "holding", "gripping", "at", "in", "lifted", "closed", "tray-at")


def load_problem(env: str) -> Problem:
    """A task of pddl/tasks by name prefix (env1, env4, ...), or a .pddl path."""
    if env.endswith(".pddl"):
        return parse_problem(Path(env).read_text())
    hits = sorted(TASKS.glob(f"{env}*.pddl"))
    if not hits:
        raise FileNotFoundError(f"no task matches {env!r} in {TASKS}")
    return parse_problem(hits[0].read_text())


def objects(problem: Problem, typ: str) -> list[str]:
    return [o for o, t in problem.objects if t == typ]


def statics(problem: Problem, blocked=()) -> set[tuple]:
    """Static facts of the problem, minus the (arm, region) pairs in `blocked`."""
    out = {a for a in problem.init if a[0] not in CHANGING}
    return out - {("reachable", arm, r) for arm, r in blocked}


def fluents(problem: Problem) -> set[tuple]:
    return {a for a in problem.init if a[0] in CHANGING}


def primary(state) -> set[tuple]:
    return {a for a in state if a[0] in PRIMARY}


def derive(problem: Problem, prim: set[tuple]) -> set[tuple]:
    """Full fluent state from its primary atoms."""
    st = statics(problem)
    out = set(prim)
    for arm in objects(problem, "arm"):
        holds = any(a[0] == "holding" and a[1] == arm for a in prim)
        grips = any(a[0] == "gripping" and a[1] == arm for a in prim)
        if not holds and not grips:
            out.add(("handempty", arm))
        if not grips:
            out.add(("free", arm))
    occupied = {a[2] for a in prim if a[0] == "at"}
    for r in objects(problem, "region"):
        if (("placeable", r) in st or ("insertion-site", r) in st) and r not in occupied:
            out.add(("clear", r))
    for f in st:
        if f[0] == "opens" and ("closed", f[1]) in prim:
            out.add(("sealed", f[2]))
    return out


def make_task(problem: Problem, state: set[tuple], blocked=(), costs: dict[str, int] | None = None) -> Task | None:
    """Ground the domain on `state`; None if a goal atom can no longer become true."""
    p = Problem(problem.name, problem.objects, set(state) | statics(problem, blocked), problem.goal)
    try:
        task = ground(DOMAIN, p)
    except AssertionError:
        return None
    if costs:
        for a in task.actions:
            a.cost = costs.get(a.schema, a.cost)
    return task


def solve(task: Task | None, objective: str = "steps", max_T: int = 40, budget: float = 30.0
          ) -> tuple[Plan | None, dict]:
    if task is None:
        return None, {"time": 0.0, "reason": "a goal atom can no longer hold"}
    sys.path.insert(0, str(ROOT / "projects" / "z3_smt"))   # imported here so that common/ needs no solver
    import smt_planner
    return smt_planner.plan(task, objective, max_T=max_T, budget=budget)


def ids(task: Task, state) -> set[int]:
    return {task.index[a] for a in state if a in task.index}


def apply(task: Task, state: set[tuple], step) -> set[tuple]:
    """Symbolic successor of a joint step (forall-step semantics: the union of the actions' effects)."""
    out = set(state)
    for a in step:
        out -= {task.atoms[i] for i in a.dele}
        out |= {task.atoms[i] for i in a.add}
    return out


def goal_holds(problem: Problem, state) -> bool:
    return all((atom in state) == positive for positive, atom in problem.goal)


def canonical(state) -> tuple:
    """Hashable, order-independent key of a state."""
    return tuple(sorted(state))
