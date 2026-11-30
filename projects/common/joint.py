"""Joint actions A_t = (a_left, a_right) over a grounded Task, and everything both planners share.

A plan is a list of steps; each step is the list of distinct ground actions run in it (a bimanual action takes both
slots, so a step has at most one action per arm). Two actions on different arms may share a step only if they do not
interfere: neither deletes what the other needs or adds, and neither adds what the other needs false. Then every
order of the two gives the same state, which is the union of their effects (forall-step semantics).
"""
from __future__ import annotations

from collections import defaultdict

from pddl_ground import Action, Task

SILO = {
    "move-to": "σ1", "grasp": "σ3", "release": "σ3", "release-into": "σ3", "grasp-from": "σ3",
    "grasp-handle": "σ3", "release-handle": "σ3", "release-tray-handle": "σ3", "release-handle-closing": "σ3",
    "lift": "σ4", "lower": "σ4", "carry": "σ4", "carry-onto": "σ4", "stack": "σ3", "handover": "σ5", "insert": "σ7", "pull-open": "σ8", "push": "σ9",
}

Plan = list[list[Action]]


def _conflict(a: Action, b: Action) -> bool:
    return bool(a.dele & b.pre or a.add & b.pre_neg or a.dele & b.add or a.add & b.dele)


def interference(task: Task) -> list[tuple[int, int]]:
    """Index pairs (i, j), i < j, of actions on disjoint arms that may not share a step."""
    roles = defaultdict(list)  # atom -> actions that need, need false, add or delete it
    for k, a in enumerate(task.actions):
        for atom in a.pre | a.pre_neg | a.add | a.dele:
            roles[atom].append(k)
    pairs = set()
    for ks in roles.values():
        for i in ks:
            for j in ks:
                a, b = task.actions[i], task.actions[j]
                if i < j and not set(a.arms) & set(b.arms) and (_conflict(a, b) or _conflict(b, a)):
                    pairs.add((i, j))
    return sorted(pairs)


def step_cost(step: list[Action]) -> tuple[int, int]:
    """(duration, energy): a lockstep step lasts as long as its longest action."""
    return max((a.cost for a in step), default=0), sum(a.cost for a in step)


def plan_cost(plan: Plan) -> dict[str, int]:
    costs = [step_cost(s) for s in plan]
    return {"steps": len(plan), "duration": sum(d for d, _ in costs), "energy": sum(e for _, e in costs)}


# ------------------------------------------------------------------------------------- independent (lifted) check
def _lifted_apply(task: Task, state: set[tuple], action: Action) -> set[tuple]:
    """Apply `action` by re-instantiating its schema from the parsed domain, not from the grounded model."""
    s = task.domain.schemas[action.schema]
    sub = dict(zip((v for v, _ in s.params), action.args))
    bind = lambda atom: tuple([atom[0]] + [sub.get(t, t) for t in atom[1:]])
    for positive, atom in s.pre:
        g = bind(atom)
        holds = g[1] == g[2] if g[0] == "=" else g in state
        if holds != positive:
            raise ValueError(f"{action.name}: precondition {'' if positive else 'not '}{g} fails")
    add = {bind(a) for a in s.add}
    return (state - ({bind(d) for d in s.dele} - add)) | add


def validate(task: Task, plan: Plan) -> list[str]:
    """Replay the plan on the full state; each step in every order of its actions. Returns a list of errors."""
    state = set(task.problem.init)
    errors = []
    for t, step in enumerate(plan):
        arms = [arm for a in step for arm in a.arms]
        if len(arms) != len(set(arms)):
            errors.append(f"step {t}: an arm is used twice")
        orders = [step] if len(step) < 2 else [step, step[::-1]]
        results = []
        for order in orders:
            s = set(state)
            try:
                for a in order:
                    s = _lifted_apply(task, s, a)
                results.append(s)
            except ValueError as e:
                errors.append(f"step {t}: {e}")
        if len(results) == 2 and results[0] != results[1]:
            errors.append(f"step {t}: the two orders of the step end in different states")
        if not results:
            return errors
        state = results[0]
    for positive, atom in task.problem.goal:
        if (atom in state) != positive:
            errors.append(f"goal {'' if positive else 'not '}{atom} does not hold at the end")
    return errors


# ------------------------------------------------------------------------------------------------------- output
def _grips(task: Task, state: frozenset[int], arm: str) -> str | None:
    for i in state:
        atom = task.atoms[i]
        if atom[0] == "gripping" and atom[1] == arm:
            return atom[2]
    return None


def table(task: Task, plan: Plan) -> list[dict]:
    """Per step: what each arm does, with silo labels (σ2 for two moves in one step, σ6 for an idle arm that grips)."""
    state = set(task.init)
    rows = []
    for step in plan:
        row = {}
        moves = [a for a in step if a.schema == "move-to"]
        for arm in task.arms:
            a = next((a for a in step if arm in a.arms), None)
            if a is None:
                body = _grips(task, frozenset(state), arm)
                row[arm] = f"σ6 hold {body}" if body else "-"
            else:
                silo = "σ2" if len(moves) == 2 and a in moves else SILO.get(a.schema, "?")
                row[arm] = f"{silo} {a.name}"
        rows.append(row)
        for a in step:
            state = (state - a.dele) | a.add
    return rows


def format_plan(task: Task, plan: Plan) -> str:
    rows = table(task, plan)
    width = max([len(r[arm]) for r in rows for arm in task.arms] + [10])
    head = f"{'t':>3}  " + "  ".join(f"{arm:<{width}}" for arm in task.arms) + "  dur  energy"
    lines = [head, "-" * len(head)]
    for t, (row, step) in enumerate(zip(rows, plan)):
        d, e = step_cost(step)
        cells = []
        for arm in task.arms:
            a = next((a for a in step if arm in a.arms), None)
            # a bimanual action is printed once, under its first arm column
            first = a is not None and next(x for x in task.arms if x in a.arms) == arm
            cells.append("  <both>" if a is not None and len(a.arms) > 1 and not first else row[arm])
        lines.append(f"{t:>3}  " + "  ".join(f"{c:<{width}}" for c in cells) + f"  {d:>3}  {e:>6}")
    return "\n".join(lines)


def to_plan_file(plan: Plan) -> str:
    """Sequential PDDL plan (one action per line, a step's actions in arm order), readable by VAL."""
    lines = []
    for t, step in enumerate(plan):
        lines.append(f"; step {t}")
        lines += [a.name for a in step]
    return "\n".join(lines) + "\n"
