"""Cross-check a minimal-model plan against the old PDDL domain (projects/common/domain.pddl).

Each action is translated to the PDDL action that does the same thing, using the state the plan has reached; the
joint plan is then validated by joint.validate (lifted re-application of the PDDL schemas, both orders per step).
Actions with no PDDL counterpart (closing a drawer by hand, taking an item out of a container) and validation
errors show where the plan relies on a rule the minimal model dropped.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "projects" / "common"))

import problem as P                    # noqa: E402  (common: domain + grounding)
from joint import validate             # noqa: E402

from model import Act, Model, apply_act  # noqa: E402


def s_loc_up(s, x: Act) -> bool:
    return s.loc[x.obj] == f"up@{x.target}"


def to_pddl(M: Model, s, x: Act) -> str | None:
    a = x.arms[0]
    node = lambda n: next((art.handle for art in M.articulated.values() if art.open_node == n), n)
    if x.kind == "move":
        return f"(move-to {a} {node(s.ee[a])} {x.target})"
    if x.kind == "joint":
        art = M.articulated[x.obj]
        return f"(pull-open {a} {x.obj} {art.inside})" if x.target == "open" else None
    if x.kind == "grasp":
        o = x.obj
        if o in M.items:
            p = s.loc[o]
            kind = M.places[p].kind
            if kind == "tray":
                return f"(grasp-from {a} {o} {p} {s.ee[a]})"
            if kind == "container":
                return None
            return f"(grasp {a} {o} {p})"
        return f"(grasp-handle {a} {o} {node(s.ee[a])})"
    if x.kind == "release":
        o, p = s.hold[a], x.target
        kind = M.places[p].kind
        if kind == "tray":
            return f"(release-into {a} {o} {p} {s.ee[a]})"
        if kind == "container":
            return f"(release-into-container {a} {o} {p} {s.ee[a]})"
        if kind == "site":
            return f"(insert {a} {o} {p})"
        return f"(release {a} {o} {p})"
    if x.kind == "letgo":
        h = s.hold[a]
        if h in M.bimanual:
            return f"(release-tray-handle {a} {h})"
        art = M.articulated[h]
        return f"(release-handle-closing {a} {h} {art.inside})" if art.spring else f"(release-handle {a} {h})"
    if x.kind == "carry":
        L, R = M.arms
        if x.target == "up":
            return f"(lift {L} {R} {x.obj})"
        if s_loc_up(s, x):                       # lowered onto the spot it was lifted from
            return f"(lower {L} {R} {x.obj})"
        return None                              # carried to another spot: several PDDL steps, see to_pddl_steps
    if x.kind == "handover":
        return f"(handover {a} {M.other(a)} {s.hold[a]} {x.target})"
    if x.kind == "push":
        return f"(push {a} {x.obj} {s.loc[x.obj]} {x.target})"
    return None


def to_pddl_steps(M: Model, s, step) -> list[list[str]] | None:
    """PDDL joint steps for one minimal-model joint step (None: one of its actions has no PDDL counterpart).
    Usually one step. A carry to another spot is one action here (the object is set down at the target) and up to
    three PDDL steps: lift (if it stands), carry, lower."""
    carry = next((x for x in step if x.kind == "carry" and x.target != "up" and not s_loc_up(s, x)), None)
    if carry is not None:
        L, R = M.arms
        cur = s.loc[carry.obj]
        frm = cur[3:] if cur.startswith("up@") else cur
        out = [] if cur.startswith("up@") else [[f"(lift {L} {R} {carry.obj})"]]
        return out + [[f"(carry {L} {R} {carry.obj} {frm} {carry.target})"], [f"(lower {L} {R} {carry.obj})"]]
    names = [to_pddl(M, s, x) for x in step]
    return None if None in names else [names]


def pddl_check(problem_path: str | Path, M: Model, plan: list[list[Act]]) -> list[str]:
    """Errors of the translated plan in the old PDDL model (empty: the plan is also valid there)."""
    problem = P.parse_problem(Path(problem_path).read_text())
    task = P.make_task(problem, P.fluents(problem))
    by_name = {a.name: a for a in task.actions}
    s, steps, errors = M.init, [], []
    for t, step in enumerate(plan):
        rows = to_pddl_steps(M, s, step)
        if rows is None:
            errors += [f"step {t}: {x} has no PDDL counterpart" for x in step if to_pddl(M, s, x) is None]
            rows = []
        for names in rows:
            out = []
            for name in names:
                if name not in by_name:
                    errors.append(f"step {t}: {name} is not a ground action of the PDDL task")
                else:
                    out.append(by_name[name])
            steps.append(out)
        for x in step:
            s = apply_act(M, s, x)
    if errors:
        return errors
    return validate(task, steps)
