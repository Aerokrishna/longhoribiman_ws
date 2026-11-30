"""Random symbolic perturbations of a state: what a person or a failed skill can do to the scene.

    move     an object standing somewhere is put somewhere else (another surface, into / out of a container, a part
             taken out of its slot, rarely a part put into a wrong slot); what is in it goes along
    drop     a held object falls onto a table surface
    joint    a joint is flipped (open <-> closed); a hand that held its grasp point loses it
    slip     a hand loses the grasp point or object it holds (an object then drops onto a table surface)
    knock    a hand is knocked off its node (it is then at no node)
    block    an object is put into the empty goal region of another object whose goal is not met (room must be made)
    cover    an object is put onto the empty top region of an object standing on a table surface (it must be cleared)

A covered object is never moved into a region gated by a joint: that chained blocking is a held-out test type.

perturb() returns a valid state of the task (rules.validate) that differs from the input, or None.
"""
from __future__ import annotations

import rules as R
from task import ARMS, State, Task

KINDS = ("move", "move", "move", "drop", "joint", "slip", "knock", "block", "cover")


def _settle(T: Task, old: State, s: State) -> State | None:
    """Hands at nodes that moved away are at no node; None if the result is not a valid state."""
    for a in ARMS:
        n = s.at[a]
        if n in T.dynamic and R.where(T, old, n) != R.where(T, s, n):
            s.at[a] = None
    return None if R.validate(T, s) or s == old else s


def _surfaces(T: Task, s: State, x: str) -> list:
    return [r for r, reg in T.regions.items() if reg.owner is None and reg.role == "surface" and T.fits(x, r)
            and R.empty(T, s, r)]


def perturb(T: Task, s: State, rng, kind: str | None = None) -> State | None:
    kind = kind or rng.choice(KINDS)
    q = s.copy()
    if kind == "move":
        xs = [x for x in T.movable if s.loc.get(x) is not None]
        if not xs:
            return None
        x = rng.choice(sorted(xs))
        inside = R.tree(T, s, x)
        wrong = rng.random() < 0.1                              # a part into a slot that is not its own
        covered = bool(R.stacked_on(T, s, x))
        opts = [r for r, reg in T.regions.items() if r != s.loc[x] and reg.role not in ("air", "pose")
                and reg.owner not in inside and R.empty(T, s, r)
                and (T.fits(x, r) or (wrong and reg.role == "slot" and T.objects[x].one_arm))
                and not (covered and T.gated_by[r])]
        if not opts:
            return None
        q.loc[x] = rng.choice(sorted(opts))
        for a in ARMS:                                          # hands on its grasp points lose them
            if s.hold[a] in T.grasps and T.grasps[s.hold[a]].owner in inside:
                q.hold[a] = None
    elif kind in ("drop", "slip"):
        arms = [a for a in ARMS if s.hold[a] is not None and (kind == "slip" or s.hold[a] in T.objects)]
        if not arms:
            return None
        a = rng.choice(arms)
        h = s.hold[a]
        q.hold[a] = None
        if h in T.objects:
            opts = _surfaces(T, s, h)
            if not opts:
                return None
            q.loc[h] = rng.choice(sorted(opts))
    elif kind == "joint":
        if not T.articulated:
            return None
        g = rng.choice(sorted(T.articulated))
        p = T.grasps[g].poses
        q.loc[g] = p[1] if s.loc[g] == p[0] else p[0]
        for a in ARMS:
            if s.hold[a] == g:
                q.hold[a] = None
    elif kind in ("block", "cover"):
        free = [y for y in T.movable if T.objects[y].one_arm and s.loc.get(y) is not None]
        if kind == "block":
            targets = sorted({r for x, r in T.goal.items() if x in T.movable and s.loc.get(x) != r
                              and r in T.regions and T.regions[r].role not in ("air", "pose") and R.empty(T, s, r)})
        else:
            targets = sorted(q for x in T.movable if s.loc.get(x) is not None and T.owner[s.loc[x]] is None
                             for q in T.regions_of[x] if T.regions[q].role == "top" and R.empty(T, s, q))
        pairs = [(y, r) for r in targets for y in free if T.fits(y, r) and s.loc[y] != r
                 and T.owner[r] not in R.tree(T, s, y) and (T.owner[r] is None or y not in R.tree(T, s, T.owner[r]))]
        if not pairs:
            return None
        y, r = rng.choice(sorted(pairs))
        q.loc[y] = r
        for a in ARMS:                                          # hands on its grasp points lose them
            if s.hold[a] in T.grasps and T.grasps[s.hold[a]].owner in R.tree(T, s, y):
                q.hold[a] = None
    elif kind == "knock":
        arms = [a for a in ARMS if s.at[a] is not None]
        if not arms:
            return None
        q.at[rng.choice(arms)] = None
    return _settle(T, s, q)
