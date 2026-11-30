"""The 10 rules of the minimal graph model: preconditions (check), effects (apply), the three flags the GNN sees
(accessible, empty, reach), the legal joint steps of a state, and the goal test.

Everything here is a function of (Task, State), so any state can be evaluated: one from a plan, one read back from
the scene after a disturbance, or one in the middle of asynchronous execution (a hand at no node, a two-arm object
in the air).

Where things are. Regions and grasp points of a movable object move with it. `where(n)` is the static node (table
region, free-space point, node of a fixed object) where node n currently is: the place its object stands, or the
place of the hand that holds it. Reach of a node on a movable object is looked up at that place.

Joint steps (lockstep): a two-arm action alone; one single-arm action (the other arm idle); or one action per arm
that is valid in both orders with the same result. An idle arm that grips something is labelled hold (rule 10),
so every joint step has exactly one form.
"""
from __future__ import annotations

from task import ARMS, Act, State, Task, other

SINGLE = ("move", "grasp", "release", "insert", "turn", "letgo", "push")


# ------------------------------------------------------------------------------------------------ geometry
def holder(s: State, x: str) -> str | None:
    for a in ARMS:
        if s.hold[a] == x:
            return a
    return None


def where(T: Task, s: State, n: str | None, _d: int = 0) -> str | None:
    """Static node where node n is now (None: nowhere known, e.g. on a lifted two-arm object)."""
    if n is None or n not in T.dynamic:
        return n
    if _d > len(T.objects) + 2:
        return None
    e = T.owner[n]
    r = s.loc.get(e)
    if r is not None:
        return where(T, s, r, _d + 1)
    a = holder(s, e)
    return where(T, s, s.at[a], _d + 1) if a else None


def carried_by(T: Task, s: State, n: str | None) -> str | None:
    """The arm that carries the object node n is on, directly or through what that object stands in."""
    if n not in T.dynamic:
        return None
    e = T.owner[n]
    for _ in range(len(T.objects) + 1):
        a = holder(s, e)
        if a:
            return a
        r = s.loc.get(e)
        if r is None or r not in T.dynamic:
            return None
        e = T.owner[r]
    return None


def tree(T: Task, s: State, o: str) -> set:
    """o and everything in or on it."""
    out, todo = {o}, [o]
    while todo:
        regs = set(T.regions_of[todo.pop()])
        for x in T.movable:
            if x not in out and s.loc.get(x) in regs:
                out.add(x)
                todo.append(x)
    return out


# ------------------------------------------------------------------------------------------------ flags
def reach(T: Task, s: State, a: str, n: str) -> bool:
    if n not in T.dynamic:
        return n in T.reach[a]
    b = carried_by(T, s, n)
    if b == a or (b is not None and carried_by(T, s, s.at[b]) == a):   # its place depends on a's own hand
        return False
    w = where(T, s, n)
    if w is None:
        return False
    tab = T.reach_on.get(n)
    if tab is not None and w in tab:
        return a in tab[w]
    return w in T.reach[a]


def count(T: Task, s: State, r: str) -> int:
    return sum(1 for x in T.movable if s.loc.get(x) == r)


def empty(T: Task, s: State, r: str) -> bool:
    cap = T.regions[r].capacity
    return cap is None or count(T, s, r) < cap


def steady(T: Task, s: State, e: str, exclude: str | None = None) -> bool:
    """Object e is fixed, held by an arm (other than `exclude`), or stands in something that is."""
    for _ in range(len(T.objects) + 1):
        if T.objects[e].fixed:
            return True
        if any(a != exclude and (s.hold[a] == e or s.hold[a] in T.grasps_of[e]) for a in ARMS):
            return True
        r = s.loc.get(e)
        if r is None or T.owner[r] is None:
            return False
        e = T.owner[r]
    return False


def accessible(T: Task, s: State, r: str, _d: int = 0) -> bool:
    """Region r can be put into / taken from now."""
    reg = T.regions[r]
    if any(s.loc[g] != T.grasps[g].poses[1] for g in T.gated_by[r]):       # a joint that gates it is not open
        return False
    if reg.role == "slot" and any(count(T, s, q) == 0 for q in reg.after):  # an earlier slot is not filled
        return False
    e = reg.owner
    if e is None or T.objects[e].fixed:
        return True
    if T.objects[e].two_arm and s.loc.get(e) is None:                      # a two-arm object in the air
        return False
    if reg.role == "slot" and not steady(T, s, e):                         # a slot on a part nobody holds
        return False
    r2 = s.loc.get(e)
    return True if r2 is None or _d > len(T.objects) else accessible(T, s, r2, _d + 1)   # what it stands in


def blockers(T: Task, s: State, r: str, _d: int = 0) -> list:
    """Why region r is not accessible: the nodes whose change would remove each failing condition of accessible()
    (a gating joint not open, an earlier slot not filled, the region's owner when it is lifted or not held steady,
    the region its owner stands in). Empty exactly when accessible(T, s, r)."""
    reg = T.regions[r]
    out = [g for g in T.gated_by[r] if s.loc[g] != T.grasps[g].poses[1]]
    if reg.role == "slot":
        out += [q for q in reg.after if count(T, s, q) == 0]
    e = reg.owner
    if e is None or T.objects[e].fixed:
        return out
    if T.objects[e].two_arm and s.loc.get(e) is None:
        return out + [e]
    if reg.role == "slot" and not steady(T, s, e):
        out.append(e)
    r2 = s.loc.get(e)
    if r2 is not None and _d <= len(T.objects) and not accessible(T, s, r2, _d + 1):
        out.append(r2)
    return out


def stacked_on(T: Task, s: State, x: str) -> list:
    """Objects that stop x from being grasped (rule 2): what stands on its top regions or on a later part."""
    tops = [q for q in T.regions_of[x] if T.regions[q].role == "top"]
    r = s.loc.get(x)
    tops += list(T.dependents[r]) if r is not None else []
    return [y for y in T.movable if s.loc.get(y) in tops]


def flags(T: Task, s: State) -> dict:
    """The three state-dependent inputs of the graph."""
    return {"accessible": {r: accessible(T, s, r) for r in T.regions},
            "empty": {r: empty(T, s, r) for r in T.regions},
            "reach": {a: [n for n in T.nodes if reach(T, s, a, n)] for a in ARMS}}


# ------------------------------------------------------------------------------------------------ actions
def actions(T: Task) -> list[Act]:
    """Every grounded action that is not statically impossible (wrong type, a static node out of reach)."""
    if getattr(T, "_actions", None) is not None:
        return T._actions
    out = []
    ok = lambda a, n: n in T.dynamic or n in T.reach[a]
    one_arm = [o for o, v in T.objects.items() if v.one_arm]
    for a in ARMS:
        b = other(a)
        out += [Act("move", (a,), None, n) for n in T.nodes if n not in T.pose_of and ok(a, n)]
        out += [Act("grasp", (a,), x) for x in one_arm]
        out += [Act("grasp", (a,), g) for g in T.grasps if ok(a, g)]
        for r, reg in T.regions.items():
            if ok(a, r) and any(T.fits(o, r) for o in one_arm):
                out.append(Act("insert" if reg.role == "slot" else "release", (a,), None, r))
        out += [Act("turn", (a,), g, p) for g in T.articulated for p in T.grasps[g].poses if ok(a, p)]
        if T.grasps:
            out.append(Act("letgo", (a,)))
        if one_arm:
            out += [Act("handover", (a, b), None, h) for h, reg in T.regions.items()
                    if reg.role == "air" and h in T.reach[a] and h in T.reach[b]]
        for x, v in T.objects.items():
            if v.pushable:
                out += [Act("push", (a,), x, r) for r in sorted({t for _, t in T.push_paths})
                        if T.fits(x, r) and ok(a, r)]
    for c, v in T.objects.items():
        if v.two_arm and len(T.grasps_of[c]) >= 2:
            out += [Act("carry", ARMS, c, r) for r in T.regions if T.fits(c, r)]
    T._actions = out
    return out


def check(T: Task, s: State, x: Act) -> str | None:
    """None if action x is allowed in state s, else the reason."""
    why = _pre(T, s, x)
    if why:
        return why
    held = [b for b in ARMS if b not in x.arms and s.hold[b] in T.dynamic]   # other arm grips a grasp point
    if held and x.kind in ("move", "push", "handover"):
        s2 = _effects(T, s, x)
        if any(where(T, s, s.hold[b]) != where(T, s2, s.hold[b]) for b in held):
            return "moves an object while the other arm holds a grasp point on it"
    return None


def _pre(T: Task, s: State, x: Act) -> str | None:
    k, a = x.kind, x.arms[0]
    h = s.hold[a]
    if k == "move":                                                     # rule 1
        if x.target == s.at[a]:
            return "already there"
        if h in T.grasps:
            return "holds a grasp point"
        return None if reach(T, s, a, x.target) else "out of reach"
    if k == "grasp":                                                    # rule 2
        if h is not None:
            return "hand not empty"
        if x.obj in T.grasps:
            g = T.grasps[x.obj]
            if holder(s, x.obj):
                return "already held"
            if s.at[a] != x.obj and not (g.poses and s.at[a] == s.loc[x.obj]):
                return "hand not at the grasp point"
            return "its object is shut in" if _shut_in(T, s, g.owner) else None
        r = s.loc[x.obj]
        if r is None:
            return "not on a region"
        if s.at[a] != r:
            return "hand not at the object"
        if not accessible(T, s, r):
            return "place not accessible"
        if any(count(T, s, q) for q in T.regions_of[x.obj] if T.regions[q].role == "top"):
            return "something is stacked on it"
        if any(count(T, s, q) for q in T.dependents[r]):
            return "a later part is built on it"
        return None
    if k in ("release", "insert"):                                      # rules 3, 4
        r = x.target
        if h is None or h in T.grasps:
            return "holds no object"
        if s.at[a] != r:
            return "hand not at the region"
        if not T.fits(h, r) or carried_by(T, s, r) == a:
            return "does not fit there"
        if not accessible(T, s, r):
            return "region not accessible"
        return None if empty(T, s, r) else "region full"
    if k == "turn":                                                     # rule 5
        g = T.grasps[x.obj]
        if h != x.obj:
            return "does not hold the grasp point"
        if s.loc[x.obj] == x.target:
            return "already at that pose"
        if _shut_in(T, s, g.owner):
            return "its object is shut in"
        if g.joint == "screw" and not steady(T, s, g.owner, exclude=a):
            return "its object is not held"
        return None if reach(T, s, a, x.target) else "pose out of reach"
    if k == "letgo":                                                    # rule 6
        if h not in T.grasps:
            return "holds no grasp point"
        e = T.grasps[h].owner
        return "its object is lifted" if T.objects[e].two_arm and s.loc.get(e) is None else None
    if k == "carry":                                                    # rule 7
        c, r = x.obj, x.target
        if any(s.hold[b] not in T.grasps_of[c] for b in ARMS):
            return "both arms must hold its grasp points"
        if s.loc.get(c) == r:
            return "already there"
        if r in T.dynamic and T.owner[r] in tree(T, s, c):
            return "target is on the object itself"
        if not all(reach(T, s, b, r) for b in ARMS):
            return "target out of reach"
        if not accessible(T, s, r):
            return "target not accessible"
        return None if empty(T, s, r) else "target full"
    if k == "handover":                                                 # rule 8 (reach of the point: actions())
        if h is None or h in T.grasps:
            return "giver holds no object"
        return None if s.hold[x.arms[1]] is None else "receiver's hand not empty"
    if k == "push":                                                     # rule 9
        o, r = x.obj, x.target
        f = s.loc.get(o)
        if h is not None:
            return "hand not empty"
        if f is None or (f, r) not in T.push_paths:
            return "no push path"
        if s.at[a] != f:
            return "hand not at the object"
        if any(s.hold[b] in T.grasps_of[o] for b in ARMS):
            return "object is held"
        if not reach(T, s, a, r):
            return "target out of reach"
        if not (accessible(T, s, f) and accessible(T, s, r)):
            return "not accessible"
        return None if empty(T, s, r) else "target full"
    return f"unknown action {k}"


def _shut_in(T: Task, s: State, e: str) -> bool:
    """Movable object e stands in a region that is not accessible now (so its grasp points cannot be used)."""
    r = s.loc.get(e)
    return not T.objects[e].fixed and r is not None and not accessible(T, s, r)


def _effects(T: Task, s: State, x: Act) -> State:
    s = s.copy()
    k, a = x.kind, x.arms[0]
    if k == "move":
        s.at[a] = x.target
    elif k == "grasp":
        s.hold[a] = x.obj
        if x.obj in T.objects:
            s.loc[x.obj] = None
    elif k in ("release", "insert"):
        s.loc[s.hold[a]] = x.target
        s.hold[a] = None
    elif k == "turn":
        s.loc[x.obj] = x.target
        s.at[a] = x.target
    elif k == "letgo":
        s.hold[a] = None
    elif k == "carry":
        s.loc[x.obj] = x.target
    elif k == "handover":
        b = x.arms[1]
        s.hold[b], s.hold[a] = s.hold[a], None
        s.at[a] = s.at[b] = x.target
    elif k == "push":
        s.loc[x.obj] = x.target
        s.at[a] = x.target
    return s


def apply(T: Task, s: State, x: Act) -> State:
    """State after action x. A hand that was at a node of an object that x moved away is then at no node."""
    s2 = _effects(T, s, x)
    for b in ARMS:
        n = s.at[b]
        if b not in x.arms and n in T.dynamic and where(T, s, n) != where(T, s2, n):
            s2.at[b] = None
    return s2


# ------------------------------------------------------------------------------------------------ joint steps
def complete(s: State, acts) -> frozenset:
    """The joint step of these actions: an arm without an action that grips something gets hold (rule 10)."""
    busy = {a for x in acts for a in x.arms}
    return frozenset(list(acts) + [Act("hold", (a,)) for a in ARMS if a not in busy and s.hold[a] is not None])


def legal(T: Task, s: State) -> list[frozenset]:
    ok = [x for x in actions(T) if check(T, s, x) is None]
    single = {a: [x for x in ok if x.arms == (a,)] for a in ARMS}
    out = [complete(s, [x]) for x in ok]
    L, R = ARMS
    after = {x: apply(T, s, x) for x in single[L] + single[R]}
    for x in single[L]:
        for y in single[R]:
            if check(T, after[x], y) is None and check(T, after[y], x) is None \
                    and apply(T, after[x], y) == apply(T, after[y], x):
                out.append(frozenset([x, y]))
    return out


def legal_one(T: Task, s: State, a: str) -> list[frozenset]:
    """Choices of arm a alone (the other arm is busy and its action is already applied in s): each single-arm
    action of a, or waiting."""
    return [complete(s, [x]) for x in actions(T) if x.arms == (a,) and check(T, s, x) is None] + [complete(s, [])]


def apply_step(T: Task, s: State, step) -> State:
    for x in sorted((x for x in step if x.kind != "hold"), key=str):
        s = apply(T, s, x)
    return s


def goal_holds(T: Task, s: State) -> bool:
    return all(s.loc.get(x) == r for x, r in T.goal.items())


# ------------------------------------------------------------------------------------------------ validity
def validate(T: Task, s: State) -> list[str]:
    """Problems that make s not a state of this task (empty list: fine)."""
    bad = []
    for x in T.movable:
        r, a = s.loc.get(x), holder(s, x)
        if r is not None and r not in T.regions:
            bad.append(f"{x} at unknown region {r}")
        if a and r is not None:
            bad.append(f"{x} is held and at {r}")
        if r is None and not a and not T.objects[x].two_arm:
            bad.append(f"{x} is nowhere")
        if r is not None and T.owner[r] in tree(T, s, x):
            bad.append(f"{x} is inside itself")
    for g in T.articulated:
        if s.loc.get(g) not in T.grasps[g].poses:
            bad.append(f"{g} at no pose")
    for a in ARMS:
        h, n = s.hold[a], s.at[a]
        if h is not None and h not in T.grasps and not (h in T.objects and T.objects[h].one_arm):
            bad.append(f"{a} holds {h}")
        if n is not None and n not in T.nodes:
            bad.append(f"{a} at unknown node {n}")
        if n in T.dynamic and carried_by(T, s, n) == a:
            bad.append(f"{a} is at a node of what it carries")
    if all(carried_by(T, s, s.at[a]) == other(a) for a in ARMS):
        bad.append("each hand is at a node of what the other carries")
    if s.hold[ARMS[0]] is not None and s.hold[ARMS[0]] == s.hold[ARMS[1]]:
        bad.append("both arms hold the same thing")
    for r, reg in T.regions.items():
        if reg.capacity is not None and count(T, s, r) > reg.capacity:
            bad.append(f"{r} over capacity")
    return bad
