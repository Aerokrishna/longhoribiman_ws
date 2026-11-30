"""Minimal silo model (plan_alphabi.md, stage 1) and a converter from the alphabi PDDL problems.

State, one multi-valued variable per object or arm (no Boolean atom per (predicate, arguments)):
    loc(o)   where a movable object is: a place, "hand" (held by one arm), or for a two-handed object a spot or
             "up@<spot>" (lifted above it)
    hold(a)  what arm a grips: an object or None
    ee(a)    the node the hand is at
    q(d)     joint state of an articulated object: "closed" / "open"

Kinds of object (physical properties, the same in every scene):
    item         graspable with one hand, carried by the hand that holds it (a container is an item that is also a
                 place and is not graspable; a heavy item is not graspable; both can be pushed)
    bimanual     needs both hands to move (a tray, a box); it stands at a spot, and its handles and openings are
                 where that spot puts them; one hand on it anchors that arm; both hands lift it, lower it, or carry
                 it to another spot (the hands and its contents come along)
    articulated  moves along a joint when its handle is held and moved (a drawer); `spring`: shuts when let go

Places: a surface (capacity 1), a drawer interior (capacity 1, open only), a tray (any number, while the tray is
down), a container (any number, reached at the container's current region), an insertion site (capacity 1).

Feasibility: `reach[a]` (the nodes arm a reaches), `push_paths`, `handover_nodes`. Until scene graphs and IK exist,
they come from the problem's static facts; the planner only sees them as data.

Actions (lifted: the current state already says where things are, so no "from" arguments):
    move(a, n)            σ1   hand to node n; a held item comes along
    joint(a, d, s)        σ1   move a held handle so d becomes s (open / closed); replaces pull-open (σ8)
    grasp(a, o)           σ3   take an item, or grip a handle of a tray / drawer
    release(a, p)         σ3   put the held item in / on place p (σ7 when p is an insertion site)
    letgo(a)              σ3   open the hand on a tray / drawer handle
    carry(o, s)           σ4   both hands move a two-handed object: s = "up" (lift where it stands) or a spot
                               (lower onto it, or carry it there); lift, lower and transfer are targets
    handover(g, n)        σ5   give the held item to the other hand at node n
    push(a, o, to)        σ9   push o to region `to` along a push path
σ2 (two moves in one step) and σ6 (a hand gripping a body while the other acts) are labels of plans, not actions.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "projects" / "common"))

from pddl_ground import Problem, parse_problem  # noqa: E402

COST = {"move": 2, "joint": 2, "grasp": 1, "release": 1, "letgo": 1, "carry": 2, "handover": 3, "push": 3,
        "insert": 2}   # same durations [0.5 s] as the PDDL domain


@dataclass
class Place:
    name: str
    kind: str                     # surface | drawer | tray | container | site
    capacity: int | None          # None: any number
    access: tuple[str, ...] = ()  # nodes a hand must be at (container: its current region instead)
    owner: str | None = None      # tray / container / drawer this place belongs to
    retrievable: bool = True      # items can be taken back out (False: a deep bin)


@dataclass
class Spot:
    """Where a two-handed object can stand, and where its parts are when it stands there."""
    name: str
    access: tuple[str, ...]        # hand nodes for putting items in / taking them out (its openings)
    handles: dict[str, str]        # arm -> hand node of that arm's handle


@dataclass
class Articulated:
    name: str
    handle: str
    open_node: str
    inside: str | None
    spring: bool


@dataclass
class State:
    loc: dict[str, str]
    hold: dict[str, str | None]
    ee: dict[str, str]
    q: dict[str, str]

    def copy(self) -> "State":
        return State(dict(self.loc), dict(self.hold), dict(self.ee), dict(self.q))


@dataclass
class Model:
    name: str
    arms: tuple[str, str]
    nodes: list[str]
    reach: dict[str, set[str]]
    items: list[str]                       # graspable
    pushable: list[str]                    # items that can be pushed (every non-bimanual movable object)
    containers: list[str]
    bimanual: dict[str, dict[str, Spot]]   # two-handed object (tray, box) -> its spots
    articulated: dict[str, Articulated]
    places: dict[str, Place]
    handover_nodes: list[str]
    push_paths: set[tuple[str, str]]
    init: State
    goal_loc: dict[str, str]
    goal_q: dict[str, str]
    movable: list[str] = field(default_factory=list)

    def other(self, a: str) -> str:
        return self.arms[1] if a == self.arms[0] else self.arms[0]

    def loc_domain(self, o: str) -> list[str]:
        """Values loc(o) can take (a two-handed object: a spot, or "up@<spot>" = lifted above it)."""
        if o in self.bimanual:
            spots = list(self.bimanual[o])
            return spots + [f"up@{x}" for x in spots]
        surfaces = [p for p, pl in self.places.items() if pl.kind == "surface"]
        if o not in self.items:                    # heavy item, container: only pushed between surfaces
            return surfaces
        return [p for p, pl in self.places.items() if pl.owner != o] + ["hand"]

    def spots(self) -> list[str]:
        return [x for sp in self.bimanual.values() for x in sp]

    def size(self) -> dict:
        return {"objects": len(self.movable), "places": len(self.places), "nodes": len(self.nodes),
                "state_variables": len(self.movable) + 2 * len(self.arms) + len(self.articulated)}


def convert(problem: Problem, keep_retrievable: bool = False) -> Model:
    """Minimal model of an alphabi PDDL problem. With `keep_retrievable`, trays without (retrievable t) and every
    container are deep bins (items cannot be taken back out), as in the PDDL domain; by default that rule is dropped."""
    init = set(problem.init)
    typed = {}
    for o, t in problem.objects:
        typed.setdefault(t, []).append(o)
    arms = tuple(typed["arm"])
    assert len(arms) == 2
    regions = list(typed.get("region", []))
    facts = lambda pred: [a[1:] for a in init if a[0] == pred]
    heavy = {o for (o,) in facts("heavy")}
    containers = sorted(o for (o,) in facts("container"))
    trays = list(typed.get("tray", []))
    drawers = list(typed.get("drawer", []))
    items_all = list(typed.get("item", []))

    articulated = {}
    for d in drawers:
        handle = next(r for b, r in facts("handle-of") if b == d)
        inside = next((r for b, r in facts("opens") if b == d), None)
        articulated[d] = Articulated(d, handle, f"{d}@open", inside, ("self-closing", d) in init)
    reach0 = {a: {r for b, r in facts("reachable") if b == a} for a in arms}
    bimanual: dict[str, dict[str, Spot]] = {}
    stands = {t: s for t, s in facts("stands")}
    table_spots = sorted(r for (r,) in facts("table-spot"))
    tray_at = {t: r for t, r in facts("tray-at")}
    for t in trays:
        spots = sorted(x for b, x in facts("spot") if b == t)
        if t in tray_at:                # PDDL domain task with table spots (env1): the tray stands at one of them; its
                                        # openings and handles are parts of the tray, the same nodes at every spot
            unsupported = [r for r, *_ in facts("rests-on")]
            if unsupported:
                raise ValueError(f"spots on supports {unsupported} (rests-on) are not in the minimal model yet")
            hs = sorted(r for b, r in facts("handle-of") if b == t)
            access = tuple(sorted(r for b, r in facts("opening-of") if b == t))
            handles = {a: r for a in arms for r in reversed(hs) if r in reach0[a]}
            bimanual[t] = {x: Spot(x, access, handles) for x in sorted(set(table_spots) | {tray_at[t]})}
            stands[t] = tray_at[t]
        elif spots:                     # generated v1 task: spots with their own openings and handles
            bimanual[t] = {x: Spot(x, tuple(sorted(r for y, r in facts("spot-opening") if y == x)),
                                   {a: r for y, a, r in facts("spot-handle") if y == x}) for x in spots}
        else:                           # PDDL domain task: one spot, the tray's openings and handles
            hs = sorted(r for b, r in facts("handle-of") if b == t)
            home = f"{t}@home"
            bimanual[t] = {home: Spot(home, tuple(sorted(r for b, r in facts("opening-of") if b == t)),
                                      {a: r for a in arms for r in reversed(hs) if r in reach0[a]})}   # none: a fixed bin
            stands[t] = home

    places: dict[str, Place] = {}
    drawer_in = {a.inside: d for d, a in articulated.items() if a.inside}
    sites = {r for (r,) in facts("insertion-site")}
    for (r,) in sorted(facts("placeable")):
        if r in drawer_in:
            places[r] = Place(r, "drawer", 1, (r,), drawer_in[r])
        else:
            places[r] = Place(r, "surface", 1, (r,))
    for r in sorted(sites):
        places[r] = Place(r, "site", 1, (r,))
    for t in trays:
        if any(sp.access for sp in bimanual[t].values()):
            places[t] = Place(t, "tray", None, (), t, not keep_retrievable or ("retrievable", t) in init)
    for c in containers:
        places[c] = Place(c, "container", None, (), c, not keep_retrievable)

    reach = {a: {r for b, r in facts("reachable") if b == a} for a in arms}
    nodes = list(regions)
    for d, art in articulated.items():
        nodes.append(art.open_node)
        for a in arms:
            if art.handle in reach[a]:
                reach[a].add(art.open_node)

    items = [o for o in items_all if o not in heavy and o not in containers]
    movable = items_all + trays
    loc, hold, ee, q = {}, {a: None for a in arms}, {}, {}
    for a in init:
        if a[0] == "at":
            loc[a[1]] = a[2]
        elif a[0] == "in":
            loc[a[1]] = a[2]
        elif a[0] == "holding":
            loc[a[2]] = "hand"
            hold[a[1]] = a[2]
        elif a[0] == "gripping":
            hold[a[1]] = a[2]
        elif a[0] == "hand-at":
            ee[a[1]] = a[2]
    for t in trays:
        loc[t] = f"up@{stands[t]}" if ("lifted", t) in init else stands[t]
    for d in drawers:
        q[d] = "closed" if ("closed", d) in init else "open"

    goal_loc, goal_q = {}, {}
    for positive, g in sorted(problem.goal, key=lambda pg: not pg[0]):     # positive goals first
        if not positive:
            if g[0] == "lifted" and g[1] in goal_loc and not goal_loc[g[1]].startswith("up@"):
                continue                # (not (lifted t)) with t's goal spot already given: set down there
            if g[0] == "lifted":
                goal_loc[g[1]] = stands[g[1]]
                continue
            raise ValueError(f"negative goal {g} not supported")
        if g[0] == "tray-at":
            goal_loc[g[1]] = g[2]
        elif g[0] in ("at", "in"):
            goal_loc[g[1]] = g[2]
        elif g[0] == "lifted":
            goal_loc[g[1]] = f"up@{stands[g[1]]}"
        elif g[0] == "stands":
            goal_loc[g[1]] = g[2]
        elif g[0] == "closed":
            goal_q[g[1]] = "closed"
        else:
            raise ValueError(f"goal {g} not supported")

    return Model(problem.name, arms, nodes, reach, items, items_all, containers, bimanual, articulated, places,
                 sorted(r for (r,) in facts("handover-point")), set(facts("push-path")),
                 State(loc, hold, ee, q), goal_loc, goal_q, movable)


def load(path: str | Path, keep_retrievable: bool = False) -> Model:
    return convert(parse_problem(Path(path).read_text()), keep_retrievable)


# ------------------------------------------------------------------------------------------- reference semantics
@dataclass(frozen=True)
class Act:
    kind: str                 # move joint grasp release letgo carry handover push
    arms: tuple[str, ...]
    obj: str | None = None
    target: str | None = None

    def __str__(self) -> str:
        args = [x for x in (*self.arms, self.obj, self.target) if x is not None]
        return f"{self.kind}({', '.join(args)})"

    def silo(self, m: Model) -> str:
        if self.kind == "release" and m.places[self.target].kind == "site":
            return "σ7"
        return {"move": "σ1", "joint": "σ1", "grasp": "σ3", "release": "σ3", "letgo": "σ3", "carry": "σ4",
                "handover": "σ5", "push": "σ9"}[self.kind]

    def cost(self, m: Model) -> int:
        return COST["insert" if self.silo(m) == "σ7" else self.kind]


def occupants(m: Model, s: State, p: str) -> int:
    return sum(1 for o, v in s.loc.items() if v == p)


def accessible(m: Model, s: State, p: str, a: str) -> str | None:
    """None if arm a, where it is now, can put into / take from place p; else the reason."""
    pl = m.places[p]
    if pl.kind == "container":
        return None if s.ee[a] == s.loc[pl.owner] else "hand not at the container"
    if pl.kind == "tray":
        x = s.loc[pl.owner]
        if x.startswith("up@"):
            return "tray lifted"
        return None if s.ee[a] in m.bimanual[pl.owner][x].access else "hand not at an opening"
    if s.ee[a] not in pl.access:
        return "hand not at the place"
    if pl.kind == "drawer" and s.q[pl.owner] != "open":
        return "drawer closed"
    return None


def check_act(m: Model, s: State, x: Act) -> str | None:
    """None if x is applicable in s, else the reason (the model's preconditions, written once for every scene)."""
    a = x.arms[0]
    h = s.hold.get(a)
    if x.kind == "move":
        if x.target not in m.reach[a]:
            return "not reachable"
        if h is not None and h not in m.items:
            return "hand anchored to a body"
        if s.ee[a] == x.target:
            return "already there"
    elif x.kind == "joint":
        art = m.articulated[x.obj]
        if h != x.obj:
            return "not holding the handle"
        if s.q[x.obj] == x.target:
            return "joint already there"
    elif x.kind == "grasp":
        if h is not None:
            return "hand not empty"
        o = x.obj
        if o in m.items:
            p = s.loc[o]
            if p == "hand":
                return "item already held"
            if not m.places[p].retrievable:
                return "deep bin: cannot take items out"
            return accessible(m, s, p, a)
        if o in m.bimanual:
            x = s.loc[o]
            if x.startswith("up@"):
                return "lifted"
            return None if s.ee[a] == m.bimanual[o][x].handles.get(a) else "hand not at its handle"
        if o in m.articulated:
            return None if s.ee[a] == m.articulated[o].handle else "hand not at the handle"
        return "not graspable"
    elif x.kind == "release":
        if h is None or h not in m.items:
            return "no item in hand"
        if m.places[x.target].owner == h:
            return "into itself"
        r = accessible(m, s, x.target, a)
        if r:
            return r
        cap = m.places[x.target].capacity
        if cap is not None and occupants(m, s, x.target) >= cap:
            return "place full"
    elif x.kind == "letgo":
        if h is None or h in m.items:
            return "no handle in hand"
        if h in m.bimanual and s.loc[h].startswith("up@"):
            return "two-handed object in the air"
    elif x.kind == "carry":
        if not all(s.hold[b] == x.obj for b in m.arms):
            return "both hands must hold it"
        cur = s.loc[x.obj]
        if x.target == "up":
            if cur.startswith("up@"):
                return "already up"
        else:
            if cur == x.target:
                return "already there"
            if any(s.loc.get(o) in (x.target, f"up@{x.target}") for o in m.bimanual if o != x.obj):
                return "spot taken"
    elif x.kind == "handover":
        r = m.other(a)
        if h is None or h not in m.items:
            return "giver holds no item"
        if s.hold[r] is not None:
            return "receiver not empty"
        if x.target not in m.handover_nodes or s.ee[a] != x.target or s.ee[r] != x.target:
            return "hands not at the handover point"
    elif x.kind == "push":
        if h is not None:
            return "hand not empty"
        frm = s.loc.get(x.obj)
        if (frm, x.target) not in m.push_paths:
            return "no push path"
        if s.ee[a] != frm:
            return "hand not at the object"
        if x.target not in m.reach[a]:
            return "target not reachable"
        if occupants(m, s, x.target) >= 1:
            return "target occupied"
    return None


def apply_act(m: Model, s: State, x: Act) -> State:
    s = s.copy()
    a = x.arms[0]
    if x.kind == "move":
        s.ee[a] = x.target
    elif x.kind == "joint":
        s.q[x.obj] = x.target
        art = m.articulated[x.obj]
        s.ee[a] = art.open_node if x.target == "open" else art.handle
    elif x.kind == "grasp":
        s.hold[a] = x.obj
        if x.obj in m.items:
            s.loc[x.obj] = "hand"
    elif x.kind == "release":
        s.loc[s.hold[a]] = x.target
        s.hold[a] = None
    elif x.kind == "letgo":
        h = s.hold[a]
        s.hold[a] = None
        if h in m.articulated and m.articulated[h].spring:
            s.q[h] = "closed"
    elif x.kind == "carry":
        if x.target == "up":
            s.loc[x.obj] = f"up@{s.loc[x.obj]}"
        else:
            s.loc[x.obj] = x.target
            for b, n in m.bimanual[x.obj][x.target].handles.items():
                s.ee[b] = n
    elif x.kind == "handover":
        s.hold[m.other(a)], s.hold[a] = s.hold[a], None
    elif x.kind == "push":
        s.loc[x.obj] = x.target
        s.ee[a] = x.target
    return s


def goal_holds(m: Model, s: State) -> bool:
    return all(s.loc[o] == v for o, v in m.goal_loc.items()) and all(s.q[d] == v for d, v in m.goal_q.items())


def simulate(m: Model, plan: list[list[Act]]) -> list[str]:
    """Replay a plan step by step, each step in both orders of its actions. Returns errors (empty: valid)."""
    s, errors = m.init, []
    for t, step in enumerate(plan):
        used = [b for x in step for b in x.arms]
        if len(used) != len(set(used)):
            errors.append(f"step {t}: an arm is used twice")
        results = []
        for order in ([step] if len(step) < 2 else [step, step[::-1]]):
            st = s
            for x in order:
                r = check_act(m, st, x)
                if r:
                    errors.append(f"step {t}: {x}: {r}")
                    break
                st = apply_act(m, st, x)
            results.append(st)
        if len(results) == 2 and results[0] != results[1]:
            errors.append(f"step {t}: result depends on the order of its actions")
        s = results[0]
        if errors:
            return errors
    if not goal_holds(m, s):
        errors.append("goal does not hold at the end")
    return errors


# ------------------------------------------------------------------------------------------- actions, legality
def actions(M: Model) -> list[Act]:
    """Every lifted action of the model, pruned by reach only."""
    out = []
    L, R = M.arms
    open_nodes = {a.open_node for a in M.articulated.values()}
    for a in M.arms:
        out += [Act("move", (a,), None, n) for n in sorted(M.reach[a]) if n not in open_nodes]
        for d, art in M.articulated.items():
            if art.handle in M.reach[a]:
                out += [Act("joint", (a,), d, s) for s in ("open", "closed")]
                out.append(Act("grasp", (a,), d))
        for t, spots in M.bimanual.items():
            if any(sp.handles.get(a) in M.reach[a] for sp in spots.values()):
                out.append(Act("grasp", (a,), t))
        out += [Act("grasp", (a,), o) for o in M.items]
        for p, pl in M.places.items():
            access = (set().union(*(sp.access for sp in M.bimanual[pl.owner].values())) if pl.kind == "tray"
                      else set(pl.access))
            if pl.kind == "container" or access & M.reach[a]:
                out.append(Act("release", (a,), None, p))
        if M.articulated or M.bimanual:
            out.append(Act("letgo", (a,)))
        for n in M.handover_nodes:
            if n in M.reach[L] and n in M.reach[R]:
                out.append(Act("handover", (a, M.other(a)), None, n))
        for o in M.pushable:
            for frm, to in sorted(M.push_paths):
                if frm in M.loc_domain(o) and frm in M.reach[a] and to in M.reach[a]:
                    act = Act("push", (a,), o, to)
                    if act not in out:
                        out.append(act)
    for t, spots in M.bimanual.items():
        out.append(Act("carry", (L, R), t, "up"))
        out += [Act("carry", (L, R), t, x) for x, sp in spots.items()
                if all(sp.handles.get(b) in M.reach[b] for b in (L, R))]
    return out


JointStep = frozenset   # of Act: one coupled action, or one action per arm (an absent arm idles)


def legal(M: Model, s: State, acts: list[Act] | None = None) -> list[JointStep]:
    """Every legal joint step in s (the planner's lockstep semantics): a coupled action, one single-arm action, or
    a pair on the two arms that is valid in both orders with the same result."""
    acts = acts if acts is not None else actions(M)
    ok = [x for x in acts if check_act(M, s, x) is None]
    single = {a: [x for x in ok if x.arms == (a,)] for a in M.arms}
    out = [frozenset([x]) for x in ok if len(x.arms) == 2]
    out += [frozenset([x]) for a in M.arms for x in single[a]]
    L, R = M.arms
    for x in single[L]:
        sx = apply_act(M, s, x)
        for y in single[R]:
            if check_act(M, sx, y) is not None:
                continue
            sy = apply_act(M, s, y)
            if check_act(M, sy, x) is None and apply_act(M, sx, y) == apply_act(M, sy, x):
                out.append(frozenset([x, y]))
    return out


def apply_step(M: Model, s: State, step) -> State:
    for x in sorted(step, key=str):
        s = apply_act(M, s, x)
    return s


def with_init(M: Model, s: State) -> Model:
    from dataclasses import replace
    return replace(M, init=s)


# ------------------------------------------------------------------------------------------- serialisation
def act_to_json(x: Act) -> list:
    return [x.kind, list(x.arms), x.obj, x.target]


def act_from_json(v) -> Act:
    return Act(v[0], tuple(v[1]), v[2], v[3])


def step_to_json(step) -> list:
    return sorted((act_to_json(x) for x in step), key=str)


def step_from_json(v) -> JointStep:
    return frozenset(act_from_json(a) for a in v)


def state_to_json(s: State) -> dict:
    return {"loc": s.loc, "hold": s.hold, "ee": s.ee, "q": s.q}


def state_from_json(d: dict) -> State:
    return State(dict(d["loc"]), dict(d["hold"]), dict(d["ee"]), dict(d["q"]))
