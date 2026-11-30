"""Task and state of the minimal graph model (literature/ideas/minimal_graph_alphabi.md).

What the GNN sees (graph nodes, features, relations):
    arms; objects with kind flags (1-arm, 2-arm, pushable); regions; grasp points with a joint type;
    relations loc, hold, at, part (owner), goal; and the flags accessible / empty / reach, which rules.py computes.
What only the teacher sees (privileged, marked [P] below): region roles, capacities, slot order, which objects fit
a region, push paths, the reach tables.

A "container object" is an object that owns regions. A fixed object has no kind flag and never moves.
"""
from __future__ import annotations

from dataclasses import dataclass, field

ARMS = ("left", "right")
JOINTS = ("none", "prismatic", "revolute", "screw")
ROLES = ("surface", "interior", "top", "slot", "air", "pose")   # [P]


def other(a: str) -> str:
    return ARMS[1 - ARMS.index(a)]


@dataclass(frozen=True)
class Obj:
    name: str
    one_arm: bool = False
    two_arm: bool = False
    pushable: bool = False

    @property
    def fixed(self) -> bool:
        return not (self.one_arm or self.two_arm or self.pushable)


@dataclass(frozen=True)
class Region:
    name: str
    owner: str | None = None             # the container object it is part of (None: the table / free space)
    role: str = "surface"                # [P] surface | interior | top | slot | air (handover point) | pose (joint end)
    capacity: int | None = 1             # [P] None: any number
    after: tuple[str, ...] = ()          # [P] slots that must be filled before this one
    accepts: frozenset | None = None     # [P] objects that fit here (None: any)


@dataclass(frozen=True)
class Grasp:
    name: str
    owner: str
    joint: str = "none"
    poses: tuple[str, str] | None = None     # articulated: (closed pose region, open pose region)
    gates: tuple[str, ...] = ()              # [P] regions that are accessible only while the joint is at its open pose


@dataclass(frozen=True)
class Act:
    kind: str                   # move grasp release insert turn letgo carry handover push hold
    arms: tuple[str, ...]       # handover: (giver, receiver); carry: both arms
    obj: str | None = None      # grasp: object or grasp point; turn: grasp point; carry / push: the object
    target: str | None = None   # move: node; release / insert / carry / push: region; turn: pose; handover: point

    def __str__(self):
        args = [*self.arms] + [v for v in (self.obj, self.target) if v is not None]
        return f"{self.kind}({', '.join(args)})"

    __repr__ = __str__


SILO = {"move": "σ1", "grasp": "σ3", "release": "σ3", "letgo": "σ3", "insert": "σ7", "turn": "σ8", "carry": "σ4",
        "handover": "σ5", "push": "σ9", "hold": "σ6"}


@dataclass(eq=True)
class State:
    at: dict            # arm -> region / grasp point, or None (the hand is at no node)
    hold: dict          # arm -> object / grasp point, or None
    loc: dict           # movable object -> region or None (in a hand / lifted); articulated grasp point -> its pose

    def key(self) -> tuple:
        return (tuple(sorted(self.at.items(), key=str)), tuple(sorted(self.hold.items(), key=str)),
                tuple(sorted(self.loc.items(), key=str)))

    def copy(self) -> "State":
        return State(dict(self.at), dict(self.hold), dict(self.loc))


@dataclass
class Task:
    name: str
    objects: dict[str, Obj]
    regions: dict[str, Region]
    grasps: dict[str, Grasp]
    reach: dict[str, frozenset]                          # [P] arm -> static nodes it reaches
    init: State
    goal: dict[str, str]                                 # object -> region, articulated grasp point -> pose
    reach_on: dict[str, dict] = field(default_factory=dict)   # [P] node on a movable object -> {where it stands:
    #                                                           arms}; default: the arms that reach that place
    push_paths: frozenset = frozenset()                  # [P] (from region, to region)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.arms = ARMS
        self.movable = [o for o, v in self.objects.items() if not v.fixed]
        self.nodes = list(self.regions) + list(self.grasps)
        self.owner = {**{r: v.owner for r, v in self.regions.items()}, **{g: v.owner for g, v in self.grasps.items()}}
        self.regions_of = {o: [r for r, v in self.regions.items() if v.owner == o] for o in self.objects}
        self.grasps_of = {o: [g for g, v in self.grasps.items() if v.owner == o] for o in self.objects}
        self.dynamic = {n for n in self.nodes if self.owner[n] is not None and not self.objects[self.owner[n]].fixed}
        self.static = [n for n in self.nodes if n not in self.dynamic]
        self.carriers = [o for o in self.movable if self.regions_of[o] or self.grasps_of[o]]
        self.gated_by = {r: [g for g, v in self.grasps.items() if r in v.gates] for r in self.regions}
        self.dependents = {r: [s for s, v in self.regions.items() if r in v.after] for r in self.regions}
        self.articulated = [g for g, v in self.grasps.items() if v.poses]
        self.pose_of = {p: g for g in self.articulated for p in self.grasps[g].poses}

    # ---------------------------------------------------------------------------------------- static helpers
    def fits(self, x: str, r: str) -> bool:
        """[P] Object x may be put into region r."""
        reg = self.regions[r]
        if reg.role in ("air", "pose") or reg.owner == x:
            return False
        return reg.accepts is None or x in reg.accepts

    def domain(self, x: str) -> list:
        """Values loc(x) can take: the regions x fits, its initial place, None if it can be in a hand / lifted."""
        o = self.objects[x]
        out = [r for r in self.regions if self.fits(x, r)]
        if self.init.loc[x] is not None and self.init.loc[x] not in out:
            out.append(self.init.loc[x])
        if o.one_arm or self.init.loc[x] is None:
            out.append(None)
        return out

    def with_init(self, s: State) -> "Task":
        from dataclasses import replace
        return replace(self, init=s)


# ------------------------------------------------------------------------------------------------ JSON
def act_to_json(x: Act) -> list:
    return [x.kind, list(x.arms), x.obj, x.target]


def act_from_json(v) -> Act:
    return Act(v[0], tuple(v[1]), v[2], v[3])


def step_to_json(step) -> list:
    return sorted((act_to_json(x) for x in step), key=str)


def step_from_json(v) -> frozenset:
    return frozenset(act_from_json(x) for x in v)


def state_to_json(s: State) -> dict:
    return {"at": dict(s.at), "hold": dict(s.hold), "loc": dict(s.loc)}


def state_from_json(v) -> State:
    return State(dict(v["at"]), dict(v["hold"]), dict(v["loc"]))


def task_to_json(t: Task) -> dict:
    return {
        "name": t.name,
        "objects": {o: [v.one_arm, v.two_arm, v.pushable] for o, v in t.objects.items()},
        "regions": {r: {"owner": v.owner, "role": v.role, "capacity": v.capacity, "after": list(v.after),
                        "accepts": None if v.accepts is None else sorted(v.accepts)} for r, v in t.regions.items()},
        "grasps": {g: {"owner": v.owner, "joint": v.joint, "poses": None if v.poses is None else list(v.poses),
                       "gates": list(v.gates)} for g, v in t.grasps.items()},
        "reach": {a: sorted(v) for a, v in t.reach.items()},
        "reach_on": {n: {w: sorted(arms) for w, arms in tab.items()} for n, tab in t.reach_on.items()},
        "push_paths": sorted(list(p) for p in t.push_paths),
        "init": state_to_json(t.init), "goal": dict(t.goal), "meta": t.meta,
    }


def task_from_json(v) -> Task:
    return Task(
        name=v["name"],
        objects={o: Obj(o, *f) for o, f in v["objects"].items()},
        regions={r: Region(r, d["owner"], d["role"], d["capacity"], tuple(d["after"]),
                           None if d["accepts"] is None else frozenset(d["accepts"])) for r, d in v["regions"].items()},
        grasps={g: Grasp(g, d["owner"], d["joint"], None if d["poses"] is None else tuple(d["poses"]),
                         tuple(d["gates"])) for g, d in v["grasps"].items()},
        reach={a: frozenset(n) for a, n in v["reach"].items()},
        reach_on={n: {w: frozenset(arms) for w, arms in tab.items()} for n, tab in v["reach_on"].items()},
        push_paths=frozenset(tuple(p) for p in v["push_paths"]),
        init=state_from_json(v["init"]), goal=dict(v["goal"]), meta=v.get("meta", {}),
    )
