"""Small helper to write a Task by hand or from the generator."""
from __future__ import annotations

from task import ARMS, Grasp, Obj, Region, State, Task

BOTH = ARMS


class Builder:
    def __init__(self, name: str = "task"):
        self.name = name
        self.objects, self.regions, self.grasps = {}, {}, {}
        self.reach = {a: set() for a in ARMS}
        self.reach_on: dict = {}
        self.paths: set = set()
        self.loc, self.goal = {}, {}
        self.at = {a: None for a in ARMS}
        self.hold = {a: None for a in ARMS}
        self.meta: dict = {}

    def region(self, name, arms=(), owner=None, role="surface", cap=1, after=(), accepts=None) -> str:
        """A region. `arms`: who reaches it (only used if it is not on a movable object)."""
        assert name not in self.regions and name not in self.grasps, name
        self.regions[name] = Region(name, owner, role, cap, tuple(after), None if accepts is None else frozenset(accepts))
        for a in arms:
            self.reach[a].add(name)
        return name

    def obj(self, name, kinds: str = "", at=None) -> str:
        """An object. kinds: any of "1" (1-arm), "2" (2-arm), "p" (pushable); "" = fixed. at: its region."""
        assert name not in self.objects, name
        self.objects[name] = Obj(name, "1" in kinds, "2" in kinds, "p" in kinds)
        if kinds:
            self.loc[name] = at
        return name

    def grasp(self, name, owner, joint="none", arms=(), gates=(), open=False, pose_arms=None) -> str:
        """A grasp point. An articulated one gets two pose regions, <name>:closed and <name>:open."""
        poses = None
        if joint != "none":
            poses = (f"{name}:closed", f"{name}:open")
            for p in poses:
                self.region(p, arms if pose_arms is None else pose_arms, owner=owner, role="pose", cap=None)
            self.loc[name] = poses[int(open)]
        self.grasps[name] = Grasp(name, owner, joint, poses, tuple(gates))
        for a in arms:
            self.reach[a].add(name)
        return name

    def on(self, node, place, arms):
        """[P] Node of a movable object: the arms that reach it while the object stands at `place`."""
        self.reach_on.setdefault(node, {})[place] = frozenset(arms)

    def path(self, f, t, both=True):
        self.paths.add((f, t))
        if both:
            self.paths.add((t, f))

    def task(self) -> Task:
        return Task(self.name, dict(self.objects), dict(self.regions), dict(self.grasps),
                    {a: frozenset(v) for a, v in self.reach.items()},
                    State(dict(self.at), dict(self.hold), dict(self.loc)), dict(self.goal),
                    {n: dict(v) for n, v in self.reach_on.items()}, frozenset(self.paths), dict(self.meta))
