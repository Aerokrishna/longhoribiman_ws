#!/usr/bin/env python
"""Task generator for the minimal graph model. Writes Tasks directly (no PDDL), abstract only (no MuJoCo scene).

A task is a table plus modules. The table has three zones: L (left arm only), R (right arm only), M (both), and
usually a free-space handover point. Modules are defined by type, not by object class:

    items k                 k 1-arm objects, each to another surface (mostly across the table)
    heavy                   a pushable-only object, pushed along a path
    carry                   a 2-arm object with two grasp points, carried between spots
    container joint kind k  a container object: joint in none / prismatic / revolute / screw (a grasp point that
                            gates its interior), kind in fixed / 1 (1-arm) / p (pushable) / 2 (2-arm, pushable);
                            k items go in (sometimes one comes out), the joint is usually closed at the end, a
                            movable container sometimes has to be moved.
                            Familiar combinations: prismatic+fixed = drawer, revolute+fixed = fridge / chest / oven,
                            screw+1 = jar, none+p = bin, none+2 = tray.
    stack n                 n blocks (1-arm containers with a top region), from one arrangement of towers to another
    assembly n base         a base with n slots and a random insertion order; base in fixed (cannot move) /
                            held (1-arm: an arm must hold it) / fixture (1-arm, and a fixed fixture it can be put in);
                            a part may have its own slot for a sub-part, or a screw grasp point to tighten
    nested                  a jar-like container that must end, filled and closed, inside a fridge-like one

Families: single modules (items, drawer, ...), random mixes (mix, mix-more, mix-combo, mix-newtype), and quota
families q-r, q-a, q-s, q-ra, q-rs, q-as, q-ras with exactly the named categories (r rearrangement, a articulated,
s assembly / insertion), which the training set is built from.

Which arm reaches what is random, so roles and handovers differ from task to task.

    python generator.py --family mix --seed 3 --show          # print one task and its optimal plan
    python generator.py --report --per-family 20 -j 4         # solve samples of every family, print statistics
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from builder import BOTH, Builder
from task import ARMS, Task

SIDES = ("L", "R")
ZONE = {"L": ("left",), "R": ("right",), "M": BOTH}
JOINTS = ("none", "prismatic", "revolute", "screw")
KINDS = ("fixed", "1", "p", "2")


class Gen(Builder):
    def __init__(self, name: str, rng: np.random.Generator):
        super().__init__(name)
        self.rng = rng
        self.surfaces = {"L": [], "M": [], "R": []}
        self.taken: set = set()            # table surfaces that hold something or are somebody's goal
        self.n: dict = {}
        self.modules: list = []

    def uid(self, stem: str) -> str:
        self.n[stem] = self.n.get(stem, 0) + 1
        return f"{stem}{self.n[stem]}"

    def pick(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    def surface(self, zone: str, accepts=None, general=True) -> str:
        r = self.region(self.uid(zone.lower()), ZONE[zone], accepts=accepts)
        if general:
            self.surfaces[zone].append(r)
        return r

    def free(self, zones) -> str:
        """A general table surface in one of `zones` that is not taken (a new one if there is none); takes it."""
        options = [r for z in zones for r in self.surfaces[z] if r not in self.taken]
        r = self.pick(options) if options else self.surface(self.pick(list(zones)))
        self.taken.add(r)
        return r

    def item(self, zones=SIDES, stem="o") -> str:
        return self.obj(self.uid(stem), "1", at=self.free(zones))

    def zone_of(self, r: str) -> str:
        return next(z for z in self.surfaces if r in self.surfaces[z])


def table(g: Gen):
    rng = g.rng
    n_mid = int(rng.integers(0, 3))
    if rng.random() < 0.85 or n_mid == 0:
        g.region("mid", BOTH, role="air", cap=None)
    for _ in range(n_mid):
        g.surface("M")
    for z in SIDES:
        for _ in range(int(rng.integers(1, 4))):
            g.surface(z)


# ------------------------------------------------------------------------------------------------ modules
def m_items(g: Gen, k: int = 2):
    items = [g.item() for _ in range(k)]
    for o in items:
        start = g.zone_of(g.loc[o])
        zone = ("R" if start == "L" else "L") if g.rng.random() < 0.75 else start
        g.goal[o] = g.free([zone])


def m_heavy(g: Gen):
    side = g.pick(SIDES)
    h = g.obj(g.uid("h"), "p")
    a, b = g.surface(side, accepts=(h,), general=False), g.surface(g.pick([side, "M"]), accepts=(h,), general=False)
    g.path(a, b)
    g.loc[h], g.goal[h] = a, b


def _two_arm(g: Gen, c: str, n_spots: int, interior: str | None = None) -> list:
    """Spots (reached by both arms) and the two grasp points of 2-arm object c; who can load it at each spot."""
    spots = [g.region(g.uid("s"), BOTH, accepts=(c,)) for _ in range(n_spots)]
    hl, hr = g.grasp(f"{c}-gl", c), g.grasp(f"{c}-gr", c)
    for s in spots:
        g.on(hl, s, ("left",)), g.on(hr, s, ("right",))
        if interior:
            g.on(interior, s, ZONE[g.pick(["M", "M", "L", "R"])])
    g.loc[c] = spots[0]
    return spots


def m_carry(g: Gen):
    c = g.obj(g.uid("b"), "2")
    spots = _two_arm(g, c, int(g.rng.integers(2, 4)))
    g.goal[c] = g.pick(spots[1:])


def m_container(g: Gen, joint: str = "none", kind: str = "fixed", k: int = 1):
    rng = g.rng
    c = g.obj(g.uid("c"), {"fixed": "", "1": "1", "p": "p", "2": "2p"}[kind])
    cin = f"{c}-in"
    cap = None if rng.random() < 0.3 else k + int(rng.integers(0, 2))
    # where it is, and who reaches its interior and its joint
    if kind == "fixed":
        zin = g.pick(["L", "R", "M"])
        g.region(cin, ZONE[zin], owner=c, role="interior", cap=cap)
        side_in = [zin] if zin != "M" else list(SIDES)
    else:
        g.region(cin, owner=c, role="interior", cap=cap)
        if kind == "1":
            g.loc[c] = g.free(["L", "R", "M"])
            if rng.random() < 0.4:
                g.goal[c] = g.free(["L", "R", "M"])
        elif kind == "p":
            side = g.pick(SIDES)
            home = g.surface(side, accepts=(c,), general=False)
            shared = g.surface("M", accepts=(c,), general=False)
            g.path(home, shared)
            g.loc[c] = home
            if rng.random() < 0.3:
                g.goal[c] = shared
        else:
            spots = _two_arm(g, c, int(rng.integers(1, 4)), interior=cin)
            for s in spots[1:]:
                if rng.random() < 0.5:
                    g.path(spots[0], s)
            if len(spots) > 1 and rng.random() < 0.7:
                g.goal[c] = g.pick(spots[1:])
        side_in = list(SIDES)
    if joint != "none":
        arms = ZONE[g.pick(["L", "R", "M"])] if kind == "fixed" else ()
        j = g.grasp(f"{c}-j", c, joint, arms=arms, gates=(cin,), open=rng.random() < 0.15)
        if rng.random() < 0.75:
            g.goal[j] = f"{j}:closed"
    # items: k go in; sometimes one starts inside and must come out
    for _ in range(k):
        o = g.item([g.pick(side_in), g.pick(SIDES)])
        g.goal[o] = cin
    if rng.random() < 0.25 and (cap is None or cap > k):
        o = g.obj(g.uid("o"), "1", at=cin)
        g.goal[o] = g.free(list(SIDES))


def m_stack(g: Gen, n: int = 3):
    rng = g.rng
    blocks = [g.uid("k") for _ in range(n)]
    for x in blocks:
        g.obj(x, "1")
        g.region(f"{x}-top", owner=x, role="top", accepts=blocks)
    zones = [g.pick(["M", "L", "R"]), g.pick(["M", "L", "R"])]

    def arrange(target: dict):
        order = [blocks[i] for i in rng.permutation(n)]
        below = None
        for x in order:
            if below is None or rng.random() < 0.35:
                target[x] = g.free(zones)
            else:
                target[x] = f"{below}-top"
            below = x
    arrange(g.loc)
    for _ in range(20):
        goal: dict = {}
        arrange(goal)
        if any(goal[x] != g.loc[x] for x in blocks):
            break
    g.goal.update(goal)


def m_assembly(g: Gen, n: int = 3, base: str = "held"):
    rng = g.rng
    b = g.obj(g.uid("a"), "" if base == "fixed" else "1")
    zone = g.pick(["M", "M", "L", "R"])
    if base != "fixed":
        g.loc[b] = g.free([zone])
        if base == "fixture":
            f = g.obj(g.uid("f"))
            g.region(f"{f}-slot", ZONE[g.pick(["M", "M", "L", "R"])], owner=f, role="slot", accepts=(b,))
        if rng.random() < 0.3:
            g.goal[b] = g.free(["L", "R", "M"])
    slots = []
    for i in range(n):
        p = g.item(stem="p")
        after = tuple(s for s in slots if rng.random() < 0.4)
        s = g.region(f"{b}-s{i + 1}", ZONE[zone] if base == "fixed" else (), owner=b, role="slot", accepts=(p,),
                     after=after)
        slots.append(s)
        g.goal[p] = s
        u = rng.random()
        if u < 0.2:                                   # the part carries a sub-part
            q = g.item(stem="q")
            g.goal[q] = g.region(f"{p}-s", owner=p, role="slot", accepts=(q,))
        elif u < 0.4:                                 # the part is tightened after it is in
            j = g.grasp(f"{p}-j", p, "screw")
            g.goal[j] = f"{j}:open"


def m_nested(g: Gen):
    """Put an item into a small screw-lid container, and that container, closed, into a big fixed one; close it."""
    rng = g.rng
    big = g.obj(g.uid("c"))
    zin = g.pick(["L", "R", "M"])
    g.region(f"{big}-in", ZONE[zin], owner=big, role="interior", cap=2)
    bj = g.grasp(f"{big}-j", big, g.pick(["revolute", "prismatic"]), arms=ZONE[g.pick(["L", "R", "M"])],
                 gates=(f"{big}-in",))
    small = g.obj(g.uid("c"), "1", at=g.free(["L", "R", "M"]))
    g.region(f"{small}-in", owner=small, role="interior", cap=1)
    sj = g.grasp(f"{small}-j", small, "screw", gates=(f"{small}-in",), open=rng.random() < 0.3)
    o = g.item()
    g.goal.update({o: f"{small}-in", small: f"{big}-in", sj: f"{sj}:closed", bj: f"{bj}:closed"})


def m_takeout(g: Gen, joint: str = "prismatic", kind: str = "fixed", k: int = 1):
    """Items that start inside a container (usually closed) and must come out; nothing goes in."""
    before = set(g.objects)
    m_container(g, joint, kind, k)
    c = next(o for o in g.objects if o not in before and f"{o}-in" in g.regions)
    cin = f"{c}-in"
    for o in [o for o in g.objects if o not in before and g.goal.get(o) == cin]:
        g.loc[o] = cin
        g.goal[o] = g.free(list(SIDES))


def m_cover(g: Gen):
    """An item covered by a blocker (an upside-down cup: it stands on the item's top region) that has no goal; the
    item must go elsewhere, so the blocker has to be moved first."""
    o = g.item()
    b = g.uid("b")
    top = g.region(f"{o}-top", owner=o, role="top", accepts=(b,))
    g.obj(b, "1", at=top)
    g.goal[o] = g.free(["L", "R", "M"])


def m_room(g: Gen):
    """An item whose goal surface is occupied by an object that has no goal: room must be made first."""
    target = g.free(["L", "R", "M"])
    g.obj(g.uid("b"), "1", at=target)
    o = g.item()
    g.goal[o] = target


MODULES = {"items": m_items, "heavy": m_heavy, "carry": m_carry, "container": m_container, "stack": m_stack,
           "assembly": m_assembly, "nested": m_nested, "takeout": m_takeout, "cover": m_cover, "room": m_room}

# ------------------------------------------------------------------------------------------------ families
# Container types never seen in training (each joint and each kind is seen, these pairs are not).
HELD_OUT = {("revolute", "1"), ("screw", "fixed"), ("prismatic", "p"), ("screw", "2")}
CATEGORY = {"items": "rearrangement", "heavy": "rearrangement", "carry": "rearrangement", "stack": "rearrangement",
            "container": "articulated", "nested": "articulated", "assembly": "assembly",
            "takeout": "articulated", "cover": "rearrangement", "room": "rearrangement"}
QUOTA = {"q-r": "r", "q-a": "a", "q-s": "s", "q-ra": "ra", "q-rs": "rs", "q-as": "as", "q-ras": "ras"}


def category(m: str, kw: dict) -> str:
    """rearrangement / articulated / assembly. A container without a joint (bin, tray, shelf) is rearrangement."""
    return "rearrangement" if m == "container" and kw.get("joint") == "none" else CATEGORY[m]


def _module_of(cat: str, rng):
    """A random training module of category r (rearrangement), a (articulated) or s (assembly / insertion)."""
    if cat == "s":
        return "assembly", {"n": int(rng.integers(1, 4)), "base": str(rng.choice(["fixed", "held", "fixture"]))}
    if cat == "a":
        while True:
            jk = (str(rng.choice(JOINTS[1:])), str(rng.choice(KINDS)))
            if jk not in HELD_OUT:
                return "container", {"joint": jk[0], "kind": jk[1], "k": int(rng.integers(1, 3))}
    m = str(rng.choice(["items", "stack", "carry", "heavy", "container"], p=[0.4, 0.2, 0.1, 0.1, 0.2]))
    if m == "items":
        return m, {"k": int(rng.integers(1, 4))}
    if m == "stack":
        return m, {"n": int(rng.integers(2, 4))}
    if m == "container":
        return m, {"joint": "none", "kind": str(rng.choice(KINDS)), "k": int(rng.integers(1, 3))}
    return m, {}


def _random_module(rng, held_out: bool, big: bool):
    m = str(rng.choice(["items", "heavy", "carry", "container", "stack", "assembly"],
                       p=[0.2, 0.07, 0.08, 0.35, 0.12, 0.18]))
    hi = 2 if big else 0
    if m == "items":
        return m, {"k": int(rng.integers(1, 4)) + hi}
    if m == "stack":
        return m, {"n": int(rng.integers(2, 4)) + hi // 2}
    if m == "assembly":
        return m, {"n": int(rng.integers(1, 4)) + hi // 2, "base": str(rng.choice(["fixed", "held", "fixture"]))}
    if m == "container":
        while True:
            jk = (str(rng.choice(JOINTS)), str(rng.choice(KINDS)))
            if (jk in HELD_OUT) == held_out:
                return m, {"joint": jk[0], "kind": jk[1], "k": int(rng.integers(1, 3)) + hi // 2}
    return m, {}


def _unlock_module(kind: str, rng):
    if kind == "takeout":
        while True:
            jk = (str(rng.choice(JOINTS[1:])), str(rng.choice(KINDS)))
            if jk not in HELD_OUT and jk != ("screw", "p"):     # a pushable jar cannot be held: its lid never turns
                return "takeout", {"joint": jk[0], "kind": jk[1], "k": int(rng.integers(1, 3))}
    return kind, {}


def _unlock(family: str, rng) -> list:
    """Training families with blocking that the other modules never create: pure take-out, a blocker with no goal on
    an item (cover), a goal surface occupied by an object with no goal (room). u-mix adds 1-2 ordinary modules."""
    kind = {"u-takeout": "takeout", "u-cover": "cover", "u-room": "room"}.get(family) or \
        str(rng.choice(["takeout", "cover", "room"]))
    mods = [_unlock_module(kind, rng)]
    extra = int(rng.integers(1, 3)) if family == "u-mix" else int(rng.random() < 0.5)
    return mods + [_random_module(rng, False, False) for _ in range(extra)]


def compose(family: str, rng) -> list:
    """The modules of one task of this family."""
    fixed = {
        "items": [("items", {"k": int(rng.integers(2, 5))})],
        "stack": [("stack", {"n": int(rng.integers(2, 5))})],
        "carry": [("carry", {}), ("items", {"k": 1})],
        "heavy": [("heavy", {}), ("items", {"k": 2})],
        "drawer": [("container", {"joint": "prismatic", "kind": "fixed", "k": int(rng.integers(1, 3))})],
        "door": [("container", {"joint": "revolute", "kind": "fixed", "k": int(rng.integers(1, 3))})],
        "jar": [("container", {"joint": "screw", "kind": "1", "k": 1})],
        "bin": [("container", {"joint": "none", "kind": "p", "k": int(rng.integers(1, 4))})],
        "tray": [("container", {"joint": "none", "kind": "2", "k": int(rng.integers(1, 3))})],
        "asm-fixed": [("assembly", {"n": int(rng.integers(2, 5)), "base": "fixed"})],
        "asm-held": [("assembly", {"n": int(rng.integers(2, 4)), "base": "held"})],
        "asm-fixture": [("assembly", {"n": int(rng.integers(2, 4)), "base": "fixture"})],
        "nested": [("nested", {})],
    }
    if family in fixed:
        return fixed[family]
    if family in QUOTA:                       # exactly these categories; a single category has 1-2 modules
        cats = QUOTA[family]
        return [_module_of(c, rng) for c in cats + (cats if len(cats) == 1 and rng.random() < 0.5 else "")]
    if family == "mix":                       # training: 1-3 modules
        n = int(rng.choice([1, 2, 3], p=[0.3, 0.45, 0.25]))
        return [_random_module(rng, False, False) for _ in range(n)]
    if family == "mix-more":                  # more objects than in training (6-8, training has at most 5)
        return [_random_module(rng, False, True) for _ in range(int(rng.integers(1, 4)))]
    if family == "mix-large":                 # 9-10 movable objects (beyond what the teacher proves within 60 s)
        return [_random_module(rng, False, True) for _ in range(int(rng.integers(2, 5)))]
    if family in ("u-takeout", "u-cover", "u-room", "u-mix"):   # blocking that must be cleared first
        return _unlock(family, rng)
    if family == "mix-combo":                 # more modules together than in training
        return [_random_module(rng, False, False) for _ in range(int(rng.integers(4, 6)))]
    if family == "mix-newtype":               # a container type never seen in training, plus known modules
        mods = [_random_module(rng, False, False) for _ in range(int(rng.integers(0, 2)))]
        while True:
            m = _random_module(rng, True, False)
            if m[0] == "container":
                return mods + [m]
    raise KeyError(family)


FAMILIES = ["items", "stack", "carry", "heavy", "drawer", "door", "jar", "bin", "tray", "asm-fixed", "asm-held",
            "asm-fixture", "nested", "mix", "mix-more", "mix-combo", "mix-newtype", *QUOTA,
            "mix-large", "u-takeout", "u-cover", "u-room", "u-mix",   # appended: earlier seeds do not change
            "s-transfer", "s-swap", "s-chain", "s-capacity", "s-multigate", "s-sided"]


SIZE = {"mix": (1, 5), "mix-newtype": (1, 5), "mix-more": (6, 8), "mix-large": (9, 10),
        **{u: (1, 5) for u in ("u-takeout", "u-cover", "u-room", "u-mix")}, **{q: (1, 5) for q in QUOTA}}   # movable objects


# Structure families (round 6, 2026-11-17): the precedence / bottleneck structures of tests/stress_set.py, with the
# sizes the stress set holds out left out (transfer k = 4, swap n = 4, chain n = 5, capacity: exchange between two
# full 2-place containers, multigate m = 3 and two doors on one interior, sided n = 4, the YCB tasks).
STRUCT = {
    "s-transfer": ("transfer", lambda r: dict(k=int(r.choice([2, 3])), **dict(zip(
        ("t", "air", "busy"), [(0, True, False), (1, False, False), (1, True, False), (2, False, False),
                               (2, True, False), (1, False, True), (2, False, True)][int(r.integers(7))]))),
                   ["rearrangement"]),
    "s-swap": ("swap", lambda r: dict(n=int(r.choice([2, 3])), buf=int(r.choice([0, 1]))), ["rearrangement"]),
    "s-chain": ("chain", lambda r: dict(n=int(r.choice([2, 3, 4])), blocked=bool(r.random() < 0.5)), ["rearrangement"]),
    "s-capacity": ("capacity", lambda r: dict(zip(("c", "n_cont"), [(1, 1), (2, 1), (1, 2)][int(r.integers(3))])),
                   ["articulated"]),
    "s-multigate": ("multigate", lambda r: dict(m=2), ["articulated"]),
    "s-sided": ("sided", lambda r: dict(n=3, t=int(r.choice([1, 2])), air=bool(r.random() < 0.5)),
                ["articulated", "rearrangement"]),
}


def build_struct(family: str, seed: int) -> Task:
    import sys
    from pathlib import Path
    tests = str(Path(__file__).resolve().parent / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    import stress_set as SS
    name, sample, cats = STRUCT[family]
    for attempt in range(20):                     # redraw if the table runs out of spots (rare)
        rng = np.random.default_rng([seed, 7_000 + list(STRUCT).index(family), attempt])
        kw = sample(rng)
        b = Builder(f"{family}-{seed}")
        try:
            SS.BUILD[name](b, rng, **kw)
            break
        except IndexError:
            continue
    b.meta = {"family": family, "seed": seed, "modules": [[name, {k: (int(v) if isinstance(v, (bool, np.integer)) else v)
                                                                      for k, v in kw.items()}]],
              "categories": cats, "objects": sum(1 for o in b.objects.values() if not o.fixed)}
    return b.task()


def build(family: str, seed: int) -> Task:
    if family in STRUCT:
        return build_struct(family, seed)
    rng = np.random.default_rng([seed, FAMILIES.index(family)])
    lo, hi = SIZE.get(family, (0, 99))
    while True:                                   # redraw until the task has the family's size
        mods = compose(family, rng)
        g = Gen(f"{family}-{seed}", rng)
        table(g)
        for m, kw in mods:
            MODULES[m](g, **kw)
        if lo <= sum(1 for o in g.objects.values() if not o.fixed) <= hi:
            break
    g.meta = {"family": family, "seed": seed, "modules": [[m, kw] for m, kw in mods],
              "categories": sorted({category(m, kw) for m, kw in mods}),
              "objects": sum(1 for o in g.objects.values() if not o.fixed)}
    return g.task()


# ------------------------------------------------------------------------------------------------ CLI
def _solve(job):
    family, seed, budget = job
    import cpsat as C
    T = build(family, seed)
    r = C.plan(T, budget=budget)
    return {"family": family, "seed": seed, "T": r.stats.get("T_star"), "proved": bool(r.stats.get("proved")),
            "time": round(r.stats.get("time", 0), 2), "objects": T.meta["objects"], "nodes": len(T.nodes) + 2,
            "actions": r.stats.get("actions"), "reason": r.stats.get("reason")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=FAMILIES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="print the task and its optimal plan")
    ap.add_argument("--report", action="store_true", help="solve samples of every family (or --family)")
    ap.add_argument("--per-family", type=int, default=20)
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    ap.add_argument("--out", help="write the report rows to this JSON-lines file")
    args = ap.parse_args()
    if args.show:
        import cpsat as C
        from task import task_to_json
        T = build(args.family or "mix", args.seed)
        print(json.dumps(task_to_json(T), indent=1))
        r = C.plan(T, budget=args.budget, verbose=True)
        for i, st in enumerate(r.plan or []):
            print(f"{i:3d}  " + "  ‖  ".join(sorted(map(str, st))))
        print({k: v for k, v in r.stats.items() if k != "horizons"})
        return
    if args.report:
        fams = [args.family] if args.family else FAMILIES
        jobs = [(f, args.seed + i, args.budget) for f in fams for i in range(args.per_family)]
        t0 = time.time()
        with Pool(args.jobs) as pool:
            rows = pool.map(_solve, jobs, chunksize=1)
        if args.out:
            with open(args.out, "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{'family':13s} {'n':>3s} {'proved':>6s} {'no plan':>7s} {'T* min/med/max':>15s} {'objects':>8s} "
              f"{'nodes':>6s} {'time med/max s':>15s}")
        for f in fams:
            rs = [r for r in rows if r["family"] == f]
            ok = [r for r in rs if r["proved"]]
            Ts = sorted(r["T"] for r in ok) or [0]
            tm = sorted(r["time"] for r in rs)
            print(f"{f:13s} {len(rs):3d} {len(ok):6d} {sum(1 for r in rs if r['T'] is None):7d} "
                  f"{Ts[0]:5d}/{Ts[len(Ts) // 2]:3d}/{Ts[-1]:3d} {np.mean([r['objects'] for r in rs]):8.1f} "
                  f"{np.mean([r['nodes'] for r in rs]):6.1f} {tm[len(tm) // 2]:7.1f}/{tm[-1]:6.1f}")
        print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
