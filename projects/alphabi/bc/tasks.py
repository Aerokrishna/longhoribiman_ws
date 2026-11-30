"""Task families and splits for behaviour cloning (v0: symbolic graph, no poses).

Families are combinations of the alphabi generator's modules (projects/common/generator.py): rearrange k (items
cross the table), tray k (k items into a tray, then lift it with both arms), drawer (a self-closing drawer held open
by one arm while the other places an item), basket k (a pushable container on one side, items from the other),
heavy (an item too heavy to grasp, pushed along a path).

Splits (plan_alphabi.md, stage 3):
    train / val   the training families, different seed ranges
    more          more items than in training
    combo         a combination of known modules never seen in training
    module        a module never seen in training (the drawer)
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (ROOT / "projects" / "common", ROOT / "projects" / "cpsat"):   # generator, pddl_ground; model, planner
    sys.path.insert(0, str(p))

import generator as G  # noqa: E402

FAMILIES = {
    # training families: no drawer, and not the rearrange + basket + heavy + tray combination
    "r2": [("rearrange", 2)],
    "r3": [("rearrange", 3)],
    "r4": [("rearrange", 4)],
    "rb": [("rearrange", 2), ("basket", 1)],
    "rh": [("rearrange", 2), ("heavy", 1)],
    "bt": [("basket", 1), ("tray", 1)],
    "t2": [("tray", 2)],
    "bh": [("basket", 2), ("heavy", 1)],
    # more items
    "r6": [("rearrange", 6)],
    "r8": [("rearrange", 8)],
    "rb4": [("rearrange", 4), ("basket", 2)],
    "t3": [("tray", 3)],
    # new combination of known modules
    "rbht": [("rearrange", 2), ("basket", 1), ("heavy", 1), ("tray", 1)],
    # held-out module: drawer
    "rd": [("rearrange", 2), ("drawer", 1)],
    "td": [("tray", 1), ("drawer", 1)],
}
TRAIN = ["r2", "r3", "r4", "rb", "rh", "bt", "t2", "bh"]
SPLITS = {
    "train": (TRAIN, 0),
    "val": (TRAIN, 50_000),
    "more": (["r6", "r8", "rb4", "t3"], 60_000),
    "combo": (["rbht"], 70_000),
    "module": (["rd", "td"], 80_000),
}

for name, mods in FAMILIES.items():
    G.FAMILIES[name] = (mods, (0, 999))

# ------------------------------------------------------------------------------------------- v1: random compositions
# "mix" tasks: a random composition of modules on a varied table. Training (mix): 1-3 modules, <= 5 items. Tests:
# mix5 = all six modules together (never in training), mixbig = 6-7 items. Two-handed objects (tray, box) stand at
# spots and are lifted or carried to another spot with both hands.
MODULES = ["rearrange", "tray", "basket", "heavy", "drawer", "box"]
SHORT = {"rearrange": "r", "tray": "t", "basket": "b", "heavy": "h", "drawer": "d", "box": "x"}
SPLITS.update({
    "train1": (["mix"], 100_000),
    "val1": (["mix"], 150_000),
    "combo1": (["mix5"], 170_000),
    "more1": (["mixbig"], 160_000),
})


def _base_v(b: "G.Builder"):
    """A varied table: homes, 1-4 surfaces per side, 0-3 shared ones, a handover point with p = 0.85 (at least one
    way across: a shared surface or the handover point)."""
    rng = b.rng
    for arm, home in (("left", "home-l"), ("right", "home-r")):
        b.objects.append((home, "region"))
        b.statics.add(("reachable", arm, home))
        b.prim.add(("hand-at", arm, home))
    n_mid = int(rng.integers(0, 4))
    if rng.random() < 0.85 or n_mid == 0:
        b.objects.append(("mid", "region"))
        b.statics |= {("handover-point", "mid"), ("reachable", "left", "mid"), ("reachable", "right", "mid")}
    for _ in range(n_mid):
        b.region("M", "m")
    for z in G.SIDES:
        for _ in range(int(rng.integers(1, 5))):
            b.region(z)


def _spot(b: "G.Builder", t: str, pattern: str | None) -> str:
    """A spot where two-handed object t can stand: its handles there (left one reached by the left arm, right one by
    the right arm) and, for a tray, its openings there (pattern LR / M / L / R: which arms can load it)."""
    spot = b.name(f"{t}@s")
    b.objects.append((spot, "region"))
    b.statics.add(("spot", t, spot))
    if pattern:
        for z in (["L", "R"] if pattern == "LR" else [pattern]):
            op = b.region(z, f"{spot}-in-{z.lower()}", placeable=False)
            b.statics.add(("spot-opening", spot, op))
    for side, arm in (("L", "left"), ("R", "right")):
        hd = b.region(side, f"{spot}-h-{side.lower()}", placeable=False)
        b.statics.add(("spot-handle", spot, arm, hd))
    return spot


def _tray_v(b: "G.Builder", k: int):
    """A tray with k items to put in. Goal: lift it (one spot), or carry it with both hands to another spot (2-3
    spots), its contents riding along. Each spot has its own opening pattern."""
    rng = b.rng
    t = b.name("tray")
    b.objects.append((t, "tray"))
    transfer = rng.random() < 0.5
    spots = [_spot(b, t, str(rng.choice(["LR", "LR", "M", "L", "R"]))) for _ in range(int(rng.integers(2, 4)) if transfer else 1)]
    b.prim.add(("stands", t, spots[0]))
    for _ in range(k):
        o = b.item()
        b.prim.add(("at", o, b.free_surface([G.SIDES[rng.integers(2)]])))
        b.goal.append(("in", o, t))
    b.goal.append(("stands", t, spots[int(rng.integers(1, len(spots)))]) if transfer else ("lifted", t))


def _box(b: "G.Builder", k: int = 1):
    """A large box (two-handed, nothing inside) to carry from one spot to another (2-3 spots)."""
    rng = b.rng
    t = b.name("box")
    b.objects.append((t, "tray"))
    spots = [_spot(b, t, None) for _ in range(int(rng.integers(2, 4)))]
    b.prim.add(("stands", t, spots[0]))
    b.goal.append(("stands", t, spots[int(rng.integers(1, len(spots)))]))


def _composition(kind: str, rng) -> list[tuple[str, int]]:
    """Modules with their item counts for a split kind."""
    while True:
        if kind == "mix5":
            mods = [("rearrange", int(rng.integers(1, 3))), ("tray", 1), ("basket", 1), ("heavy", 1), ("drawer", 1),
                    ("box", 1)]
        else:
            n = int(rng.choice([1, 2, 3], p=[0.2, 0.4, 0.4])) if kind == "mix" else int(rng.integers(2, 4))
            names = list(rng.choice(MODULES, size=n, replace=False, p=[0.25, 0.2, 0.15, 0.1, 0.15, 0.15]))
            if names in (["heavy"], ["box"]):  # a lone heavy item / box is a 2-4 step task
                continue
            mods = []
            for m in names:
                k = {"rearrange": rng.integers(1, 5), "tray": rng.integers(1, 4), "basket": rng.integers(1, 3),
                     "heavy": 1, "drawer": rng.integers(1, 3), "box": 1}[m]
                mods.append((m, int(k)))
        items = sum(k + (1 if m == "basket" else 0) for m, k in mods)
        if kind == "mix" and items <= 5 and len(mods) <= 3:
            return mods
        if kind == "mixbig" and 6 <= items <= 7:
            return mods
        if kind == "mix5":
            return mods


def build_mix(kind: str, seed: int):
    import numpy as np
    rng = np.random.default_rng(seed)
    mods = _composition(kind, rng)
    b = G.Builder(rng)
    _base_v(b)
    for m, k in mods:
        {"tray": _tray_v, "box": _box}.get(m, G.MODULES.get(m))(b, k)
    comp = "+".join(f"{SHORT[m]}{k}" for m, k in sorted(mods))
    name = f"{kind}-{seed}"
    pr = G.Problem(name, b.objects, set(b.statics), [(True, g) for g in b.goal])
    pr.init = b.statics | G.P.derive(pr, b.prim)
    meta = {"name": name, "family": comp, "seed": seed, "modules": mods,
            "items": sum(1 for _, t in b.objects if t == "item"), "drop_regions": list(b.surfaces["M"]),
            "general_regions": [r for z in ("L", "M", "R") for r in b.surfaces[z]]}
    return pr, meta


def build(family: str, seed: int):
    """(Problem, meta, PDDL text, key) of one generated task."""
    pr, meta = build_mix(family, seed) if family.startswith("mix") else G.build(family, seed)
    return pr, meta, G.to_pddl(pr, meta), G.key(pr)
