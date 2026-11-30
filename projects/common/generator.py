#!/usr/bin/env python
"""Task generator (phase P2): composite bimanual tasks over the alphabi domain, abstract only (no MuJoCo scene).

A task is built from modules on one table with three zones: L (left arm only), R (right arm only), M (both). Every
task has a handover point `mid` and one or two shared M surfaces, which are transfer surfaces and where a failed
handover drops the item.

    rearrange k   k items on random surfaces, each must end on another one; goals mostly cross the table, so items
                  go by handover, by a shared surface, or (for a container) by push
    tray k        a tray with an opening and a handle on each side; k items go in, then both arms lift it (the lift
                  ends the task: both arms hold it at the goal)
    drawer        a self-closing drawer: one arm reaches its handle, the other its inside; that arm must place an item
                  while the first holds the drawer open, and the drawer is shut at the end
    basket k      a container on one side that can be pushed to a shared surface; k items from the other side go in
    heavy         an item too heavy to grasp, pushed along a path to its goal

The modules are combined into families (FAMILIES). Each candidate is solved with Z3 (fewest joint steps, then least
lockstep duration with the domain costs) and kept if its plan length is in the family's range. Duplicates (same
init and goal) are dropped. Writes tasks/gen/<name>.pddl and tasks/gen/index.jsonl (one record per task: family,
seed, modules, items, plan length T*, Z3 time, drop regions, split).

    python projects/common/generator.py --per-family 4 --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import problem as P
from pddl_ground import Problem

HERE = Path(__file__).resolve().parent
GEN = HERE / "tasks" / "gen"

FAMILIES = {   # name: (modules, (min T*, max T*))
    "rearrange": ([("rearrange", 5)], (12, 30)),
    "rearrange-basket": ([("rearrange", 3), ("basket", 2)], (12, 30)),
    "rearrange-drawer": ([("rearrange", 3), ("drawer", 1)], (12, 30)),
    "tray-drawer": ([("tray", 2), ("drawer", 1)], (12, 30)),
    "basket-heavy-tray": ([("basket", 2), ("heavy", 1), ("tray", 2)], (12, 30)),
    "kitchen": ([("rearrange", 2), ("drawer", 1), ("basket", 1), ("heavy", 1), ("tray", 1)], (16, 34)),
}
SIDES = ("L", "R")
REACH = {"L": ("left",), "R": ("right",), "M": ("left", "right")}


@dataclass
class Builder:
    rng: np.random.Generator
    objects: list = field(default_factory=lambda: [("left", "arm"), ("right", "arm")])
    statics: set = field(default_factory=set)
    prim: set = field(default_factory=set)
    goal: list = field(default_factory=list)
    surfaces: dict = field(default_factory=lambda: {"L": [], "R": [], "M": []})
    counter: dict = field(default_factory=dict)
    modules: list = field(default_factory=list)

    def name(self, stem: str) -> str:
        self.counter[stem] = self.counter.get(stem, 0) + 1
        return f"{stem}{self.counter[stem]}"

    def region(self, zone: str, stem: str | None = None, placeable: bool = True) -> str:
        """A region in `zone`. Only general surfaces (no stem) hold spawned items and goals of other modules."""
        r = self.name(stem or zone.lower())
        self.objects.append((r, "region"))
        for arm in REACH[zone]:
            self.statics.add(("reachable", arm, r))
        if placeable:
            self.statics.add(("placeable", r))
            if stem is None or stem == "m":
                self.surfaces[zone].append(r)
        return r

    def item(self, stem: str = "o") -> str:
        o = self.name(stem)
        self.objects.append((o, "item"))
        return o

    def free_surface(self, zones) -> str:
        """A surface no item stands on, made if every one in `zones` is taken."""
        taken = {a[2] for a in self.prim if a[0] == "at"}
        options = [r for z in zones for r in self.surfaces[z] if r not in taken]
        return options[self.rng.integers(len(options))] if options else self.region(zones[self.rng.integers(len(zones))])

    def other(self, side: str) -> str:
        return "R" if side == "L" else "L"


def base(b: Builder):
    for arm, home in (("left", "home-l"), ("right", "home-r")):
        b.objects.append((home, "region"))
        b.statics.add(("reachable", arm, home))
        b.prim.add(("hand-at", arm, home))
    b.objects.append(("mid", "region"))
    b.statics |= {("handover-point", "mid"), ("reachable", "left", "mid"), ("reachable", "right", "mid")}
    for _ in range(1 + b.rng.integers(2)):
        b.region("M", "m")
    for z in SIDES:
        for _ in range(2):
            b.region(z)


def m_rearrange(b: Builder, k: int):
    items = [b.item() for _ in range(k)]
    starts = {}
    for o in items:
        side = SIDES[b.rng.integers(2)]
        r = b.free_surface([side])
        b.prim.add(("at", o, r))
        starts[o] = side
    goals = set()
    for o in items:
        # 3 of 4 goals cross the table; the rest stay on the item's side
        zone = b.other(starts[o]) if b.rng.random() < 0.75 else starts[o]
        taken = {a[2] for a in b.prim if a[0] == "at"} | goals
        options = [r for r in b.surfaces[zone] if r not in taken]
        r = options[b.rng.integers(len(options))] if options else b.region(zone)
        goals.add(r)
        b.goal.append(("at", o, r))


def m_tray(b: Builder, k: int):
    t = b.name("tray")
    b.objects.append((t, "tray"))
    for side in SIDES:
        op = b.region(side, f"{t}-in-{side.lower()}", placeable=False)
        hd = b.region(side, f"{t}-h-{side.lower()}", placeable=False)
        b.statics |= {("opening-of", t, op), ("handle-of", t, hd)}
    for _ in range(k):
        o = b.item()
        b.prim.add(("at", o, b.free_surface([SIDES[b.rng.integers(2)]])))
        b.goal.append(("in", o, t))
    b.goal.append(("lifted", t))


def m_drawer(b: Builder, k: int = 1):
    d = b.name("drawer")
    b.objects.append((d, "drawer"))
    side_h = SIDES[b.rng.integers(2)]
    side_in = b.other(side_h)
    hd = b.region(side_h, f"{d}-h", placeable=False)
    inside = b.name(f"{d}-in")
    b.objects.append((inside, "region"))
    b.statics |= {("handle-of", d, hd), ("opens", d, inside), ("self-closing", d), ("placeable", inside),
                  ("reachable", REACH[side_in][0], inside)}
    b.prim.add(("closed", d))
    for _ in range(k):
        o = b.item()
        b.prim.add(("at", o, b.free_surface([side_in])))
        b.goal.append(("at", o, inside))
    b.goal.append(("closed", d))


def m_basket(b: Builder, k: int):
    c = b.item("basket")
    b.statics.add(("container", c))
    side = SIDES[b.rng.integers(2)]
    home = b.region(side, f"{c}-at")
    shared = b.region("M", f"{c}-m")
    b.statics.add(("push-path", home, shared))
    b.prim.add(("at", c, home))
    for _ in range(k):
        o = b.item()
        b.prim.add(("at", o, b.free_surface([b.other(side)])))
        b.goal.append(("in", o, c))


def m_heavy(b: Builder, k: int = 1):
    side = SIDES[b.rng.integers(2)]
    for _ in range(k):
        h = b.item("heavy")
        z0, z1 = b.region(side, f"{h}-from"), b.region(side, f"{h}-to")
        b.statics |= {("heavy", h), ("push-path", z0, z1)}
        b.prim.add(("at", h, z0))
        b.goal.append(("at", h, z1))


MODULES = {"rearrange": m_rearrange, "tray": m_tray, "drawer": m_drawer, "basket": m_basket, "heavy": m_heavy}


def build(family: str, seed: int) -> tuple[Problem, dict]:
    rng = np.random.default_rng(seed)
    b = Builder(rng)
    base(b)
    for mod, k in FAMILIES[family][0]:
        MODULES[mod](b, k)
    name = f"{family}-{seed}"
    goal = [(True, g) for g in b.goal]
    pr = Problem(name, b.objects, set(b.statics), goal)
    pr.init = b.statics | P.derive(pr, b.prim)
    return pr, {"name": name, "family": family, "seed": seed, "modules": FAMILIES[family][0],
                "items": sum(1 for _, t in b.objects if t == "item"), "drop_regions": list(b.surfaces["M"]),
                "general_regions": [r for z in ("L", "M", "R") for r in b.surfaces[z]]}


def to_pddl(pr: Problem, meta: dict) -> str:
    by_type: dict[str, list[str]] = {}
    for o, t in pr.objects:
        by_type.setdefault(t, []).append(o)
    objs = "\n    ".join(" ".join(v) + f" - {t}" for t, v in by_type.items())
    init = "\n    ".join("(" + " ".join(a) + ")" for a in sorted(pr.init))
    goal = " ".join("(" + " ".join(a) + ")" for _, a in pr.goal)
    return (f";; generated by projects/common/generator.py: family {meta['family']}, seed {meta['seed']}\n"
            f"(define (problem {pr.name})\n  (:domain bimanual-silos)\n  (:objects\n    {objs})\n"
            f"  (:init\n    {init})\n  (:goal (and {goal})))\n")


def key(pr: Problem) -> str:
    return hashlib.sha1(repr((sorted(pr.init), sorted(pr.goal))).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-family", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--max-tries", type=int, default=30, help="candidates per family before giving up")
    ap.add_argument("--z3-budget", type=float, default=60.0)
    args = ap.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    index = GEN / "index.jsonl"
    seen = {json.loads(l)["key"] for l in index.read_text().splitlines()} if index.exists() else set()
    for fam in args.families:
        lo, hi = FAMILIES[fam][1]
        kept, seed = 0, args.seed
        while kept < args.per_family and seed < args.seed + args.max_tries:
            pr, meta = build(fam, seed)
            seed += 1
            k = key(pr)
            if k in seen:
                continue
            task = P.make_task(pr, P.fluents(pr))
            t0 = time.perf_counter()
            plan, stats = P.solve(task, "steps", max_T=hi, budget=args.z3_budget)
            dt = time.perf_counter() - t0
            T = len(plan) if plan is not None else None
            ok = T is not None and lo <= T <= hi
            print(f"{meta['name']:<26} items {meta['items']:>2}  atoms {len(task.atoms) if task else '-':>4}  "
                  f"actions {len(task.actions) if task else '-':>5}  T* {T if T is not None else '-':>3}  "
                  f"{dt:6.1f} s  {'kept' if ok else 'skipped'}", flush=True)
            if not ok:
                continue
            seen.add(k)
            kept += 1
            (GEN / f"{meta['name']}.pddl").write_text(to_pddl(pr, meta))
            meta.update(key=k, T_star=T, z3_steps_s=round(dt, 2), atoms=len(task.atoms), actions=len(task.actions),
                        split="test")
            with index.open("a") as f:
                f.write(json.dumps(meta) + "\n")


if __name__ == "__main__":
    main()
