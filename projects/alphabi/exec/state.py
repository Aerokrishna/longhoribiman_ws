"""The full symbolic state read back from the MuJoCo scene.

Object facts are observed with the checks of sim/scripts/run_pddl_plan.py (Grounding.holds): holding / gripping
from finger contacts, `in` from the container's bounding box, `at` from the region site, lifted, closed. Arms are
not perturbed, so `hand-at` is taken from the belief (the planned state). The derived fluents are then recomputed
(problem.derive).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from problem import Problem, derive, objects, statics

REACH = 0.82             # Panda reach from the shoulder [m] (as sim/tools/pddl_map.py)
TABLE_MIN_Z = 0.9        # a body resting below this is on the floor, not on the table [m]


def adopt_loose(g, problem: Problem, skip=()) -> Problem:
    """Give every loose item a region where it rests. An item that is not held, not in a container and not at any
    region (e.g. dropped between regions) gets a new placeable region at its resting place, reachable by each arm
    whose shoulder is within REACH. The region is added to the scene map (position only, no site) and to the
    problem, so the planners and the policy can pick the item up again from there. Items in `skip` (still moving)
    get no region yet."""
    st = statics(problem)
    arms = objects(problem, "arm")
    holders = objects(problem, "tray") + [f[1] for f in st if f[0] == "container"]
    regions = [r for r in objects(problem, "region") + objects(problem, "support") if "pos" in g.regions.get(r, {})
               and g.regions[r]["kind"] in ("surface", "hole")]
    shoulder = {a: g.robot.d.body(f"{a}_link1").xpos.copy() for a in arms}
    objs, init = list(problem.objects), set(problem.init)
    for o in objects(problem, "item"):
        if o in skip:
            continue
        if any(g.touching(a, o) for a in arms) or any(g.holds(("in", o, t)) for t in holders if t != o):
            continue
        if any(g.holds(("at", o, r)) for r in regions):
            continue
        p = g.robot.body_pose(o)[0]
        base = p - np.array([0.0, 0.0, g.rest_z(o)])
        if base[2] < TABLE_MIN_Z:
            continue                       # on the floor: gone
        k = sum(1 for r, _ in objs if r.startswith(f"{o}-loose"))
        r = f"{o}-loose{k}"
        g.regions[r] = {"kind": "surface", "pos": base.round(4).tolist(), "loose": True}
        objs.append((r, "region"))
        init.add(("placeable", r))
        if ("heavy", o) in st:          # a pushed item that stopped part-way keeps its way on to the same target
            for _, frm, to in [f for f in st if f[0] == "push-path"]:
                a_, b_ = np.array(g.site(frm)), np.array(g.site(to))
                seg = b_ - a_
                u = float(np.clip((base - a_)[:2] @ seg[:2] / (seg[:2] @ seg[:2]), 0.0, 1.0))
                if u < 0.95 and np.linalg.norm((a_ + u * seg - base)[:2]) < 0.05:
                    init.add(("push-path", r, to))
                    g.regions[r]["push_to"] = to
        for a in arms:
            if np.linalg.norm(base - shoulder[a]) <= REACH:
                init.add(("reachable", a, r))
        print(f"  [loose] {o} rests off every region: new region {r} at {np.round(base, 3).tolist()}, reachable by "
              f"{[a for a in arms if ('reachable', a, r) in init] or 'no arm'}", flush=True)
    if len(objs) == len(problem.objects):
        return problem
    return replace(problem, objects=objs, init=init)


def rereach(g, problem: Problem, body: str) -> Problem:
    """After `body` moved (perturb.py `shift`): the nodes on it (a container's openings, its handles, sites on it)
    are reachable by the arms whose shoulder is within REACH of where they are now; their map positions are
    updated too. Other reach facts are left as the task gives them."""
    arms = objects(problem, "arm")
    shoulder = {a: g.robot.d.body(f"{a}_link1").xpos.copy() for a in arms}
    nodes = [r for r, info in g.regions.items()
             if body in (info.get("container"), info.get("body"), info.get("on")) and "site" in info]
    init = {f for f in problem.init if not (f[0] == "reachable" and f[2] in nodes)}
    for r in nodes:
        p = g.site(r)
        g.regions[r]["pos"] = p.round(4).tolist()
        for a in arms:
            if np.linalg.norm(p - shoulder[a]) <= REACH:
                init.add(("reachable", a, r))
    print(f"  [reach] {body} moved: " + ", ".join(
        f"{r} by {[a for a in arms if ('reachable', a, r) in init] or 'no arm'}" for r in nodes), flush=True)
    return replace(problem, init=init)


def observe(g, problem: Problem, belief: set[tuple]) -> set[tuple]:
    st = statics(problem)
    arms = objects(problem, "arm")
    holders = objects(problem, "tray") + [f[1] for f in st if f[0] == "container"]
    surfaces = [r for r in objects(problem, "region")
                if (("placeable", r) in st or ("insertion-site", r) in st)
                and ("site" in g.regions.get(r, {}) or g.regions.get(r, {}).get("loose"))]
    prim = {a for a in belief if a[0] == "hand-at"}
    for arm in arms:
        for b in g.bodies:
            if g.touching(arm, b):
                prim.add(("gripping", arm, b))
    for o in objects(problem, "item"):
        held = [arm for arm in arms if g.touching(arm, o)]
        if held:
            prim.add(("holding", held[0], o))
            continue
        t = next((t for t in holders if t != o and g.holds(("in", o, t))), None)
        if t is not None:
            prim.add(("in", o, t))
            continue
        r = next((r for r in surfaces if g.holds(("at", o, r))), None)
        if r is not None:
            prim.add(("at", o, r))
    spots = [r for r in objects(problem, "region") + objects(problem, "support")
             if g.regions.get(r, {}).get("kind") == "spot"]
    for t in objects(problem, "tray"):
        if t in g.z0 and g.holds(("lifted", t)):
            prim.add(("lifted", t))
        if any(f[0] == "tray-at" and f[1] == t for f in problem.init):     # where it stands (env1: spot-l / spot-r)
            r = next((r for r in spots if g.holds(("tray-at", t, r))), None)
            if r is not None:
                prim.add(("tray-at", t, r))
    for d in objects(problem, "drawer"):
        if g.holds(("closed", d)):
            prim.add(("closed", d))
    return derive(problem, prim)
