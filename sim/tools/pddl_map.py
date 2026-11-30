#!/usr/bin/env python
"""Bind the symbols of a PDDL problem (pddl/tasks/<env>.pddl) to its optimality_benchmark scene: the map that
sim/scripts/run_pddl_plan.py grounds plan steps with.

Convention: every PDDL region is a site and every item / tray a body of the same name in
sim/envs/optimality_benchmark/<env>.xml. A region's kind comes from the problem's static facts:

    (placeable r)          surface   an item placed at r rests with its centre above the site (also a start slot:
                                     a region an item is `at` in init)
    (opening-of t r)       opening   an item released at r has its centre at the site (then drops into t)
    (handle-of b r)        handle    pinch point on body b; the hand closes across b's wall
    (stacks-on r r2)       surface   as placeable, on top of the item at r2 (a tower level)
    (insertion-site r)     hole      an inserted item rests with its centre above the site (the hole's floor)
    (handover-point r)     air       the held item's centre during a handover
    (table-spot r), (rests-on r ...)  spot where a tray / two-handed body stands; the site is under its base (body origin)
    (hand-at a r) in init  home      arm a's start pose (no site)

A surface with (push-path r r2) also gets push_to = r2. An item is a "cube" or, if one horizontal box half-size is over
twice the others, a "bar" (held at one end, so two hands fit for a handover); one that is long along z is a "peg"
(held from the top like a cube); (heavy o) marks it as push-only. A drawer
gets its slide joint, the world direction it opens in and its travel. The map is checked (every name exists, each `reachable` region is within reach of that arm) and
written next to the scene as <env>.map.json.

    python sim/tools/pddl_map.py                    # every scene in envs/optimality_benchmark
    python sim/tools/pddl_map.py env2_tray_lift
"""

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

SIM = Path(__file__).resolve().parents[1]
ROOT = SIM.parent
SUITE = SIM / "envs" / "optimality_benchmark"
TASKS = ROOT / "pddl" / "tasks"
sys.path.insert(0, str(ROOT / "projects" / "common"))

from pddl_ground import parse_problem  # noqa: E402

REACH = 0.82            # Panda reach from the shoulder [m], with a little margin


def build(env: str) -> tuple[dict, list[str]]:
    problem = parse_problem((TASKS / f"{env}.pddl").read_text())
    model = mujoco.MjModel.from_xml_path(str(SUITE / f"{env}.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("init").id)
    mujoco.mj_forward(model, data)
    names = {"site": {model.site(i).name for i in range(model.nsite)},
             "body": {model.body(i).name for i in range(model.nbody)}}
    typed = {}
    for name, t in problem.objects:
        typed.setdefault(t, []).append(name)
    facts = problem.init
    errors = []

    items = {}
    for o in typed.get("item", []):
        if o not in names["body"]:
            errors.append(f"item {o}: no body named {o!r}")
            continue
        b = model.body(o).id
        boxes = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        if len(boxes) != 1:
            errors.append(f"item {o}: expected one box geom, found {len(boxes)}")
            continue
        half = model.geom_size[boxes[0]].copy()
        long = int(np.argmax(half))
        elongated = half[long] > 2.0 * np.delete(half, long).max()
        shape = "cube" if not elongated else ("peg" if long == 2 else "bar")
        bar = shape == "bar"
        items[o] = {"body": o, "shape": shape, "half": half.round(4).tolist(),
                    "long_axis": long if bar else None, "heavy": ("heavy", o) in facts}

    bodies = {}
    for t in ("tray", "drawer", "body"):
        for b in typed.get(t, []):
            if b not in names["body"]:
                errors.append(f"{t} {b}: no body named {b!r}")
            if b not in names["body"]:
                continue
            bid = model.body(b).id
            bodies[b] = {"body": b, "type": t, "movable": bool(model.body_jntnum[bid])}
            if t == "drawer":
                j = model.body_jntadr[bid]
                if model.body_jntnum[bid] != 1 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE:
                    errors.append(f"drawer {b}: needs exactly one slide joint")
                    continue
                lo, hi = model.jnt_range[j]
                end = hi if abs(hi) >= abs(lo) else lo
                bodies[b].update(joint=model.joint(j).name, travel=float(abs(end)),
                                 open_dir=(np.sign(end) * data.xaxis[j]).round(4).tolist())

    regions = {}
    for r in typed.get("region", []) + typed.get("support", []):
        kinds = []
        if ("placeable", r) in facts or any(f[0] in ("stacks-on", "at") and f[-1 if f[0] == "at" else 1] == r
                                             for f in facts):
            kinds.append({"kind": "surface"})
        if ("insertion-site", r) in facts:
            kinds.append({"kind": "hole"})
        if ("table-spot", r) in facts or any(f[0] == "rests-on" and f[1] == r for f in facts):
            kinds.append({"kind": "spot"})
        kinds += [{"kind": "opening", "container": f[1]} for f in facts if f[0] == "opening-of" and f[2] == r]
        kinds += [{"kind": "handle", "body": f[1]} for f in facts if f[0] == "handle-of" and f[2] == r]
        if ("handover-point", r) in facts:
            kinds.append({"kind": "air"})
        if not kinds:
            kinds += [{"kind": "home", "arm": f[1]} for f in facts if f[0] == "hand-at" and f[2] == r]
        if len(kinds) != 1:
            errors.append(f"region {r}: needs exactly one kind, has {[k['kind'] for k in kinds] or 'none'}")
            continue
        entry = kinds[0]
        if entry["kind"] != "home":
            if r not in names["site"]:
                errors.append(f"region {r}: no site named {r!r}")
                continue
            entry["site"] = r
            entry["pos"] = data.site(r).xpos.round(4).tolist()
        push = [f[2] for f in facts if f[0] == "push-path" and f[1] == r]
        if push:
            entry["push_to"] = push[0]
        regions[r] = entry

    # sites on a drawer are only used with the drawer open: measure them there
    opened = mujoco.MjData(model)
    opened.qpos[:] = data.qpos
    for b in bodies.values():
        if "joint" in b:
            opened.qpos[model.jnt_qposadr[model.joint(b["joint"]).id]] = np.sign(model.joint(b["joint"]).range[1] or
                                                                              model.joint(b["joint"]).range[0]) * b["travel"]
    mujoco.mj_forward(model, opened)
    drawer_ids = {model.body(b).id for b, info in bodies.items() if "joint" in info}
    for r, entry in regions.items():
        if "site" in entry and model.site_bodyid[model.site(r).id] in drawer_ids:
            entry["pos_open"] = opened.site(r).xpos.round(4).tolist()
            entry["on"] = model.body(model.site_bodyid[model.site(r).id]).name

    shoulder = {a: data.body(f"{a}_link1").xpos.copy() for a in typed.get("arm", [])}   # base + 0.333 m
    for f in facts:
        if f[0] == "reachable" and f[2] in regions and "pos" in regions[f[2]]:
            pos = regions[f[2]].get("pos_open", regions[f[2]]["pos"])
            dist = float(np.linalg.norm(np.array(pos) - shoulder[f[1]]))
            if dist > REACH:
                errors.append(f"(reachable {f[1]} {f[2]}) but the site is {dist:.2f} m from the {f[1]} shoulder")

    return {"env": f"optimality_benchmark/{env}", "problem": str((TASKS / f"{env}.pddl").relative_to(ROOT)),
            "arms": typed.get("arm", []), "items": items, "bodies": bodies, "regions": regions}, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("envs", nargs="*", help="scene names in envs/optimality_benchmark (default: all)")
    args = ap.parse_args()
    envs = args.envs or [p.stem for p in sorted(SUITE.glob("*.xml"))]
    bad = 0
    for env in envs:
        out, errors = build(env)
        print(f"{env}:")
        for o, it in out["items"].items():
            print(f"  item   {o:10s} {it['shape']:5s} half {it['half']}{'  heavy' if it['heavy'] else ''}")
        for b, it in out["bodies"].items():
            extra = f" joint {it['joint']}, opens {it['open_dir']} by {it['travel']:.2f} m" if "joint" in it else ""
            print(f"  body   {b:10s} {it['type']}{' (movable)' if it['movable'] else ''}{extra}")
        for r, it in out["regions"].items():
            extra = it.get("container") or it.get("body") or it.get("arm") or ""
            push = f"  push -> {it['push_to']}" if "push_to" in it else ""
            opened = f"  open: {it['pos_open']}" if "pos_open" in it else ""
            print(f"  region {r:10s} {it['kind']:8s} {extra:6s} {it.get('pos', '')}{push}{opened}")
        for e in errors:
            print(f"  ERROR  {e}")
        if errors:
            bad += 1
            continue
        path = SUITE / f"{env}.map.json"
        path.write_text(json.dumps(out, indent=1) + "\n")
        print(f"  -> {path.relative_to(ROOT)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
