#!/usr/bin/env python
"""Sanity-check every scene in sim/envs: compiles, loads through armos' YAML loader, and is physically at rest.

For each scene: load keyframe 'init', hold the arms at it (position targets = keyframe ctrl), let the props settle
for `--settle` s (RoboEval spawns some objects a few cm above their support), then simulate `--seconds` more and
report how far every free body moved after settling. A prop that slides, falls through or flies off shows up as
a large drift. Also reports initial penetrations deeper than 5 mm between different bodies of different owners
(robot vs. prop, prop vs. prop); overlaps inside one prop are ignored.

    python sim/tools/check_envs.py                  # all suites
    python sim/tools/check_envs.py roboeval/lift_pot
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

SIM = Path(__file__).resolve().parents[1]


def scenes(filters):
    for xml in sorted((SIM / "envs").glob("*/*.xml")):
        key = f"{xml.parent.name}/{xml.stem}"
        if not filters or any(f in key for f in filters):
            yield key, xml


def owner(model, geom: int) -> str:
    """Prop namespace ("kitchenpot") or arm ("left"/"right") a geom belongs to."""
    name = model.body(model.geom_bodyid[geom]).name
    return name.split("/")[0] if "/" in name else name.split("_")[0]


def check(xml: Path, seconds: float, settle: float):
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("init").id)
    mujoco.mj_forward(model, data)
    pen = [(model.body(model.geom_bodyid[c.geom1]).name, model.body(model.geom_bodyid[c.geom2]).name, -c.dist)
           for c in data.contact[:data.ncon] if c.dist < -0.005 and owner(model, c.geom1) != owner(model, c.geom2)]
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]

    def pos():
        return {j: data.qpos[model.jnt_qposadr[j]:model.jnt_qposadr[j] + 3].copy() for j in free}

    spawn = pos()
    for _ in range(int(settle / model.opt.timestep)):
        mujoco.mj_step(model, data)
    start = pos()
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    end = pos()
    drop = {model.joint(j).name: float(np.linalg.norm(start[j] - spawn[j])) for j in free}
    drift = {model.joint(j).name: float(np.linalg.norm(end[j] - start[j])) for j in free}
    return model, drop, drift, pen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filters", nargs="*")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--settle", type=float, default=0.5)
    ap.add_argument("--yaml", action="store_true", help="also load each scene's YAML through armos_sim's loader")
    args = ap.parse_args()
    bad = 0
    for key, xml in scenes(args.filters):
        try:
            model, drop, drift, pen = check(xml, args.seconds, args.settle)
        except Exception as e:                       # noqa: BLE001 - report and continue with the next scene
            print(f"FAIL {key}: {e}")
            bad += 1
            continue
        worst = max(drift.values(), default=0.0)
        flag = "ok  " if worst < 0.005 and not pen else "WARN"
        bad += flag != "ok  "
        print(f"{flag} {key}: nbody={model.nbody} ngeom={model.ngeom} nq={model.nq} nu={model.nu} | "
              f"settle {max(drop.values(), default=0.0) * 1000:.1f} mm in {args.settle:g} s, then max drift "
              f"{worst * 1000:.1f} mm over {args.seconds:g} s")
        for name, d in drift.items():
            if d >= 0.005:
                print(f"       drift {name}: {d * 1000:.1f} mm")
        for b1, b2, depth in pen[:6]:
            print(f"       penetration {b1} / {b2}: {depth * 1000:.1f} mm")
        if args.yaml:
            from armos_sim.model.loader import _RobotLoader
            _, arms, _ = _RobotLoader.from_yaml(xml.with_suffix(".yaml"))
            print(f"       armos loader: arms {sorted(arms)} base_world "
                  f"{ {k: a.base_world.round(3).tolist() for k, a in arms.items()} }")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
