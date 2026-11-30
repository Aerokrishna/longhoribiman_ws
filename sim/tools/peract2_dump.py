#!/usr/bin/env python
"""Dump PerAct^2 (bimanual RLBench) CoppeliaSim scenes to JSON + mesh arrays. Stage 1 of the PerAct^2 import.

The bimanual RLBench fork (github.com/markusgrotz/RLBench) stores every task as a CoppeliaSim model
(rlbench/task_ttms/<task>.ttm) that is loaded into the base scene rlbench/task_design_bimanual.ttt (table, floor,
walls, two Pandas). This script asks a running CoppeliaSim (ZMQ remote API) to load the base scene, then each task
model, and writes for every object: its tree position, world pose, and

    shapes   static / respondable / visible, mass and inertia, colour, primitive type and size, triangle mesh
             (compound shapes are ungrouped into their parts)
    joints   type, limits, position, dynamic control mode, spring and friction parameters
    dummies  pose (RLBench demo waypoints, spawn anchors)
    proximity sensors  bounding box of the sensing volume (RLBench success detectors)

to <out>/<name>.json and <out>/<name>.npz. Stage 2 (import_peract2.py) turns these into MJCF.

    cd CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04 && tail -f /dev/null | ./coppeliaSim.sh -H &   # ZMQ server, port 23000
    python sim/tools/peract2_dump.py --ttm-dir RLBench/rlbench/task_ttms --base RLBench/rlbench/task_design_bimanual.ttt \
        --out /tmp/peract2_dump

Needs `pip install coppeliasim-zmqremoteapi-client numpy`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

TASKS = [
    # PerAct^2 benchmark (13)
    "bimanual_push_box", "bimanual_lift_ball", "bimanual_dual_push_buttons", "bimanual_pick_plate",
    "bimanual_put_item_in_drawer", "bimanual_put_bottle_in_fridge", "bimanual_handover_item",
    "bimanual_handover_item_easy", "bimanual_pick_laptop", "bimanual_straighten_rope", "bimanual_sweep_to_dustpan",
    "bimanual_lift_tray", "bimanual_take_tray_out_of_oven",
    # extra bimanual tasks in the fork
    "bimanual_set_the_table", "coordinated_close_jar", "coordinated_lift_stick", "coordinated_put_item_in_drawer_right",
    "coordinated_take_shoes_out_of_box", "handover_item_medium", "left_open_drawer", "right_open_drawer",
    "unimanual_push_single_button_left", "unimanual_push_single_button_right",
]
ROBOT = "/DualPanda"
# Visual meshes CoppeliaSim 4.10 never returns from getShapeMesh (the plate in pick_plate / set_the_table, a very
# dense mesh): dumped without a mesh; stage 2 shows the shape's collision geometry instead.
SKIP_MESH = ("plate_visual",)
ARENA_KEEP = ("/workspace", "/diningTable", "/ResizableFloor_5_25", "/Wall")


class Dumper:
    def __init__(self, sim, verbose: bool = False):
        self.sim = sim
        self.verbose = verbose
        self.meshes = {}
        self.types = {sim.sceneobject_shape: "shape", sim.sceneobject_joint: "joint", sim.sceneobject_dummy: "dummy",
                      sim.sceneobject_proximitysensor: "proximity_sensor", sim.sceneobject_forcesensor: "force_sensor"}

    def pose(self, h, rel=-1):
        return [float(v) for v in self.sim.getObjectPose(h, rel)]

    def bbox(self, h):
        s = self.sim
        return [s.getObjectFloatParam(h, getattr(s, f"objfloatparam_objbbox_{k}"))
                for k in ("min_x", "min_y", "min_z", "max_x", "max_y", "max_z")]

    def mesh(self, h) -> str:
        v, idx, _ = self.sim.getShapeMesh(h)
        key = f"m{len(self.meshes)}"
        self.meshes[f"{key}_v"] = np.asarray(v, dtype=np.float32).reshape(-1, 3)
        self.meshes[f"{key}_f"] = np.asarray(idx, dtype=np.int32).reshape(-1, 3)
        return key

    def shape_part(self, h) -> dict:
        s = self.sim
        flags, prim, dims = s.getShapeGeomInfo(h)
        try:
            _, rgb = s.getShapeColor(h, None, s.colorcomponent_ambient_diffuse)
        except Exception:                                    # noqa: BLE001 - compound: no single colour
            rgb = [0.7, 0.7, 0.7]
        skip = s.getObjectAlias(h, 0) in SKIP_MESH
        return {"handle": h, "alias": s.getObjectAlias(h, 2), "pose": self.pose(h), "pure": bool(flags & 2),
                "convex": bool(flags & 4), "primitive": int(prim), "dims": [float(x) for x in dims],
                "rgb": [float(x) for x in rgb], "mesh": None if skip else self.mesh(h), "bbox": self.bbox(h),
                "visible_layers": int(s.getObjectInt32Param(h, s.objintparam_visibility_layer))}

    def ungroup(self, h) -> list:
        parts = []
        for p in self.sim.ungroupShape(h):
            flags, _, _ = self.sim.getShapeGeomInfo(p)
            parts.extend(self.ungroup(p) if flags & 1 else [p])
        return parts

    def obj(self, h) -> dict:
        s = self.sim
        t = self.types.get(s.getObjectType(h), str(s.getObjectType(h)))
        parent = s.getObjectParent(h)
        d = {"handle": h, "alias": s.getObjectAlias(h, 2), "name": s.getObjectAlias(h, 0), "type": t,
             "parent": parent, "pose": self.pose(h)}
        if t == "shape":
            flags, _, _ = s.getShapeGeomInfo(h)
            inertia, tf = s.getShapeInertia(h)
            d.update(static=bool(s.getObjectInt32Param(h, s.shapeintparam_static)),
                     respondable=bool(s.getObjectInt32Param(h, s.shapeintparam_respondable)),
                     respondable_mask=int(s.getObjectInt32Param(h, s.shapeintparam_respondable_mask)),
                     mass=float(s.getShapeMass(h)), inertia=[float(x) for x in inertia],
                     inertia_frame=[float(x) for x in tf], compound=bool(flags & 1))
            # Collision compounds are split into their (convex) parts. Visual compounds stay one merged mesh:
            # ungrouping a large merged visual mesh (the plate in pick_plate / set_the_table) never returns.
            parts = self.ungroup(h) if flags & 1 and d["respondable"] else [h]
            d["parts"] = [self.shape_part(p) for p in parts]
        elif t == "joint":
            spherical = s.getJointType(h) == s.joint_spherical_subtype
            cyclic, interval = (True, [0.0, 0.0]) if spherical else s.getJointInterval(h)
            mode, _ = s.getJointMode(h)
            d.update(joint_type=int(s.getJointType(h)), cyclic=bool(cyclic), interval=[float(x) for x in interval],
                     position=0.0 if spherical else float(s.getJointPosition(h)), mode=int(mode),
                     dyn_ctrl=int(s.getObjectInt32Param(h, s.jointintparam_dynctrlmode)),
                     dyn_ctrl_spherical=spherical)
            if not spherical:                                # motor parameters do not exist on ball joints
                d.update(motor_enabled=bool(s.getObjectInt32Param(h, s.jointintparam_motor_enabled)),
                         kc_k=float(s.getObjectFloatParam(h, s.jointfloatparam_kc_k)),
                         kc_c=float(s.getObjectFloatParam(h, s.jointfloatparam_kc_c)),
                         max_force=float(s.getJointTargetForce(h)),
                         target_velocity=float(s.getJointTargetVelocity(h)),
                         target_position=float(s.getJointTargetPosition(h)))
            if spherical:
                q = [s.getObjectFloatParam(h, getattr(s, f"jointfloatparam_spherical_q{k}")) for k in "xyzw"]
                d["spherical_quat"] = [float(v) for v in q] if None not in q else [0.0, 0.0, 0.0, 1.0]
        elif t == "proximity_sensor":
            d["bbox"] = self.bbox(h)
        return d

    def tree(self, root) -> list:
        # Read every object before ungrouping anything: ungrouping adds shapes to the tree.
        handles = list(self.sim.getObjectsInTree(root, self.sim.handle_all, 0))
        out = []
        for h in handles:
            if self.verbose:
                print(f"  {self.sim.getObjectAlias(h, 2)}", flush=True)
            out.append(self.obj(h))
        return out


def robot_layout(sim) -> dict:
    out = {}
    for side in ("left", "right"):
        arm = f"{ROBOT}/Panda_{side}Arm"
        joints = [sim.getObject(f"{arm}/Panda_{side}Arm_joint{i}") for i in range(1, 8)]
        out[side] = {"joint1_pose": [float(v) for v in sim.getObjectPose(joints[0], -1)],
                     "q": [float(sim.getJointPosition(j)) for j in joints]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ttm-dir", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True, help="task_design_bimanual.ttt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--verbose", action="store_true", help="print every object as it is read")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sim = RemoteAPIClient().require("sim")

    sim.loadScene(str(args.base.resolve()))
    dumper = Dumper(sim)
    arena = []
    top = [h for h in sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0) if sim.getObjectParent(h) == -1]
    for h in top:
        if sim.getObjectAlias(h, 2).startswith(ARENA_KEEP):
            arena.extend(dumper.tree(h))
    layout = robot_layout(sim)
    (args.out / "_arena.json").write_text(json.dumps({"objects": arena, "robot": layout}, indent=1))
    np.savez_compressed(args.out / "_arena.npz", **dumper.meshes)
    print(f"arena: {len(arena)} objects, robot joint1 poses "
          f"{ {k: [round(x, 3) for x in v['joint1_pose']] for k, v in layout.items()} }")

    for task in args.tasks:
        sim.loadScene(str(args.base.resolve()))
        if args.verbose:
            print(f"loading {task}", flush=True)
        base = sim.loadModel(str((args.ttm_dir / f"{task}.ttm").resolve()))
        dumper = Dumper(sim, args.verbose)
        objects = dumper.tree(base)
        (args.out / f"{task}.json").write_text(json.dumps({"task": task, "objects": objects}, indent=1))
        np.savez_compressed(args.out / f"{task}.npz", **dumper.meshes)
        print(f"{task}: {len(objects)} objects, {len(dumper.meshes) // 2} meshes")


if __name__ == "__main__":
    main()
