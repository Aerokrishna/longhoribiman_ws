#!/usr/bin/env python
"""Import RoboEval's bimanual task scenes into sim/ as plain MJCF built around the armos dual Panda.

RoboEval (github.com/Robo-Eval/RoboEval) assembles every scene at runtime with `mojo`/dm_control. This script
builds each task once, exports the compiled MJCF with its assets, and rewrites it into:

    sim/envs/roboeval/<task>.xml            scene: props + arena, includes assets/robots/franka_panda/dual_panda.xml
    sim/envs/roboeval/<task>.yaml           armos config (same schema as armos_sim dual_franka.yaml)
    sim/envs/roboeval/init_states/<Variant>.npz   sampled initial prop states of every RoboEval variant
    sim/assets/props/<prop_type>/...        meshes and textures, de-duplicated across tasks

RoboEval's own robot is removed and the armos dual Panda is included in its place. RoboEval mounts the two arms
at (0, +-0.3, 0.6) relative to the robot base, facing +x. Each scene is shifted by -(robot base position), so
the arms sit at (0, +-0.3, 0.6) in every task (dual_panda.xml); in PackBox RoboEval raises the base by 0.2 m, so
there the floor ends up at z = -0.2. Cameras are dropped.

Needs a separate venv with RoboEval and its pinned deps (mujoco 3.3.3, dm_control 1.0.31, mojo), not the armos
venv:

    python3.10 -m venv /path/venv && /path/venv/bin/pip install "numpy==1.26.*" mujoco==3.3.3 dm_control==1.0.31 \
        pyquaternion mujoco_utils pyyaml safetensors==0.3.3 imageio git+https://github.com/helen9975/mojo.git \
        git+https://github.com/wpumacay/Gymnasium.git@roboeval git+https://github.com/Robo-Eval/roboeval-metrics.git
    /path/venv/bin/pip install --no-deps -e /path/RoboEval      # with thirdparty/mujoco_menagerie checked out
    env -u PYTHONPATH MUJOCO_GL=egl /path/venv/bin/python sim/tools/import_roboeval.py --samples 100
"""

import argparse
import importlib
import json
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from dm_control import mjcf

from roboeval.action_modes import JointPositionActionMode
from roboeval.envs.props.prop import Prop
from roboeval.robots.configs.panda import BimanualPanda

SIM = Path(__file__).resolve().parents[1]
ENV_DIR = SIM / "envs" / "roboeval"
PROPS_DIR = SIM / "assets" / "props"
ROBOT_XML = "../../assets/robots/franka_panda/dual_panda.xml"   # relative to ENV_DIR

# scene name -> (module, [base class, variants...]). Variants that share the base scene's structure only get an
# init_states file; a variant with different props gets its own scene.
TASKS = {
    "lift_pot": ("roboeval.envs.lift_pot",
                 ["LiftPot", "LiftPotPosition", "LiftPotOrientation", "LiftPotPositionAndOrientation"]),
    "stack_two_blocks": ("roboeval.envs.manipulation",
                         ["StackTwoBlocks", "StackTwoBlocksPosition", "StackTwoBlocksOrientation",
                          "StackTwoBlocksPositionAndOrientation"]),
    "cube_handover": ("roboeval.envs.manipulation",
                      ["CubeHandover", "CubeHandoverPosition", "CubeHandoverOrientation",
                       "CubeHandoverPositionAndOrientation", "VerticalCubeHandover"]),
    "rotate_valve": ("roboeval.envs.rotate_utility_objects",
                     ["RotateValve", "RotateValvePosition", "RotateValvePositionAndOrientation"]),
    "pack_box": ("roboeval.envs.pack_objects",
                 ["PackBox", "PackBoxPosition", "PackBoxOrientation", "PackBoxPositionAndOrientation"]),
    "lift_tray": ("roboeval.envs.lift_tray",
                  ["LiftTray", "LiftTrayPosition", "LiftTrayOrientation", "LiftTrayPositionAndOrientation"]),
    "drag_over_and_lift_tray": ("roboeval.envs.lift_tray", ["DragOverAndLiftTray"]),
}

ROBOT_PREFIX = "panda nohand_"
ROBOT_BASE = "invisible_base"
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
# RoboEval's commanded arm pose at reset (keyframe 'home' of its panda_nohand_modified.xml), the same in every task.
# The joint positions read back after reset are not used: in some tasks (LiftTray) RoboEval's floating base gets
# knocked during reset and the arms are deflected.
HOME_Q = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]
REF_ATTRS = ("joint", "joint1", "joint2", "body", "body1", "body2", "site", "tendon", "geom1", "geom2",
             "objname", "refname", "actuator", "class", "childclass", "mesh", "material", "texture")


def snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def make_env(cls):
    env = cls(action_mode=JointPositionActionMode(absolute=True, floating_base=False),
              robot_cls=BimanualPanda, render_mode=None)
    return env


def prop_namespaces(env) -> dict:
    """namespace -> (instance name, prop type folder) for every prop the env holds."""
    out = {}
    for attr, val in vars(env).items():
        if attr.startswith("_"):
            continue
        items = list(val) if isinstance(val, (list, tuple)) else [val]
        for i, item in enumerate(items):
            if isinstance(item, Prop):
                ns = item.body.mjcf.full_identifier.split("/")[0]
                inst = attr if len(items) == 1 else f"{attr.rstrip('s')}_{i}"
                out.setdefault(ns, (inst, snake(type(item).__name__)))
    for item in getattr(env._preset, "_props", []):
        ns = item.body.mjcf.full_identifier.split("/")[0]
        out.setdefault(ns, (ns, snake(type(item).__name__)))
    return out


def rename_fn(ns_map: dict):
    pairs = sorted(((ns, inst) for ns, (inst, _) in ns_map.items() if ns != inst), key=lambda p: -len(p[0]))

    def rename(name: str) -> str:
        for ns, inst in pairs:
            if name == ns or name.startswith(ns + "/"):
                return inst + name[len(ns):]
        return name
    return rename


def is_robot(name) -> bool:
    return bool(name) and (name.startswith(ROBOT_PREFIX) or name == ROBOT_BASE)


def robot_state(env):
    """RoboEval's home arm pose keyed by armos joint names, and the robot base position in RoboEval's world."""
    q = {f"{side}_{j}": v for side in ("left", "right") for j, v in zip(ARM_JOINTS, HOME_Q)}
    # Nominal base pose from the MJCF (the floating base sags a little after reset, and model.body_pos is 0).
    base = np.array(env._mojo.root_element.mjcf.find("body", ROBOT_BASE).pos, dtype=float)
    return q, base


def prop_joint_state(env, rename, offset) -> dict:
    """Non-robot joint qpos after reset, keyed by renamed joint name, free joints shifted into the sim frame."""
    m, d = env._mojo.model, env._mojo.data
    out = {}
    for i in range(m.njnt):
        jbody = m.body(m.jnt_bodyid[i]).name
        name = m.joint(i).name
        if is_robot(name) or is_robot(jbody) or jbody == ROBOT_BASE:
            continue
        adr = m.jnt_qposadr[i]
        if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            q = d.qpos[adr:adr + 7].copy()
            q[:3] -= offset
        elif m.jnt_type[i] == mujoco.mjtJoint.mjJNT_BALL:
            q = d.qpos[adr:adr + 4].copy()
        else:
            q = d.qpos[adr:adr + 1].copy()
        key = rename(name) if name else f"{rename(jbody)}#joint"
        out[key] = q
    return out


def strip_robot(root: ET.Element) -> None:
    wb = root.find("worldbody")
    for el in list(wb):
        if el.tag == "body" and el.get("name") == ROBOT_BASE:
            wb.remove(el)
    for parent in list(root.iter()):
        for el in list(parent):
            if el.tag == "camera" or el.tag == "keyframe":
                parent.remove(el)
            elif is_robot(el.get("name")) or any(is_robot(el.get(a)) for a in REF_ATTRS):
                parent.remove(el)


def prune_assets(root: ET.Element) -> None:
    """Drop meshes/materials/textures nothing references."""
    asset = root.find("asset")
    if asset is None:
        return
    while True:
        used = set()
        for el in root.iter():
            if el.tag in ("mesh", "material", "texture") and el in list(asset):
                if el.tag == "material" and el.get("texture"):
                    used.add(("texture", el.get("texture")))
                continue
            for a, kind in (("mesh", "mesh"), ("material", "material"), ("texture", "texture")):
                if el.get(a):
                    used.add((kind, el.get(a)))
        removed = False
        for el in list(asset):
            if el.tag in ("mesh", "material", "texture") and el.get("name") and (el.tag, el.get("name")) not in used:
                if el.tag == "texture" and el.get("type") == "skybox":
                    continue
                asset.remove(el)
                removed = True
        if not removed:
            return


def shift_world(root: ET.Element, offset) -> None:
    wb = root.find("worldbody")
    for el in wb:
        if el.tag in ("body", "geom", "site", "light", "frame"):
            pos = np.array([float(v) for v in el.get("pos", "0 0 0").split()])
            pos -= offset
            el.set("pos", " ".join(f"{v:.6g}" for v in pos))


def place_free_bodies(root: ET.Element, state: dict) -> None:
    """Write each free body's reset pose into the XML so the scene loads in the base variant's initial state."""
    wb = root.find("worldbody")
    for el in wb:
        if el.tag != "body":
            continue
        fj = el.find("freejoint")
        if fj is None:
            jt = [j for j in el.findall("joint") if j.get("type") == "free"]
            fj = jt[0] if jt else None
        if fj is None:
            continue
        key = fj.get("name") or f"{el.get('name')}#joint"
        if key not in state:
            continue
        q = state[key]
        for a in ("euler", "axisangle", "xyaxes", "zaxis"):
            el.attrib.pop(a, None)
        el.set("pos", " ".join(f"{v:.6g}" for v in q[:3]))
        el.set("quat", " ".join(f"{v:.6g}" for v in q[3:7]))


def move_assets(root: ET.Element, export_dir: Path, ns_map: dict) -> None:
    """Move exported mesh/texture files into assets/props/<type>/ and point the XML at them."""
    ns_type = {inst: typ for _, (inst, typ) in ns_map.items()}
    asset = root.find("asset")
    for el in asset if asset is not None else []:
        f = el.get("file")
        if not f:
            continue
        owner = el.get("name", "").split("/")[0] if "/" in el.get("name", "") else ""
        folder = ns_type.get(owner) or re.sub(r"_\d+$", "", owner) or "arena"
        src = export_dir / f
        stem, ext = Path(f).stem, Path(f).suffix
        clean = re.sub(r"-[0-9a-f]{40}$", "", stem)
        dst_dir = PROPS_DIR / folder
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{clean}{ext}"
        if dst.exists() and dst.read_bytes() != src.read_bytes():
            dst = dst_dir / f"{stem}{ext}"          # name clash with different content: keep the content hash
        if not dst.exists():
            shutil.copyfile(src, dst)
        el.set("file", str(dst.relative_to(SIM / "assets")))


def finish_xml(root: ET.Element, task: str, variants) -> None:
    comp = root.find("compiler")
    comp.set("meshdir", "../../assets")
    comp.set("texturedir", "../../assets")
    root.set("model", task)
    inc = ET.Element("include", file=ROBOT_XML)
    root.insert(list(root).index(comp) + 1, inc)
    root.insert(0, ET.Comment(
        f" RoboEval task '{task}' (variants: {', '.join(variants)}). Generated by sim/tools/import_roboeval.py:"
        " RoboEval props and arena, armos dual Panda, robot base at the origin. "))


def keyframe_xml(xml_path: Path, robot_q: dict, prop_state: dict) -> None:
    """Append keyframe 'init' (robot at RoboEval's reset pose, grippers open, props at reset state)."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    qpos = model.qpos0.copy()
    for name, v in {**robot_q, **{f"{s}_finger_joint{k}": 0.04 for s in ("left", "right") for k in (1, 2)}}.items():
        qpos[model.jnt_qposadr[model.joint(name).id]] = v
    for name, v in prop_state.items():
        if "#" in name:
            continue
        j = model.joint(name)
        qpos[model.jnt_qposadr[j.id]:model.jnt_qposadr[j.id] + len(v)] = v
    ctrl = np.zeros(model.nu)
    for i in range(model.nu):
        a = model.actuator(i).name
        if a.endswith("actuator8"):
            ctrl[i] = 255.0
        elif a.startswith(("left_actuator", "right_actuator")):
            side, k = a.split("_actuator")
            ctrl[i] = robot_q[f"{side}_joint{k}"]
    text = xml_path.read_text()
    key = ('  <keyframe>\n    <key name="init"\n      qpos="' + " ".join(f"{v:.6g}" for v in qpos) +
           '"\n      ctrl="' + " ".join(f"{v:.6g}" for v in ctrl) + '"/>\n  </keyframe>\n</mujoco>')
    xml_path.write_text(text.replace("</mujoco>", key))
    mujoco.MjModel.from_xml_path(str(xml_path))


def yaml_text(task: str, robot_q: dict) -> str:
    def q(side):
        return "[" + ", ".join(f"{robot_q[f'{side}_{j}']:.6f}" for j in ARM_JOINTS) + "]"
    return f"""# RoboEval task '{task}' on the armos dual Panda (generated by sim/tools/import_roboeval.py).
# Same schema as armos_sim/assets/franka_emika_panda/dual_franka.yaml; load with
# armos_sim.CyRoSimulator / _RobotLoader.from_yaml. q_home = RoboEval's reset arm pose.

scene_xml_path: {task}.xml
robot_xml_path: {ROBOT_XML}

# Franka Hand: tendon actuator, ctrl 0..255 (closed..open)
grippers:
  left:  left_actuator8
  right: right_actuator8
gripper_closed: 0.0
gripper_open:   255.0

stereo_left_yaw_motor:  null
stereo_right_yaw_motor: null

actuation: torque

physics:
  timestep: 0.002
  decimation:
    control: 5
    admittance: 2

arms:
  left:
    start_body:           left_link0
    ee_site:              left_attachment_site
    wrench_force_sensor:  left_ft_force
    wrench_torque_sensor: left_ft_torque
    q_home: {q('left')}

  right:
    start_body:           right_link0
    ee_site:              right_attachment_site
    wrench_force_sensor:  right_ft_force
    wrench_torque_sensor: right_ft_torque
    q_home: {q('right')}
"""


def structure(env) -> tuple:
    m = env._mojo.model
    return tuple(sorted(m.body(i).name for i in range(m.nbody) if not is_robot(m.body(i).name)))


def build_scene(task: str, cls, variants, robot_q, base_offset, ns_map, env) -> None:
    rename = rename_fn(ns_map)
    state = prop_joint_state(env, rename, base_offset)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        mjcf.export_with_assets(env._mojo.root_element.mjcf, str(tmp), out_file_name="scene.xml")
        text = (tmp / "scene.xml").read_text()
        for ns in sorted(ns_map, key=len, reverse=True):
            inst = ns_map[ns][0]
            if inst != ns:
                text = text.replace(f'"{ns}/', f'"{inst}/')
        root = ET.fromstring(text)
        strip_robot(root)
        prune_assets(root)
        shift_world(root, base_offset)
        place_free_bodies(root, state)
        move_assets(root, tmp, ns_map)
        finish_xml(root, task, variants)
        ET.indent(root, "  ")
        xml_path = ENV_DIR / f"{task}.xml"
        xml_path.write_text(ET.tostring(root, encoding="unicode") + "\n")
    keyframe_xml(xml_path, robot_q, state)
    (ENV_DIR / f"{task}.yaml").write_text(yaml_text(task, robot_q))


def sample_states(cls, n: int, rename, out: Path) -> dict:
    env = make_env(cls)
    rows = []
    for seed in range(n):
        env.reset(seed=seed)
        _, base = robot_state(env)
        rows.append(prop_joint_state(env, rename, base))
    env.close()
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(out, **arrays)
    spread = {k: float(np.ptp(v[:, :3], axis=0).max()) if v.shape[1] == 7 else float(np.ptp(v)) for k, v in arrays.items()}
    return {"file": str(out.relative_to(ENV_DIR)), "samples": n, "joints": list(arrays), "max_spread": spread}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=100, help="initial states sampled per variant (seeds 0..n-1)")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    args = ap.parse_args()
    (ENV_DIR / "init_states").mkdir(parents=True, exist_ok=True)
    index_path = ENV_DIR / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}

    for task in args.tasks:
        module, names = TASKS[task]
        mod = importlib.import_module(module)
        base_cls = getattr(mod, names[0])
        env = make_env(base_cls)
        env.reset(seed=0)
        ns_map = prop_namespaces(env)
        rename = rename_fn(ns_map)
        robot_q, base_offset = robot_state(env)
        base_struct = structure(env)
        scenes = {task: [names[0]]}
        build_scene(task, base_cls, names, robot_q, base_offset, ns_map, env)
        env.close()

        variants = {}
        for name in names:
            cls = getattr(mod, name)
            venv_ = make_env(cls)
            venv_.reset(seed=0)
            scene = task
            if structure(venv_) != base_struct:
                scene = f"{task}__{snake(name)}"
                v_ns = prop_namespaces(venv_)
                v_q, v_off = robot_state(venv_)
                build_scene(scene, cls, [name], v_q, v_off, v_ns, venv_)
                scenes[scene] = [name]
                rename_v = rename_fn(v_ns)
            else:
                rename_v = rename
                if name != names[0]:
                    scenes[task].append(name)
            venv_.close()
            variants[name] = {"scene": scene,
                              **sample_states(cls, args.samples, rename_v,
                                              ENV_DIR / "init_states" / f"{name}.npz")}
            print(f"{task}: {name} -> {scene}")
        index[task] = {"source": f"RoboEval {module}", "scenes": scenes, "variants": variants,
                       "props": {inst: typ for inst, typ in ns_map.values()},
                       "robot_base_in_roboeval_world": [float(v) for v in base_offset]}
        index_path.write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
