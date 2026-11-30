#!/usr/bin/env python
"""Build the YCB benchmark: the YCB assets and the four scenes of sim/envs/ycb_benchmark.

    env1_drawer_tray   articulated + rearrangement (the old env1 with YCB objects): banana handed over, strawberry
                       into the drawer, sugar box pushed, lemon and plum into the tray, tray carried by both arms
    env2_rearrange     rearrangement only: env1 without the drawer, six objects and the tray, one handover
    env3_jar_drawer    articulated: strawberry into a lidded jar, lid closed, jar into the drawer, drawer closed
    env4_peg_socket    assembly: one arm holds a socket while the other inserts its peg (square, then round);
                       an inserted peg is welded to its socket
    env6_push_tray     a pushable tray on the left (left arm only); lemon (left), apple and plum (right) into it

Each scene gets <env>.xml, <env>.yaml (armos config) and <env>.bind.json, which binds the nodes of the symbolic task
(projects/minimal/exec/envs.py) to bodies, sites and joints, with the hard-coded grasps.

YCB objects are the google_16k meshes of the YCB set. `--assets` rebuilds sim/assets/props/ycb from the YCB
download (http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com); each mesh is moved to its bounding-box centre
and, where needed, turned (banana: long axis along y; sugar box: lying flat, long axis along x), textures are
reduced to 768 px.

    ~/.venvs/armos_ws/bin/python sim/tools/build_ycb_envs.py             # the four scenes
    ~/.venvs/armos_ws/bin/python sim/tools/build_ycb_envs.py --assets    # download and rebuild the YCB assets first
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parents[1]
ASSETS = SIM / "assets"
YCB_DIR = ASSETS / "props" / "ycb"
SUITE = SIM / "envs" / "ycb_benchmark"
YCB_URL = "http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/{id}_google_16k.tgz"

Z = 0.95                                  # table top [m]
HOME = "0 0 0 -1.57079 0 1.57079 -0.7853"
BAR_GRIP = 0.045                          # a bar-like object (banana) is held this far from its middle [m]

# name: (YCB id, mass [kg] (fruits are heavier than the plastic originals: light bodies chatter in the gripper),
#        yaw-align the long horizontal axis to y, lay flat (z -> x))
YCB = {
    "banana": ("011_banana", 0.12, True, False),
    "strawberry": ("012_strawberry", 0.06, False, False),
    "lemon": ("014_lemon", 0.08, False, False),
    "peach": ("015_peach", 0.08, False, False),
    "pear": ("016_pear", 0.09, False, False),
    "plum": ("018_plum", 0.07, False, False),
    "apple": ("013_apple", 0.09, False, False),
    "ball": ("056_tennis_ball", 0.058, False, False),
    "sugar": ("004_sugar_box", 0.514, True, True),
}


# ------------------------------------------------------------------------------------------------ YCB assets
def _canonical(lines: list[str], align: bool, lay: bool):
    """OBJ lines with the vertices rotated and moved to the bounding-box centre; (lines, vertices)."""
    v = np.array([[float(x) for x in ln.split()[1:4]] for ln in lines if ln.startswith("v ")])
    R = np.eye(3)
    if align:                                         # principal horizontal axis -> +y
        xy = v[:, :2] - v[:, :2].mean(0)
        w, e = np.linalg.eigh(xy.T @ xy)
        ex, ey = e[:, -1]
        th = np.arctan2(ex, ey)
        R = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
    if lay:                                           # old z -> x, old x -> -z: the object lies on its large face
        R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]) @ R
    v = v @ R.T
    c = 0.5 * (v.min(0) + v.max(0))
    v -= c
    out, k = [], 0
    for ln in lines:
        if ln.startswith("v "):
            out.append("v %.6f %.6f %.6f\n" % tuple(v[k]))
            k += 1
        elif ln.startswith("vn "):
            n = R @ np.array([float(x) for x in ln.split()[1:4]])
            out.append("vn %.5f %.5f %.5f\n" % tuple(n))
        elif not ln.startswith(("mtllib", "usemtl")):
            out.append(ln)
    return out, v


def build_assets(source: Path | None, names=None):
    """sim/assets/props/ycb/<name>/{textured.obj, texture.png} and meta.json, from `source` (a folder of extracted
    YCB downloads, <id>/google_16k/...) or straight from the YCB server."""
    from PIL import Image
    meta = json.loads((YCB_DIR / "meta.json").read_text()) if names and (YCB_DIR / "meta.json").exists() else {}
    for name, (yid, mass, align, lay) in YCB.items():
        if names and name not in names:
            continue
        if source is not None:
            obj = (source / yid / "google_16k" / "textured.obj").read_text().splitlines(keepends=True)
            tex = (source / yid / "google_16k" / "texture_map.png").read_bytes()
        else:
            print(f"downloading {yid}", flush=True)
            raw = urllib.request.urlopen(YCB_URL.format(id=yid), timeout=120).read()
            with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
                obj = tf.extractfile(f"{yid}/google_16k/textured.obj").read().decode().splitlines(keepends=True)
                tex = tf.extractfile(f"{yid}/google_16k/texture_map.png").read()
        lines, v = _canonical(obj, align, lay)
        out = YCB_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "textured.obj").write_text("".join(lines))
        Image.open(io.BytesIO(tex)).convert("RGB").resize((768, 768), Image.LANCZOS).save(out / "texture.png",
                                                                                         optimize=True)
        half = 0.5 * (v.max(0) - v.min(0))
        info = {"ycb": yid, "mass": mass, "half": [round(float(x), 4) for x in half]}
        if name == "banana":                          # held near an end: the middle of the banana at +-BAR_GRIP
            ends = {}
            for key, s in (("+", BAR_GRIP), ("-", -BAR_GRIP)):
                sl = v[np.abs(v[:, 1] - s) < 0.006]
                c = 0.5 * (sl.min(0) + sl.max(0))
                ends[key] = [round(float(c[0]), 4), s, round(float(c[2]), 4)]
            info["grasp"] = {"type": "bar", "ends": ends, "tilt": 20.0}
        elif name == "sugar":
            info["grasp"] = None                      # 9 cm wide lying flat: wider than the hand opens, push only
        else:
            info["grasp"] = {"type": "top"}
        meta[name] = info
        print(f"{name:11s} {yid:16s} size cm {np.round(200 * half, 1)}")
    (YCB_DIR / "meta.json").write_text(json.dumps(meta, indent=1))


# ------------------------------------------------------------------------------------------------ XML pieces
HEAD = """<mujoco model="{name}">
{comment}
  <compiler autolimits="true" angle="radian" meshdir="../../assets" texturedir="../../assets" balanceinertia="true" />
  <include file="../../assets/robots/franka_panda/dual_panda_raised.xml" />
  <option timestep="0.002" impratio="10" integrator="implicitfast" noslip_iterations="3">
    <flag multiccd="enable" />
  </option>
  <size memory="80000000" />
  <visual>
    <global azimuth="160" elevation="-25" />
    <headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6" specular="0 0 0" />
    <rgba haze="0.15 0.25 0.35 1" />
  </visual>
  <statistic extent="1.6" center="0.45 0 1" />
  <default>
    <default class="ycb">
      <geom type="mesh" condim="6" friction="1.2 0.02 0.004" solref="0.005 1" solimp="0.95 0.99 0.001" />
    </default>
    <default class="part">
      <geom condim="4" friction="1.0 0.02 0.001" solref="0.005 1" solimp="0.95 0.99 0.001" />
    </default>
    <default class="tray">
      <geom type="box" condim="3" friction="1 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" rgba="0.55 0.4 0.25 1" />
    </default>
    <default class="slot">
      <site type="box" size="0.03 0.03 0.0005" rgba="0.3 0.6 0.9 0.5" />
    </default>
    <default class="goal">
      <site type="box" size="0.03 0.03 0.0005" rgba="0.2 0.8 0.3 0.5" />
    </default>
    <default class="mark">
      <site type="sphere" size="0.008" rgba="0 0 0 0" />
    </default>
  </default>
  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072" />
    <texture name="groundplane" type="2d" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" mark="edge" markrgb="0.8 0.8 0.8" width="300" height="300" />
    <material name="groundplane" texture="groundplane" texrepeat="5 5" texuniform="true" reflectance="0.2" />
    <material name="table" rgba="0.62 0.62 0.6 1" specular="0.3" shininess="0.5" />
{assets}  </asset>
{contact}{equality}  <worldbody>
    <light name="top" directional="true" pos="0 0 3.5" dir="0 0 -1" />
    <body name="floor">
      <geom name="floor" type="plane" size="0 0 0.05" material="groundplane" />
    </body>
    <body name="table" pos="0.685 0 0.475">
      <geom name="table" type="box" size="0.435 0.75 0.475" material="table" friction="1 0.005 0.0001" />
    </body>
{world}  </worldbody>
{keyframe}</mujoco>
"""

YAML = """# YCB benchmark scene '{name}' on the armos dual Panda, written by sim/tools/build_ycb_envs.py.
# Same schema as armos_sim/assets/franka_emika_panda/dual_franka.yaml.

scene_xml_path: {name}.xml
robot_xml_path: ../../assets/robots/franka_panda/dual_panda_raised.xml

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
    q_home: [0.000000, 0.000000, 0.000000, -1.570790, 0.000000, 1.570790, -0.785300]

  right:
    start_body:           right_link0
    ee_site:              right_attachment_site
    wrench_force_sensor:  right_ft_force
    wrench_torque_sensor: right_ft_torque
    q_home: [0.000000, 0.000000, 0.000000, -1.570790, 0.000000, 1.570790, -0.785300]
"""

PIECES = {"banana": 6}                    # curved meshes: collision from a chain of this many capsules along the
                                          # centreline (MuJoCo collides a mesh as its convex hull, which fills a
                                          # banana's curve; hull slices give poor contacts at their edges)


def capsule_chain(key: str, n: int) -> list[tuple]:
    """(from, to, radius) of n capsules along the mesh's centreline in y (slice centres; radius from the slices'
    thickness)."""
    v = np.array([[float(x) for x in ln.split()[1:4]]
                  for ln in (YCB_DIR / key / "textured.obj").read_text().splitlines() if ln.startswith("v ")])
    lo, hi = v[:, 1].min(), v[:, 1].max()
    ys = np.linspace(lo + 0.012, hi - 0.012, n + 1)
    pts, rad = [], []
    for y in ys:
        sl = v[np.abs(v[:, 1] - y) < 0.004]
        c = 0.5 * (sl.min(0) + sl.max(0))
        pts.append(np.array([c[0], y, c[2]]))
        rad.append(0.5 * min(np.ptp(sl[:, 0]), np.ptp(sl[:, 2])))
    return [(pts[i], pts[i + 1], 0.5 * (rad[i] + rad[i + 1])) for i in range(n)]


DRAWER_EXCLUDES = """    <exclude body1="drawer_unit" body2="drawer" />
    <exclude body1="drawer_unit" body2="drawer_frame/drawer_joint_middle/drawer_middle" />
    <exclude body1="drawer_unit" body2="drawer_frame/drawer_joint_top/drawer_top" />
"""
# The bottom drawer's body frame in the world while it is shut (unit at DRAWER_POS): origin, and its axes
# (local x = world z, local y = world y, local z = world -x; the drawer opens along world -x).
DRAWER_POS = "0.6393 0.275 0.198"
DRAWER_ORIGIN = np.array([0.8662, 0.0, 1.1089])
DRAWER_FLOOR = 1.0572                    # top of the drawer's floor [m]
DRAWER_RIM = 1.168                       # top of its walls [m]
PULL = 0.95                              # a drawer is pulled to this fraction of its travel (the executor's PULL)


def drawer_local(world) -> list:
    d = np.asarray(world, float) - DRAWER_ORIGIN
    return [round(float(x), 4) for x in (d[2], d[1], -d[0])]


def bar_axes(key: str, ends: dict) -> dict:
    """The local direction of a curved bar (the banana) at each grip point, in the object frame: the line through the
    centres of the mesh slices 1.5 cm on either side of it (horizontal). The grasp closes square to it; square to the
    overall long axis the fingers meet the curve at an angle and turn the banana (~20 deg) as they close."""
    v = np.array([[float(x) for x in ln.split()[1:4]]
                  for ln in (YCB_DIR / key / "textured.obj").read_text().splitlines() if ln.startswith("v ")])

    def centre(y):
        sl = v[np.abs(v[:, 1] - y) < 0.004]
        return 0.5 * (sl.min(0) + sl.max(0))
    out = {}
    for k, e in ends.items():
        d = centre(e[1] + 0.015) - centre(e[1] - 0.015)
        d[2] = 0.0
        out[k] = [round(float(x), 4) for x in d / np.linalg.norm(d)]
    return out


def fmt(v) -> str:
    return " ".join(f"{float(x):.5g}" for x in v)


def yaw_quat(deg: float) -> str:
    h = np.radians(deg) / 2
    return fmt([np.cos(h), 0, 0, np.sin(h)])


class Scene:
    """Collects the parts of one scene and its binding."""

    def __init__(self, name: str, comment: str):
        self.name, self.comment = name, comment
        self.meta = json.loads((YCB_DIR / "meta.json").read_text())
        self.assets, self.world, self.contact, self.equality = [], [], [], []
        self.bind = {"env": f"ycb_benchmark/{name}", "objects": {}, "regions": {}, "grasps": {}}
        self.qpos: dict = {}                 # joint -> initial qpos (keyframe)

    # ---------------------------------------------------------------- regions
    def surface(self, name, x, y, size=(0.03, 0.03), goal=False, radius=0.05):
        cls = "goal" if goal else "slot"
        self.world.append(f'    <site name="{name}" class="{cls}" pos="{fmt([x, y, Z])}" size="{fmt([*size, 0.0005])}" />\n')
        self.bind["regions"][name] = {"kind": "surface", "site": name, "radius": radius}

    def spot(self, name, x, y, goal=False):
        rgba = "0.2 0.8 0.3 0.3" if goal else "0.9 0.6 0.3 0.3"
        self.world.append(f'    <site name="{name}" class="slot" pos="{fmt([x, y, Z])}" size="0.08 0.15 0.0005" rgba="{rgba}" />\n')
        self.bind["regions"][name] = {"kind": "spot", "site": name}

    def air(self, name, x, y, z):
        self.world.append(f'    <site name="{name}" class="mark" pos="{fmt([x, y, z])}" />\n')
        self.bind["regions"][name] = {"kind": "air", "site": name}

    # ---------------------------------------------------------------- objects
    def ycb(self, name, key, x, y, yaw=0.0, z=0.0):
        """A YCB object standing at (x, y), its bottom z above the table top."""
        m = self.meta[key]
        if not any(f'mesh name="{key}"' in a for a in self.assets):
            self.assets.append(f'    <mesh name="{key}" file="props/ycb/{key}/textured.obj" />\n'
                               f'    <texture name="{key}" type="2d" file="props/ycb/{key}/texture.png" />\n'
                               f'    <material name="{key}" texture="{key}" specular="0.2" shininess="0.2" />\n')
        if key in PIECES:                    # textured mesh for show, capsules for contact (and mass)
            caps = capsule_chain(key, PIECES[key])
            geoms = (f'      <geom name="{name}_vis" type="mesh" mesh="{key}" material="{key}" contype="0" conaffinity="0" mass="0" />\n'
                     + "".join(f'      <geom name="{name}_c{i}" class="ycb" type="capsule" fromto="{fmt([*a, *b])}" size="{r:.4f}" '
                               f'mass="{m["mass"] / len(caps):.4f}" group="3" rgba="0.9 0.8 0.2 0.3" />\n'
                               for i, (a, b, r) in enumerate(caps)))
        else:
            geoms = f'      <geom name="{name}" class="ycb" mesh="{key}" material="{key}" mass="{m["mass"]}" />\n'
        self.world.append(f'    <body name="{name}" pos="{fmt([x, y, Z + z + m["half"][2] + 0.001])}" quat="{yaw_quat(yaw)}">\n'
                          f'      <freejoint name="{name}" />\n' + geoms + '    </body>\n')
        grasp = m["grasp"]
        if grasp is not None and grasp.get("type") == "bar":
            grasp = {**grasp, "axes": bar_axes(key, grasp["ends"])}
        self.bind["objects"][name] = {"body": name, "half": m["half"], "rest": m["half"][2], "grasp": grasp,
                                      "ycb": m["ycb"]}

    def tray(self, x, y, pushable=False):
        """The tray of the old env1: 16 x 30 cm base, 5 cm side walls, 6.6 cm end walls (pinched as handles).
        pushable: pushed along the table instead (env6); the fingers push its end wall 3 cm above the table."""
        self.world.append(f'''    <body name="tray" pos="{fmt([x, y, Z])}">
      <freejoint name="tray" />
      <geom name="tray_base" class="tray" size="0.08 0.15 0.006" pos="0 0 0.006" mass="0.15" />
      <geom name="tray_side_f" class="tray" size="0.006 0.15 0.025" pos="0.086 0 0.031" mass="0.04" />
      <geom name="tray_side_b" class="tray" size="0.006 0.15 0.025" pos="-0.086 0 0.031" mass="0.04" />
      <geom name="tray_end_l" class="tray" size="0.092 0.006 0.033" pos="0 0.156 0.033" mass="0.04" />
      <geom name="tray_end_r" class="tray" size="0.092 0.006 0.033" pos="0 -0.156 0.033" mass="0.04" />
      <site name="tray-in" class="mark" pos="0 0 0.012" />
      <site name="tray-gl" class="mark" pos="0 0.156 0.046" />
      <site name="tray-gr" class="mark" pos="0 -0.156 0.046" />
    </body>
''')
        self.bind["objects"]["tray"] = {"body": "tray", "half": None, "rest": 0.0, "grasp": None}
        if pushable:
            self.bind["objects"]["tray"].update(push_half=[0.092, 0.162, 0.033], push_z=0.03)
        # drop points (tray frame, relative to the site): each arm fills its own half, the inner point (near the
        # centre) first, so a single fruit does not lie against the end wall the hand pinches; the inner points are
        # staggered in x so both hands fit over the tray at once
        # pushable (env6): on the centre line (the fingers open along x: off it, an opening finger catches a side
        # wall and tips the tray up), each arm on its own half, 5 cm from the middle first, then 11 cm
        drops = ({"left": [[0.0, 0.05], [0.0, 0.11]], "right": [[0.0, -0.05], [0.0, -0.11]]} if pushable else
                 {"left": [[0.035, 0.04], [0.0, 0.105]], "right": [[-0.035, -0.04], [0.0, -0.105]]})
        self.bind["regions"]["tray-in"] = {
            "kind": "interior", "body": "tray", "site": "tray-in", "box": [[0, 0, 0.045], [0.078, 0.148, 0.045]],
            "drops": drops, "clear": 0.006}
        for g in () if pushable else ("tray-gl", "tray-gr"):           # pushed: no grasp points (a pushing hand
            self.bind["grasps"][g] = {"site": g, "body": "tray", "style": "pinch", "close": [0, 1, 0]}   # is not a grasp)

    def cabinet(self, travel: float, sites: dict, clear=0.008, single=False):
        """The drawer unit; its bottom drawer has the handle `drawer-h` and the interior `drawer-in`.
        sites: name -> world position while the drawer is OPEN (pulled to PULL * travel)."""
        tpl = (ASSETS / "props" / "drawer_unit" / "drawer_unit.xml.in").read_text()
        tpl = tpl[tpl.index("-->") + 4:]
        if single:                           # only the bottom drawer: no middle / top drawer over it (headroom)
            import re
            tpl = re.sub(r'      <body name="drawer_frame/drawer_joint_(middle|top)/.*?\n      </body>\n', "", tpl, flags=re.S)
        shift = np.array([PULL * travel, 0.0, 0.0])
        s = "".join(f'<site name="{n}" class="slot" pos="{fmt(drawer_local(np.asarray(p) + shift))}" size="0.0005 0.03 0.03" />'
                    for n, p in sites.items())
        self.world.append(tpl.replace("{POS}", DRAWER_POS).replace("{TRAVEL}", f"{travel:g}")
                          .replace("{STIFFNESS}", "0").replace("{FRICTION}", "1.5").replace("{SITES}", s))
        self.contact.append(DRAWER_EXCLUDES if not single else DRAWER_EXCLUDES.splitlines(True)[0])
        self.bind["objects"]["cab"] = {"body": "drawer_unit", "half": None, "rest": 0.0, "grasp": None}
        lo, hi = np.array([0.707, -0.176, DRAWER_FLOOR - 0.005]), np.array([1.049, 0.176, DRAWER_RIM + 0.03])
        c, h = drawer_local(0.5 * (lo + hi)), 0.5 * (hi - lo)
        self.bind["regions"]["drawer-in"] = {
            "kind": "interior", "body": "drawer", "site": "drawer-in", "box": [c, [float(h[2]), float(h[1]), float(h[0])]],
            "moves_with": "drawer-h", "clear": clear}
        self.bind["grasps"]["drawer-h"] = {"site": "drawer-h", "body": "drawer", "style": "bar", "joint": "drawer",
                                           "type": "slide", "travel": travel, "open_dir": [-1.0, 0.0, 0.0]}

    def cupboard(self, x, y, travel=0.43):
        """A low cupboard (fixed): 28 x 40 cm, 8 cm walls, a divider at its middle (two compartments, `shelf-l` on
        the +y side, `shelf-r` on the -y side, two places each), and a sliding top board on a slide joint along +y
        (it slides off towards the left arm, over the table). Its handle `shelf-h` is a fin in the middle of the board,
        pinched top-down with the fingers closing along x (the
        default yaw: a hand turned 90 degrees cannot then reach the side-on receiving pose of a handover). The board has no return spring."""
        H, wt = 0.08, 0.005
        walls = [("front", [-0.135, 0, 0.01 + H / 2], [wt, 0.20, H / 2]), ("back", [0.135, 0, 0.01 + H / 2], [wt, 0.20, H / 2]),
                 ("left", [0, 0.195, 0.01 + H / 2], [0.14, wt, H / 2]), ("right", [0, -0.195, 0.01 + H / 2], [0.14, wt, H / 2]),
                 ("div", [0, 0, 0.01 + H / 2], [0.13, 0.004, H / 2])]
        g = "".join(f'      <geom name="shelf_{n}" class="part" type="box" size="{fmt(sz)}" pos="{fmt(ps)}" rgba="0.55 0.42 0.3 1" />\n'
                    for n, ps, sz in walls)
        top = 0.01 + H
        self.world.append(f'''    <body name="shelf" pos="{fmt([x, y, Z])}">
      <geom name="shelf_floor" class="part" type="box" size="0.14 0.20 0.005" pos="0 0 0.005" rgba="0.5 0.38 0.27 1" />
{g}      <site name="shelf-l" class="mark" pos="0 0.097 0.01" />
      <site name="shelf-r" class="mark" pos="0 -0.097 0.01" />
      <body name="shelf_lid" pos="0 0 {top + 0.006:.4f}">
        <joint name="shelf_lid" type="slide" axis="0 1 0" range="0 {travel:g}" frictionloss="2" damping="5" armature="0.5" />
        <geom name="shelf_lid" class="part" type="box" size="0.145 0.2 0.005" rgba="0.82 0.72 0.55 1" mass="0.3" />
        <geom name="shelf_fin" class="part" type="box" size="0.004 0.035 0.02" pos="0 0 0.025" rgba="0.2 0.2 0.22 1" mass="0.02" />
        <site name="shelf-h" class="mark" pos="0 0 0.028" />
      </body>
    </body>
''')
        self.bind["objects"]["shelf"] = {"body": "shelf", "half": None, "rest": 0.0, "grasp": None}
        for r, sy in (("shelf-l", 1.0), ("shelf-r", -1.0)):
            # places in the compartment (site frame): each arm fills the one on its own side first
            self.bind["regions"][r] = {
                "kind": "interior", "body": "shelf", "site": r, "box": [[0, sy * 0.097, 0.01 + H / 2], [0.13, 0.091, H / 2 + 0.01]],
                "drops": {"left": [[0.0, 0.045], [0.0, -0.045]], "right": [[0.0, -0.045], [0.0, 0.045]]},
                "clear": 0.006}
        self.bind["grasps"]["shelf-h"] = {"site": "shelf-h", "body": "shelf_lid", "style": "pinch", "close": [1, 0, 0],
                                          "joint": "shelf_lid", "type": "slide", "travel": travel, "open_dir": [0.0, 1.0, 0.0]}

    def jar(self, x, y, yaw=0.0, open_=False):
        """A lidded jar: body 6.8 cm across, 8.6 cm tall, no handle. It is held from the side, around its body
        (fingers closing along x): high (6.6 cm) when picked up, low (3.4 cm) when taken in a handover, so two hands
        fit on it at once. The lid hangs on a short hinge at the rim (local +x) and swings a quarter turn towards
        local -y."""
        n, rm, hz = 12, 0.032, 0.041
        walls = ""
        for i in range(n):
            a = 2 * np.pi * i / n
            walls += (f'      <geom name="jar_w{i}" class="part" type="box" size="0.002 {rm * np.tan(np.pi / n) + 0.0015:.4f} {hz}" '
                      f'pos="{fmt([rm * np.cos(a), rm * np.sin(a), 0.004 + hz])}" quat="{yaw_quat(np.degrees(a))}" mass="0.01" rgba="0.75 0.8 0.85 1" />\n')
        top = 0.004 + 2 * hz
        self.world.append(f'''    <body name="jar" pos="{fmt([x, y, Z + 0.001])}" quat="{yaw_quat(yaw)}">
      <freejoint name="jar" />
      <geom name="jar_bottom" class="part" type="cylinder" size="0.034 0.002" pos="0 0 0.002" mass="0.05" rgba="0.75 0.8 0.85 1" />
{walls}      <geom name="jar_hinge" class="part" type="box" size="0.012 0.006 0.003" pos="{fmt([0.046, 0, top - 0.001])}" mass="0.004" rgba="0.2 0.2 0.22 1" />
      <site name="jar-in" class="mark" pos="0 0 0.004" />
      <site name="jar-pivot" class="mark" pos="{fmt([0.055, 0, top + 0.004])}" />
      <body name="jar_lid" pos="{fmt([0.055, 0, top + 0.004])}">
        <joint name="jar_lid" type="hinge" axis="0 0 1" range="0 1.5708" frictionloss="0.02" damping="0.01" armature="0.0005" />
        <geom name="jar_lid" class="part" type="cylinder" size="0.037 0.004" pos="-0.055 0 0.002" mass="0.015" rgba="0.85 0.3 0.25 1" />
        <geom name="jar_lid_arm" class="part" type="box" size="0.012 0.01 0.004" pos="-0.012 0 0.002" mass="0.003" rgba="0.85 0.3 0.25 1" />
        <geom name="jar_lid_knob" class="part" type="box" size="0.011 0.011 0.009" pos="-0.055 0 0.015" mass="0.006" rgba="0.2 0.2 0.22 1" />
        <site name="jar-lid" class="mark" pos="-0.055 0 0.015" />
      </body>
    </body>
''')
        if open_:
            self.qpos["jar_lid"] = [1.5708]
        self.bind["objects"]["jar"] = {"body": "jar", "half": None, "rest": 0.0,
                                       "grasp": {"type": "side", "at": [0.0, 0.0, 0.066], "receive_at": [0.0, 0.0, 0.034],
                                                 "close": [1, 0, 0]}}
        self.bind["regions"]["jar-in"] = {"kind": "interior", "body": "jar", "site": "jar-in",
                                          "box": [[0, 0, 0.045], [0.031, 0.031, 0.045]]}
        self.bind["grasps"]["jar-lid"] = {"site": "jar-lid", "body": "jar_lid", "style": "pinch", "close": [1, 0, 0],
                                          "joint": "jar_lid", "type": "hinge", "open": 1.5708, "pivot": "jar-pivot"}

    def holder(self, name, x, y):
        """A fixed ring on the table that the jar stands in (it keeps the jar still, as an assembly fixture)."""
        g = ""
        for i in range(12):
            a = 2 * np.pi * i / 12
            g += (f'      <geom name="{name}_w{i}" class="part" type="box" size="0.003 0.0115 0.006" '
                  f'pos="{fmt([0.041 * np.cos(a), 0.041 * np.sin(a), 0.006])}" quat="{yaw_quat(np.degrees(a))}" rgba="0.35 0.35 0.4 1" />\n')
        self.world.append(f'''    <body name="{name}" pos="{fmt([x, y, Z])}">
{g}      <site name="{name}-s1" class="slot" pos="0 0 0.0005" size="0.03 0.03 0.0005" />
    </body>
''')
        self.bind["objects"][name] = {"body": name, "half": None, "rest": 0.0, "grasp": None}
        self.bind["regions"][f"{name}-s1"] = {"kind": "slot", "body": name, "site": f"{name}-s1", "tol": 0.02}

    def socket(self, name, x, y, yaw, round_hole: bool, rgba: str, peg: str):
        """A socket: 5 cm body, 4 cm tall, a blind hole 2.4 cm wide and 3.5 cm deep, and a handle along local +y
        (pinched 10 cm from the hole, so the inserting hand has room over it)."""
        g = ""
        if round_hole:
            n, rm = 12, 0.0185
            g += f'      <geom name="{name}_bottom" class="part" type="cylinder" size="0.025 0.0025" pos="0 0 0.0025" mass="0.03" rgba="{rgba}" />\n'
            for i in range(n):
                a = 2 * np.pi * i / n
                g += (f'      <geom name="{name}_w{i}" class="part" type="box" size="0.0065 {0.012 * np.tan(np.pi / n) + 0.0036:.4f} 0.0175" '
                      f'pos="{fmt([rm * np.cos(a), rm * np.sin(a), 0.0225])}" quat="{yaw_quat(np.degrees(a))}" mass="0.012" rgba="{rgba}" />\n')
        else:
            g += f'      <geom name="{name}_bottom" class="part" type="box" size="0.025 0.025 0.0025" pos="0 0 0.0025" mass="0.03" rgba="{rgba}" />\n'
            for i, (px, py, sx, sy) in enumerate([(0.0185, 0, 0.0065, 0.025), (-0.0185, 0, 0.0065, 0.025),
                                                  (0, 0.0185, 0.012, 0.0065), (0, -0.0185, 0.012, 0.0065)]):
                g += (f'      <geom name="{name}_w{i}" class="part" type="box" size="{sx} {sy} 0.0175" pos="{px} {py} 0.0225" '
                      f'mass="0.035" rgba="{rgba}" />\n')
        self.world.append(f'''    <body name="{name}" pos="{fmt([x, y, Z + 0.001])}" quat="{yaw_quat(yaw)}">
      <freejoint name="{name}" />
{g}      <geom name="{name}_handle" class="part" type="box" size="0.006 0.05 0.012" pos="0 0.075 0.022" mass="0.04" rgba="0.2 0.2 0.22 1" />
      <site name="{name}-s1" class="mark" pos="0 0 0.005" />
    </body>
''')
        self.bind["objects"][name] = {"body": name, "half": None, "rest": 0.0,
                                      "grasp": {"type": "handle", "at": [0.0, 0.10, 0.022], "close": [1, 0, 0]}}
        self.equality.append(f'    <weld name="weld_{peg}" body1="{name}" body2="{peg}" active="false" solref="0.004 1" />\n')
        self.bind["regions"][f"{name}-s1"] = {"kind": "slot", "body": name, "site": f"{name}-s1", "depth": 0.035,
                                              "weld": f"weld_{peg}", "hand_close_local": [1, 0, 0]}

    def peg(self, name, x, y, round_peg: bool, rgba: str):
        shape = 'type="cylinder" size="0.01 0.045"' if round_peg else 'type="box" size="0.01 0.01 0.045"'
        self.world.append(f'''    <body name="{name}" pos="{fmt([x, y, Z + 0.046])}">
      <freejoint name="{name}" />
      <geom name="{name}" class="part" {shape} mass="0.06" friction="0.6 0.02 0.001" rgba="{rgba}" />
    </body>
''')
        self.bind["objects"][name] = {"body": name, "half": [0.01, 0.01, 0.045], "rest": 0.045,
                                      "grasp": {"type": "top", "at": [0.0, 0.0, 0.02], "close": [1, 0, 0]}}

    # ---------------------------------------------------------------- output
    def write(self):
        import mujoco
        SUITE.mkdir(parents=True, exist_ok=True)
        parts = dict(name=self.name, comment=self.comment, assets="".join(self.assets), world="".join(self.world),
                     contact=f"  <contact>\n{''.join(self.contact)}  </contact>\n" if self.contact else "",
                     equality=f"  <equality>\n{''.join(self.equality)}  </equality>\n" if self.equality else "")
        path = SUITE / f"{self.name}.xml"
        path.write_text(HEAD.format(keyframe="", **parts))
        m = mujoco.MjModel.from_xml_path(str(path))             # compile once for the keyframe of the props
        q = m.qpos0.copy()
        for j, v in self.qpos.items():
            adr = m.jnt_qposadr[m.joint(j).id]
            q[adr:adr + len(v)] = v
        for a in ("left", "right"):
            adr = m.jnt_qposadr[m.joint(f"{a}_joint1").id]
            q[adr:adr + 9] = [float(x) for x in HOME.split()] + [0.04, 0.04]
        key = (f'  <keyframe>\n    <key name="init"\n      qpos="{fmt(q)}"\n'
               f'      ctrl="{HOME} 255 {HOME} 255" />\n  </keyframe>\n')
        path.write_text(HEAD.format(keyframe=key, **parts))
        mujoco.MjModel.from_xml_path(str(path))
        (SUITE / f"{self.name}.yaml").write_text(YAML.format(name=self.name))
        (SUITE / f"{self.name}.bind.json").write_text(json.dumps(self.bind, indent=1))
        print(f"{self.name}: {m.nbody} bodies, {m.ngeom} geoms, {len(self.bind['objects'])} objects, "
              f"{len(self.bind['regions'])} regions, {len(self.bind['grasps'])} grasp points")


# ------------------------------------------------------------------------------------------------ the four scenes
def env1():
    s = Scene("env1_drawer_tray", """  <!-- YCB benchmark, env 1: articulated + rearrangement (the old optimality_benchmark env1 with YCB objects).
         banana      rf (right only) -> lg (left only), handed over at the mid-air point `mid`
         strawberry  l1 (left only) -> into the drawer, whose handle only the right arm reaches
         sugar box   lying flat, too wide to grasp: pushed from kz0 into kz
         lemon       into the tray, which both arms then carry from spot-l to spot-r
       The drawer has no return spring (the symbolic model has no self-closing joints): it stays where it is left.
       Written by sim/tools/build_ycb_envs.py; symbolic task: projects/minimal/exec/envs.py. -->""")
    s.surface("lg", 0.50, 0.55, (0.03, 0.11), goal=True)
    s.surface("l1", 0.56, 0.30)
    s.surface("l2", 0.70, 0.40)
    s.surface("rf", 0.40, -0.56, (0.03, 0.11))
    s.surface("r1", 0.66, -0.56)
    s.surface("kz0", 0.62, -0.40, (0.09, 0.05))
    s.surface("kz", 0.80, -0.40, (0.095, 0.055), goal=True)
    s.spot("spot-l", 0.36, 0.24)
    s.spot("spot-r", 0.36, -0.26, goal=True)
    s.air("mid", 0.36, 0.0, 1.25)
    s.tray(0.36, 0.24)
    s.cabinet(0.18, {"drawer-in": [0.58, 0.06, DRAWER_FLOOR]})      # nearer the drawer's front: the hand stays clear of the cabinet
    s.ycb("banana", "banana", 0.40, -0.56)
    s.ycb("strawberry", "strawberry", 0.56, 0.30)
    s.ycb("lemon", "lemon", 0.70, 0.40)
    s.ycb("sugar", "sugar", 0.62, -0.40)
    s.write()


def env2():
    s = Scene("env2_rearrange", """  <!-- YCB benchmark, env 2: rearrangement only (env1 without the drawer), five objects and the tray.
         banana      rf (right only) -> lg (left only), handed over at `mid` (the only handover)
         sugar box   pushed from kz0 into kz
         lemon, peach (left) and plum (right) into the tray; the tray carried from spot-l to spot-r
       Written by sim/tools/build_ycb_envs.py; symbolic task: projects/minimal/exec/envs.py. -->""")
    s.surface("lg", 0.50, 0.55, (0.03, 0.11), goal=True)
    s.surface("l1", 0.60, 0.32)
    s.surface("l2", 0.72, 0.44)
    s.surface("rf", 0.40, -0.56, (0.03, 0.11))
    s.surface("r1", 0.66, -0.56)
    s.surface("kz0", 0.62, -0.40, (0.09, 0.05))
    s.surface("kz", 0.80, -0.40, (0.095, 0.055), goal=True)
    s.spot("spot-l", 0.36, 0.24)
    s.spot("spot-r", 0.36, -0.26, goal=True)
    s.air("mid", 0.36, 0.0, 1.25)
    s.tray(0.36, 0.24)
    s.ycb("banana", "banana", 0.40, -0.56)
    s.ycb("lemon", "lemon", 0.60, 0.32)
    s.ycb("peach", "peach", 0.72, 0.44)
    s.ycb("plum", "plum", 0.66, -0.56)
    s.ycb("sugar", "sugar", 0.62, -0.40)
    s.write()


def env3():
    s = Scene("env3_jar_drawer", """  <!-- YCB benchmark, env 3: articulated. The jar stands open in a fixed holder on the left; the left arm puts the
       strawberry in and shuts the lid (the holder keeps the jar still), then hands the jar to the right arm at `mid`.
       The right arm, which alone reaches the drawer, opens it meanwhile, puts the jar in and shuts it.
         jar         8.6 cm tall, lid on a hinge at the rim (the symbolic model's screw joint: it needs the jar held
                     or standing in something fixed); held from the side, high, or low when taken in a handover
         strawberry  l1 (left only) -> into the jar
         drawer      handle and interior reached by the right arm only; 24 cm travel, no return spring; only the
                     bottom drawer of the unit (headroom for the jar)
       Written by sim/tools/build_ycb_envs.py; symbolic task: projects/minimal/exec/envs.py. -->""")
    s.surface("l1", 0.62, 0.42)
    s.air("mid", 0.36, 0.0, 1.22)
    s.holder("holder", 0.42, 0.30)
    s.cabinet(0.24, {"drawer-in": [0.56, -0.06, DRAWER_FLOOR]}, single=True)
    s.jar(0.42, 0.30, open_=True)
    s.ycb("strawberry", "strawberry", 0.62, 0.42)
    s.write()


def env4():
    s = Scene("env4_peg_socket", """  <!-- YCB benchmark, env 4: assembly. One arm holds a socket by its handle while the other inserts the peg;
       an inserted peg is welded to its socket (the executor switches the weld on). Twice, for two shapes; each
       assembled part is then put down on its own spot (gA on the right, gB on the left).
         sockA + pegsq   square hole / square peg; the peg starts on the left, so the right arm holds sockA
         sockB + pegrd   round hole / round peg; the peg starts on the right, so the left arm holds sockB
       Sockets and pegs are primitives (not in the YCB set).
       Written by sim/tools/build_ycb_envs.py; symbolic task: projects/minimal/exec/envs.py. -->""")
    s.surface("m1", 0.45, -0.02)
    s.surface("m2", 0.60, 0.02)
    s.surface("l1", 0.50, 0.40)
    s.surface("r1", 0.50, -0.40)
    s.surface("gA", 0.66, -0.30, goal=True)
    s.surface("gB", 0.66, 0.30, goal=True)
    s.socket("sockA", 0.45, -0.02, 180.0, False, "0.25 0.45 0.8 1", "pegsq")
    s.socket("sockB", 0.60, 0.02, 0.0, True, "0.85 0.55 0.15 1", "pegrd")
    s.peg("pegsq", 0.50, 0.40, False, "0.25 0.45 0.8 1")
    s.peg("pegrd", 0.50, -0.40, True, "0.85 0.55 0.15 1")
    s.write()


def env5():
    s = Scene("env5_sliding_shelf", """  <!-- YCB benchmark, env 5: articulated + rearrangement with a joint never seen in the YCB scenes: a low cupboard
       whose top board slides sideways (towards the left arm) instead of a drawer that is pulled out. The board
       gates both compartments; only the left arm reaches its handle; each arm reaches the compartment on its side.
         lemon l1 -> shelf-l, plum r1 -> shelf-r          on their own side
         strawberry l2 -> shelf-r, ball r2 -> shelf-l     across, via m1 / m2 (no handover point)
         peach                                            starts in shelf-l (two places each), must go to r2,
                                                          where the tennis ball stands
       The board starts and ends shut. Symbolically the board is a prismatic joint (like the drawer); it gates two
       regions (in training a joint gates one).
       Written by sim/tools/build_ycb_envs.py; symbolic task: projects/minimal/exec/envs.py (env5). -->""")
    s.surface("l1", 0.36, 0.30)
    s.surface("l2", 0.36, 0.46)
    s.surface("m1", 0.36, 0.07)
    s.surface("m2", 0.36, -0.07)
    s.surface("r1", 0.56, -0.38)
    s.surface("r2", 0.40, -0.46, goal=True)
    s.cupboard(0.64, 0.0)
    s.ycb("lemon", "lemon", 0.36, 0.30)
    s.ycb("strawberry", "strawberry", 0.36, 0.46)
    s.ycb("plum", "plum", 0.56, -0.38)
    s.ycb("ball", "ball", 0.40, -0.46)
    s.ycb("peach", "peach", 0.64, 0.097 + 0.045, z=0.01)
    s.write()


def env6():
    s = Scene("env6_push_tray", """  <!-- YCB benchmark, env 6: a pushable tray (too big to lift with one hand) on the left, where only the left arm
       reaches it; lemon on the left, apple and plum on the right; all three into the tray. The tray can be pushed
       along tl <-> tm (middle, both arms reach); a handover point `mid` is the other way across.
         tray        tl (left only), pushable to tm (both); its interior is reached by whoever reaches its spot
         lemon       l1 (left only) -> tray
         apple, plum r1, r2 (right only) -> tray
         free        l2 (left), r3 (right)
       Written by sim/tools/build_ycb_envs.py; symbolic task: projects/minimal/exec/envs.py (env6). -->""")
    s.surface("tl", 0.42, 0.30, (0.08, 0.15), radius=0.06)
    s.surface("tm", 0.42, 0.0, (0.08, 0.15), radius=0.06)
    s.surface("l1", 0.66, 0.40)
    s.surface("l2", 0.72, 0.18)
    s.surface("r1", 0.55, -0.40)
    s.surface("r2", 0.45, -0.50)
    s.surface("r3", 0.72, -0.20)
    s.air("mid", 0.36, 0.0, 1.25)
    s.tray(0.42, 0.30, pushable=True)
    s.ycb("lemon", "lemon", 0.66, 0.40)
    s.ycb("apple", "apple", 0.55, -0.40)
    s.ycb("plum", "plum", 0.45, -0.50)
    s.write()


def drawer_example():
    s = Scene("env5_drawer_example", """  <!-- YCB benchmark, the drawer running example of the paper (projects/minimal/tests/scenes.py: drawer).
       The table regions of scenes.table (l1, l2 left; m1 both; r1, r2 right; the air point mid), the drawer unit
       (three drawers; the bottom one is used) whose handle and interior only the right arm reaches, and one item on l1 (left only):
       the item must be handed over at mid, then placed in the drawer, which ends closed.
       Written by sim/tools/build_ycb_envs.py; symbolic task: projects/minimal/exec/envs.py (env5). -->""")
    s.surface("l1", 0.56, 0.36)
    s.surface("l2", 0.40, 0.46)
    s.surface("m1", 0.42, 0.0)
    s.surface("r1", 0.56, -0.36)
    s.surface("r2", 0.40, -0.46)
    s.air("mid", 0.36, 0.0, 1.22)
    s.cabinet(0.18, {"drawer-in": [0.58, -0.06, DRAWER_FLOOR]})      # the whole unit, as env1 (the item needs no headroom)
    s.ycb("strawberry", "strawberry", 0.56, 0.36)
    s.write()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", action="store_true", help="rebuild sim/assets/props/ycb first")
    ap.add_argument("--source", help="with --assets: folder of extracted YCB downloads (default: download)")
    ap.add_argument("--asset-names", nargs="*", help="with --assets: rebuild only these YCB objects (meta.json is merged)")
    ap.add_argument("--only", nargs="*", help="build only these scenes (env1 .. env6, drawer)")
    args = ap.parse_args()
    if args.assets:
        build_assets(Path(args.source) if args.source else None, args.asset_names)
    scenes = {"env1": env1, "env2": env2, "env3": env3, "env4": env4, "env5": env5, "drawer": drawer_example,
              "env6": env6}
    for name, build in scenes.items():
        if not args.only or name in args.only:
            build()


if __name__ == "__main__":
    main()
