"""Hardcoded recipes for the PerAct^2 benchmark tasks (sim/envs/peract2), built only from the skill silos.

World frame = RLBench's: table top at z = 0.752, the left arm's base at x = -0.24 facing +x, the right arm's at
x = 0.79 facing -x. Success checks follow RLBench's task files (rlbench/bimanual_tasks/*.py); its proximity
sensors are approximated by distances to their sites. PerAct^2 has no sampled initial states, so each iteration
jitters the task's free objects (+-2 cm, +-10 deg yaw, seeded).
"""

from __future__ import annotations

import numpy as np

from ..robot import BimanualRobot
from ..silos import (Close, Handover, MoveTo, Open, Parallel, Push, Sequence, SyncMoveTo, TcpMove)
from .common import DOWN, Task, above, body_box, frame, top_down
from .roboeval import APPROACH, pick, release

X, Y, Z = np.eye(3)
CLOSE = {"left": -Y, "right": Y}           # top-down finger axis that matches each arm's home wrist


def find(robot: BimanualRobot, suffix: str) -> str:
    """Full body name ending with `suffix` (RLBench paths are long)."""
    for b in range(robot.m.nbody):
        n = robot.m.body(b).name
        if n == suffix or n.endswith("/" + suffix):
            return n
    raise KeyError(suffix)


def jname(robot: BimanualRobot, suffix: str) -> str:
    for j in range(robot.m.njnt):
        n = robot.m.joint(j).name
        if n == suffix or n.endswith("/" + suffix):
            return n
    raise KeyError(suffix)


def top_grasp(arm: str, body: str, dz: float = 0.0, close=None):
    """Top-down grasp at the body's bounding-box centre (+ dz)."""
    def g(robot):
        lo, hi = body_box(robot, find(robot, body))
        return (lo + hi) / 2 + np.array([0.0, 0.0, dz]), top_down(CLOSE[arm] if close is None else close)
    return g


def lift(arm: str, dz: float, vel: float = 0.15):
    return MoveTo(arm, lambda rb: (above(rb.target[arm][0], dz), rb.target[arm][1]), lin_vel=vel)


def near(robot, body: str, site: str, tol: float) -> bool:
    return np.linalg.norm(robot.body_pose(find(robot, body))[0][:2] - robot.site_pos(site)[:2]) < tol


def nothing_grasped(robot) -> bool:
    return all(robot.d.joint(f"{a}_finger_joint1").qpos[0] > 0.035 for a in ("left", "right"))


# ---------------------------------------------------------------------------------------------- push_box
def push_box_plan(robot):
    """Both closed hands behind the 50 kg box (-y side) push it +y onto the target (sigma2 to the contact, sigma9)."""
    lo, hi = body_box(robot, "cube")
    tgt = robot.site_pos("target/success0")

    def behind(x):
        return lambda rb: (np.array([x, body_box(rb, "cube")[0][1] - 0.03, 0.80]), top_down(X))

    def arrived(rb):
        return robot.body_pose("cube")[0][1] >= tgt[1] - 0.01

    xl, xr = lo[0] + 0.08, hi[0] - 0.08
    return Sequence(
        Parallel(Close("left", 0.3), Close("right", 0.3)),
        SyncMoveTo(lambda rb: (above(behind(xl)(rb)[0], 0.12), top_down(X)),
                   lambda rb: (above(behind(xr)(rb)[0], 0.12), top_down(X))),
        SyncMoveTo(behind(xl), behind(xr), lin_vel=0.08),
        Push("both", Y, 0.8, arrived, lin_vel=0.06),
    )


def push_box_success(robot):
    return near(robot, "cube", "target/success0", 0.10)


# ---------------------------------------------------------------------------------------------- dual_push_buttons
def buttons_setup(robot):
    robot.info["btn0"] = [robot.qpos(jname(robot, f"target_button_joint{k}")) for k in (0, 1)]


def dual_push_buttons_plan(robot):
    """Right presses button 0, left button 1, together (sigma2), and keeps them pressed."""
    def over(k, dz):
        def g(rb):
            lo, hi = body_box(rb, find(rb, f"target_button_topPlate{k}"))
            return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + dz]), top_down(X)
        return g

    return Sequence(
        Parallel(Close("left", 0.3), Close("right", 0.3)),
        SyncMoveTo(over(1, 0.10), over(0, 0.10)),
        SyncMoveTo(over(1, -0.006), over(0, -0.006), lin_vel=0.03),
    )


def dual_push_buttons_success(robot):
    return all(abs(robot.qpos(jname(robot, f"target_button_joint{k}")) - robot.info["btn0"][k]) > 0.001
               for k in (0, 1))


# ---------------------------------------------------------------------------------------------- put_bottle_in_fridge
def put_bottle_in_fridge_plan(robot):
    """RLBench's split: right opens the top door (its handle from the front, RLBench's grasp waypoint) by turning about
    the hinge (sigma8), lets go and parks; left picks the bottle from the side (RLBench's waypoints), slides it onto
    the shelf of the top compartment (the success sensor is there), 6 cm deeper than RLBench's waypoint, and lets go.
    The fridge stands at 45 deg."""
    return Sequence(
        Open("right", 0.3),
        pick("right", lambda rb: site_pose(rb, "fridge_base/waypoint0/waypoint1", "right"), approach=0.08),
        HingeTurn("right", "top_joint", 1.4),
        release("right", back=0.06),
        park("right"),
        pick("left", lambda rb: site_pose(rb, "fridge_root/bottle/waypoint5", "left"), approach=0.08),
        lift("left", 0.30),
        MoveTo("left", lambda rb: (site_pose(rb, "fridge_base/waypoint7", "left")[0], rb.target["left"][1])),
        MoveTo("left", lambda rb: (site_pose(rb, "fridge_base/waypoint7/waypoint8", "left")[0]
                                   + 0.06 * rb.target["left"][1][:, 2], rb.target["left"][1]), lin_vel=0.06),
        release("left", back=0.15),
    )


def put_bottle_in_fridge_success(robot):
    p = robot.body_pose("fridge_root/bottle")[0]
    s = robot.site_pos("fridge_base/success")
    return np.linalg.norm(p[:2] - s[:2]) < 0.10 and s[2] < p[2] < s[2] + 0.15 and released(robot, "fridge_root/bottle")

# ---------------------------------------------------------------------------------------------- handover
def handover_plan(item: str):
    def plan(robot):
        def upper(rb):                    # giver: pads on the upper part, fingers across y
            lo, hi = body_box(rb, find(rb, item))
            return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] - 0.006]), top_down(Y)

        def lower(rb):                    # receiver: from +x, horizontal, on the lower part
            lo, hi = body_box(rb, find(rb, item))
            return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + 0.011]), frame(-X, Y)

        return Sequence(
            pick("left", upper, lift=0.20),
            Handover("left", "right", point=[0.27, 0.05, 1.0], receiver_grasp=lower),
        )
    return plan


def handover_success(item: str):
    def ok(robot):
        b = find(robot, item)
        return (robot.holding("right", b) and not robot.holding("left", b)
                and robot.body_pose(b)[0][2] >= 0.8)
    return ok


# ---------------------------------------------------------------------------------------------- straighten_rope
def straighten_rope_plan(robot):
    """Right picks the rope's head, left its tail; each carries its end onto its target (in parallel) and keeps
    holding it (released, the stretched rope pulls the ends back off the targets)."""
    def end(arm, piece):
        return top_grasp(arm, piece, dz=0.003)

    mid = (robot.site_pos("success_head") + robot.site_pos("success_tail")) / 2

    def to(arm, site, dz):
        def g(rb):                   # 1.5 cm inside the target: the targets are a full rope length apart
            s = rb.site_pos(site)
            p = s + 0.015 * (mid - s) / np.linalg.norm(mid - s)
            return np.array([p[0], p[1], 0.757 + dz]), rb.target[arm][1]
        return g

    def carry(arm, piece, site):
        return Sequence(pick(arm, end(arm, piece)), lift(arm, 0.05), MoveTo(arm, to(arm, site, 0.05)),
                        MoveTo(arm, to(arm, site, 0.0), lin_vel=0.05))

    return Parallel(carry("right", "head", "success_head"), carry("left", "tail", "success_tail"))


def straighten_rope_success(robot):
    return near(robot, "head", "success_head", 0.04) and near(robot, "tail", "success_tail", 0.04)


# ---------------------------------------------------------------------------------------------- sweep_to_dustpan
DUSTPAN_GRIP = 0.90      # z of the right hand on the dustpan's handle (the pan's top is at 0.844)
BROOM_GRIP = 0.10        # left hand: this far up the broom's handle from its head [m]


def sweep_plan(robot):
    """Right grips the dustpan's handle just above the pan and holds it there; left grips the broom low on its handle,
    lifts it off the table, sets its head down behind the dirt and sweeps the dirt into the pan (sigma9 with the
    broom as the tool). Both hands keep their orientation (RLBench's grasp orientations)."""
    broom = "broom_holder/broom"
    dirt = [find(robot, f"dirt{k}") for k in range(5)]

    def pan_handle(rb):
        return rb.d.geom("dustpan_handle").xpos * [1, 1, 0] + [0, 0, DUSTPAN_GRIP], frame(Y, -X)

    def broom_grip(rb):
        g = rb.d.geom(f"{broom}_0")
        axis = g.xmat.reshape(3, 3)[:, 2]
        bottom = g.xpos - rb.m.geom_size[g.id][2] * axis
        return bottom + BROOM_GRIP * axis, frame([0.0, 0.34, -0.94], X)

    def head_bottom(rb):
        g = rb.d.geom(f"{broom}_1")
        return g.xpos - [0, 0, rb.m.geom_size[g.id][2]]

    def head_to(xy, dz):              # TCP goal that puts the head's bottom centre at (xy, table + dz)
        def g(rb):
            p, R = rb.target["left"]
            return p + np.array([xy[0], xy[1], TABLE_Z + dz]) - head_bottom(rb), R
        return g

    cx = np.mean([robot.body_pose(n)[0][0] for n in dirt])
    behind = max(robot.body_pose(n)[0][1] for n in dirt) + 0.005 + 0.02 + robot.m.geom_size[robot.m.geom(f"{broom}_1").id][1]

    def swept(rb):
        return all(rb.body_pose(n)[0][1] < rb.d.geom("dustpan_floor").xpos[1] + 0.07 for n in dirt)

    def beside_pan(dz):               # come in from -y, clear of the dustpan's 60 cm pole (no collision avoidance)
        return lambda rb: (pan_handle(rb)[0] + np.array([0.0, -0.20, dz]), pan_handle(rb)[1])

    return Sequence(
        Parallel(Open("left", 0.3), Open("right", 0.3)),
        MoveTo("right", lambda rb: (np.array([0.50, -0.55, 1.20]), rb.target["right"][1])),
        MoveTo("right", beside_pan(0.10)),
        pick("right", pan_handle, approach=0.10),
        pick("left", broom_grip, approach=0.08),
        lift("left", 0.05, vel=0.08),
        MoveTo("left", head_to((cx, behind), 0.06)),
        MoveTo("left", head_to((cx, behind), 0.002), lin_vel=0.04),
        Push("left", -Y, 0.30, swept, lin_vel=0.06),
    )


def sweep_success(robot):
    s = robot.site_pos("Dustpan_4/success")
    return all(np.linalg.norm(robot.body_pose(find(robot, f"dirt{k}"))[0][:2] - s[:2]) < 0.10 for k in range(5))

# ---------------------------------------------------------------------------------------------- take_tray_out_of_oven
def oven_tray_plan(robot):
    """RLBench's split: right grasps the door's handle bar (fingers vertical, RLBench's grasp waypoint), swings the
    door down 1.2 rad about its hinge (sigma8; the door's friction holds it open), lets go and parks; left pinches
    the tray's front edge (RLBench's waypoint), pulls it out over the door, carries it clear and puts it on the
    table."""
    tray = "oven_boundary_root/oven/tray"
    out = -robot.site_pos("oven_boundary_root/oven/waypoint0/waypoint1") + robot.site_pos("oven_boundary_root/oven/waypoint0")
    out = (out - out[2] * Z) / np.linalg.norm(out - out[2] * Z)          # out of the oven, horizontal

    return Sequence(
        Open("right", 0.3),
        pick("right", lambda rb: site_pose(rb, "oven_boundary_root/oven/waypoint0/waypoint1", "right"), approach=0.10),
        HingeTurn("right", "oven_door_joint", -1.2, ang_vel=0.3),
        release("right", back=0.06),
        MoveTo("right", lambda rb: (np.array([0.70, -0.40, 1.25]), rb.target["right"][1])),
        Open("left", 0.3),
        pick("left", lambda rb: site_pose(rb, f"{tray}/waypoint5", "left"), approach=0.10),
        TcpMove("left", dp=(0.0, 0.0, -0.32), lin_vel=0.06),
        lift("left", 0.10, vel=0.06),
        MoveTo("left", lambda rb: (rb.target["left"][0] + 0.25 * out, rb.target["left"][1])),
        place("left", tray, lambda rb: (body_box(rb, tray)[0][:2] + body_box(rb, tray)[1][:2]) / 2,
              clearance=0.03, back=0.08),
    )


def oven_tray_success(robot):
    p = robot.body_pose("oven_boundary_root/oven/tray")[0]
    s = robot.site_pos("oven_boundary_root/oven/oven_base/oven_tray_joint/oven_tray/success")
    return np.linalg.norm(p[:2] - s[:2]) > 0.20 and released(robot, "oven_boundary_root/oven/tray")

# ================================================================ coordinated tasks of the fork (not in the paper)
TABLE_Z = 0.752


def site_pose(robot, site: str, arm: str):
    """An RLBench waypoint as a TCP pose (its tip = our TCP, z = approach, y = finger axis). The frame is turned
    180 deg about z if that brings the finger axis closer to the arm's current one (the gripper is symmetric)."""
    s = robot.d.site(site)
    p, R = s.xpos.copy(), s.xmat.reshape(3, 3).copy()
    if R[:, 1] @ robot.target[arm][1][:, 1] < 0.0:
        R[:, :2] *= -1.0
    return p, R


def at_site(site: str, arm: str, dz: float = 0.0):
    return lambda rb: (above(site_pose(rb, site, arm)[0], dz), site_pose(rb, site, arm)[1])


def place(arm: str, body: str, xy, clearance: float = 0.01, hover: float = 0.08, back: float = 0.08,
          floor: float = TABLE_Z, min_z: float = 0.0):
    """Carry the held `body` so its bounding-box centre is over `xy` (or robot -> xy), lower it until its bottom is
    `clearance` above `floor` (the TCP no lower than `min_z`: then it drops the rest), let go and retreat (sigma1,
    sigma1, sigma3, sigma8). The hand keeps its orientation."""
    def goal(dz):
        def g(rb):
            lo, hi = body_box(rb, find(rb, body))
            p, R = rb.target[arm]
            off = (lo + hi) / 2 - p
            q = xy(rb) if callable(xy) else xy
            return np.array([q[0] - off[0], q[1] - off[1],
                             max(floor + clearance - (lo[2] - p[2]), min_z) + dz]), R
        return g

    return Sequence(MoveTo(arm, goal(hover)), MoveTo(arm, goal(0.0), lin_vel=0.05), release(arm, back=back))


PARK = {"left": np.array([0.0, 0.25, 1.15]), "right": np.array([0.55, -0.25, 1.15])}


def park(arm: str):
    """sigma1 out of the other arm's way (no collision avoidance), keeping the hand's orientation."""
    return MoveTo(arm, lambda rb: (PARK[arm], rb.target[arm][1]))


class HingeTurn(TcpMove):
    """sigma8 about a hinge: rotate the grasping hand by `angle` [rad] about the joint's axis through its anchor."""

    def __init__(self, arm: str, joint: str, angle: float, ang_vel: float = 0.4):
        super().__init__(arm, ang_vel=ang_vel)
        self.joint, self.angle = joint, angle

    def start(self, robot):
        j = robot.m.joint(jname(robot, self.joint)).id
        self.drot = robot.target[self.arm][1].T @ (robot.d.xaxis[j] * self.angle)
        self.pivot_world = robot.d.xanchor[j].copy()
        super().start(robot)


def released(robot, *bodies: str) -> bool:
    """RLBench's NothingGrasped for these objects: no hand holds any of them (both fingers in contact)."""
    return not any(robot.holding(a, find(robot, b)) for a in ("left", "right") for b in bodies)


def bbox_near(robot, body: str, site: str, tol: float) -> bool:
    """Bounding-box centre of `body` within `tol` (xy) of `site`: stands in for RLBench's proximity sensor."""
    lo, hi = body_box(robot, find(robot, body))
    return np.linalg.norm((lo + hi)[:2] / 2 - robot.site_pos(site)[:2]) < tol


# ---------------------------------------------------------------------------------------------- coordinated_close_jar
def close_jar_plan(robot):
    """One jar (scaled to fit the hand). Left grasps the jar from the side and lifts it; right picks the lid from the
    top, sets it on the jar in the air, gives it a quarter turn (sigma8 about TCP z) and lets go; left puts the
    closed jar back down and lets go."""
    def jar_side(rb):
        lo, hi = body_box(rb, "jar0")
        return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + 0.045]), frame(X, Y)

    def lid_top(rb):
        lo, hi = body_box(rb, "jar_lid0")
        return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] - 0.008]), top_down(CLOSE["right"])

    def on_jar(dz):
        def g(rb):
            jlo, jhi = body_box(rb, "jar0")
            llo, lhi = body_box(rb, "jar_lid0")
            p, R = rb.target["right"]
            off = (llo + lhi) / 2 - p
            c = (jlo + jhi) / 2
            return np.array([c[0] - off[0], c[1] - off[1], jhi[2] + dz - (llo[2] - p[2])]), R
        return g

    held = np.array([0.20, 0.0, 1.00])                 # where left holds the jar while the lid goes on

    return Sequence(
        Parallel(Open("left", 0.3), Open("right", 0.3)),
        pick("left", jar_side, approach=0.10),
        MoveTo("left", lambda rb: (held, rb.target["left"][1])),
        pick("right", lid_top, lift=0.15),
        MoveTo("right", on_jar(0.05)),
        MoveTo("right", on_jar(0.0), lin_vel=0.03),
        TcpMove("right", drot=(0.0, 0.0, -np.pi / 2), ang_vel=0.6),
        release("right", back=0.10),
        park("right"),
        place("left", "jar0", lambda rb: rb.info["jar_xy"], clearance=0.005, back=0.10),
    )


def close_jar_setup(robot):
    lo, hi = body_box(robot, "jar0")
    robot.info["jar_xy"] = (lo[:2] + hi[:2]) / 2


def close_jar_success(robot):
    jlo, jhi = body_box(robot, "jar0")
    llo, lhi = body_box(robot, "jar_lid0")
    centred = np.linalg.norm((jlo + jhi)[:2] / 2 - (llo + lhi)[:2] / 2) < 0.015
    on_top = abs(llo[2] - jhi[2]) < 0.012
    standing = jlo[2] < TABLE_Z + 0.01
    return centred and on_top and standing and released(robot, "jar0", "jar_lid0")

# ---------------------------------------------------------------------------------------------- coordinated_put_item_in_drawer_right
DRAWER = "drawer_frame/drawer_joint_bottom/drawer_bottom"


def drawer_right_plan(robot):
    """Variation 0 (bottom drawer). Right grasps the handle bar (hand pointing +y, fingers vertical, TCP on the
    bar's axis: RLBench's anchor is 1 cm behind it), pulls the drawer 0.25 m open (sigma8) and holds it; left picks
    the item off the cabinet and places it in the pulled-out part of the drawer."""
    cabinet_front = robot.d.geom(f"{DRAWER}_7").xpos[1] - 0.0035     # front panel, closed = the cabinet's face

    def handle(rb):
        _, R = site_pose(rb, "drawer_frame/drawer_joint_bottom/drawer_bottom/waypoint_anchor_bottom", "right")
        return rb.d.geom(f"{DRAWER}_1").xpos.copy(), R

    def inside(rb):
        lo, hi = body_box(rb, DRAWER)
        return np.array([(lo[0] + hi[0]) / 2, (lo[1] + cabinet_front) / 2])

    return Sequence(
        Open("right", 0.3),
        pick("right", handle, approach=0.10),
        TcpMove("right", dp=(0.0, 0.0, -0.25), lin_vel=0.06),
        pick("left", top_grasp("left", "item"), lift=0.12),
        MoveTo("left", lambda rb: (np.array([*inside(rb), 1.35]), rb.target["left"][1])),
        place("left", "item", inside, clearance=0.015, floor=body_box(robot, DRAWER)[0][2] + 0.007),
    )


def drawer_right_success(robot):
    lo, hi = body_box(robot, DRAWER)
    p = robot.body_pose("item")[0]
    return bool(np.all(p[:2] > lo[:2]) and np.all(p[:2] < hi[:2]) and lo[2] < p[2] < hi[2] + 0.02)


# ---------------------------------------------------------------------------------------------- coordinated_take_shoes_out_of_box
SHOE_GOAL = {"shoe1": (0.27, 0.31), "shoe2": (0.27, 0.195)}    # either side of RLBench's success sensor (y 0.252)


SHOE_GRASP = {"shoe1": "shoe1/shoe1_visual/waypoint4", "shoe2": "shoe2/shoe2_visual/waypoint7/waypoint8"}


def shoe_heel(arm: str, shoe: str):
    """RLBench's grasp: top-down on the heel's back wall, fingers closing along the shoe (one inside the heel, one
    behind it), so the palm lies along the box. Across the shoe, the 20 cm palm lands on the box's rim."""
    return lambda rb: site_pose(rb, SHOE_GRASP[shoe], arm)


def take_shoes_plan(robot):
    """Left grasps the lid's free (+y) edge (hand pointing -y, fingers vertical), swings it 1.9 rad open about the
    hinge (sigma8 with pivot) and lets go; then right takes shoe2 and left shoe1 out onto the table."""
    lid = "box_base_0_/box_joint/box_lid"

    def lid_edge(rb):
        lo, hi = body_box(rb, lid)
        return np.array([(lo[0] + hi[0]) / 2, hi[1] - 0.025, (lo[2] + hi[2]) / 2]), frame(-Y, Z)

    return Sequence(
        Open("left", 0.3),
        pick("left", lid_edge, approach=0.08),
        HingeTurn("left", "box_joint", 1.9),
        release("left", back=0.08),
        park("left"),
        pick("right", shoe_heel("right", "shoe2"), lift=0.25),
        place("right", "shoe2", SHOE_GOAL["shoe2"], back=0.15),
        park("right"),
        pick("left", shoe_heel("left", "shoe1"), lift=0.25),
        place("left", "shoe1", SHOE_GOAL["shoe1"], back=0.15),
    )


def take_shoes_success(robot):
    # RLBench: both shoes in the 'success_out_box' sensor (volume not available: 0.10 m around it, on the table)
    return all(bbox_near(robot, s, "success_out_box", 0.10) and body_box(robot, s)[0][2] < TABLE_Z + 0.02
               for s in ("shoe1", "shoe2")) and released(robot, "shoe1", "shoe2")


# ---------------------------------------------------------------------------------------------- bimanual_set_the_table
def set_table_plan(robot):
    """RLBench's split: right sets the plate and the glass, left the fork, knife and spoon. Plate and cutlery stand
    in the holder: pinched at the top, lifted out, the hand turns 90 deg (sigma8) so they lie flat, and each is put
    down with its centre on its detector. The glass is carried upright."""
    def top(arm, body, dz=-0.022):
        def g(rb):
            lo, hi = body_box(rb, body)
            return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + dz]), top_down(CLOSE[arm])
        return g

    def flat(arm):          # turn about the hand's x from pointing down to pointing -y: the held object lies flat
        return TcpMove(arm, drot=(np.sign(CLOSE[arm] @ Y) * np.pi / 2, 0.0, 0.0), ang_vel=0.8)

    def lying(arm, body, min_z=TABLE_Z + 0.115):   # the hand's housing reaches 10.5 cm below the TCP once flat:
        return Sequence(lift(arm, 0.18), flat(arm),   # the cutlery is let go above the table, as RLBench does
                        place(arm, body, robot.site_pos(f"{body}_detector")[:2], clearance=0.006, min_z=min_z))

    def handle(arm, waypoint):      # RLBench's grasp waypoints: the cutlery's handle is off its bounding-box centre,
                                    # the plate leans 10 deg in its slot
        return lambda rb: site_pose(rb, waypoint, arm)

    return Sequence(
        pick("right", handle("right", "plate/waypoint0")), lying("right", "plate", min_z=0.0),
        park("right"),
        pick("left", handle("left", "fork/waypoint6")), lying("left", "fork"),
        pick("left", handle("left", "knife/waypoint12")), lying("left", "knife"),
        pick("left", handle("left", "spoon/waypoint18")), lying("left", "spoon"),
        park("left"),
        pick("right", handle("right", "glass/waypoint24"), lift=0.15),
        place("right", "glass", robot.site_pos("glass_detector")[:2], clearance=0.004),
    )


TABLE_MASS = {"plate": 0.30, "fork": 0.04, "knife": 0.04, "spoon": 0.04, "glass": 0.25}


def set_table_setup(robot):
    """RLBench's plate and cutlery weigh 1 g (its grasps attach kinematically): pinched by the stiff fingers they
    bounce the gripper into a chatter that never closes. Realistic masses instead (the glass: 1.75 kg -> 0.25 kg)."""
    for b, m in TABLE_MASS.items():
        robot.set_mass(b, m)


def detected(robot, body: str, site: str) -> bool:
    """RLBench's DetectedCondition: the object overlaps the proximity sensor's volume. The volumes are not exported, so:
    the sensor point lies inside the object's footprint (xy bounding box) and the object rests on the table."""
    lo, hi = body_box(robot, find(robot, body))
    s = robot.site_pos(site)
    return bool(np.all(lo[:2] <= s[:2]) and np.all(s[:2] <= hi[:2]) and lo[2] < TABLE_Z + 0.02)


def set_table_success(robot):
    items = ("plate", "fork", "knife", "spoon", "glass")
    return all(detected(robot, b, f"{b}_detector") for b in items) and released(robot, *items)


def T(name, plan, success, jitter=(), setup=None, notes="", timeout=60.0):
    return Task(name, f"peract2/{name}", plan, success, setup=setup or (lambda r: None), timeout=timeout,
                info={"jitter": list(jitter)}, notes=notes)


TASKS = [
    T("bimanual_push_box", push_box_plan, push_box_success, ["cube"]),
    T("bimanual_dual_push_buttons", dual_push_buttons_plan, dual_push_buttons_success, setup=buttons_setup),
    T("bimanual_put_bottle_in_fridge", put_bottle_in_fridge_plan, put_bottle_in_fridge_success,
      ["fridge_root/bottle"]),
    T("bimanual_handover_item", handover_plan("item0"), handover_success("item0")),
    T("bimanual_straighten_rope", straighten_rope_plan, straighten_rope_success),
    T("bimanual_sweep_to_dustpan", sweep_plan, sweep_success),
    T("bimanual_take_tray_out_of_oven", oven_tray_plan, oven_tray_success),
    # coordinated tasks of the fork, not in the paper (RLBench variation 0 where there are several)
    T("coordinated_close_jar", close_jar_plan, close_jar_success, ["jar0", "jar_lid0"], setup=close_jar_setup,
      notes="one jar, jar and lid at 75% scale (the jar was wider than the hand opens)"),
    T("coordinated_put_item_in_drawer_right", drawer_right_plan, drawer_right_success, ["item"]),
    T("coordinated_take_shoes_out_of_box", take_shoes_plan, take_shoes_success, timeout=120.0),
    T("bimanual_set_the_table", set_table_plan, set_table_success, ["glass"], setup=set_table_setup, timeout=180.0,
      notes="masses: plate 0.3 kg, cutlery 0.04 kg, glass 0.25 kg"),
]

_ = (Handover, Open, DOWN, APPROACH)
