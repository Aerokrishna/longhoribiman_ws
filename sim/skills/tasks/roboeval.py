"""Hardcoded recipes for the RoboEval tasks (sim/envs/roboeval), built only from the skill silos.

Success checks follow RoboEval's `_success` (envs/*.py), with heights converted into the sim frame (robot base at
the origin). Grasp poses are computed from the objects' actual poses when each skill starts.
"""

from __future__ import annotations

import numpy as np
from armos_core.math.so3 import rot_to_rotvec

from ..robot import BimanualRobot
from ..silos import (Close, Handover, MoveTo, Open, Parallel, Sequence, SpatialSync, SyncMoveTo, TcpMove)
from .common import (DOWN, Task, above, axis_closest, body_points, facing, frame, top_down)

APPROACH = 0.10


def pick(arm: str, grasp, approach: float = APPROACH, lift: float = 0.0):
    """sigma1 pre-grasp -> sigma1 grasp -> sigma3 close -> (sigma8 lift along world z). `grasp`: robot -> (p, R)."""

    def pre(robot):
        p, R = grasp(robot)
        return p - approach * R[:, 2], R

    steps = [MoveTo(arm, pre), MoveTo(arm, grasp, lin_vel=0.08), Close(arm)]
    if lift:
        steps.append(MoveTo(arm, lambda r: (above(r.target[arm][0], lift), r.target[arm][1])))
    return Sequence(*steps)


def release(arm: str, back: float = APPROACH):
    """sigma3 open -> sigma8 retreat along the hand's -z."""
    return Sequence(Open(arm), TcpMove(arm, dp=(0.0, 0.0, -back)))


# LiftPot
POT = "kitchenpot/base"


def pot_handle(side: str):
    """Horizontal grasp on the pot handle on `side` (+y left, -y right): the hand points radially inwards at the
    handle, fingers close vertically on its 2.6 cm thickness."""
    sign = 1.0 if side == "left" else -1.0

    def g(robot):
        p, R = robot.body_pose(POT)
        out = axis_closest(R, [0.0, sign, 0.0])               # radial direction of this handle
        out = out - out[2] * np.array([0.0, 0.0, 1.0])
        out /= np.linalg.norm(out)
        return p + 0.232 * out + np.array([0.0, 0.0, 0.040]), frame(-out, [0.0, 0.0, 1.0])
    return g


def lift_pot_plan(robot):
    l, r = pot_handle("left"), pot_handle("right")

    def pre(g):
        return lambda rb: (g(rb)[0] - APPROACH * g(rb)[1][:, 2], g(rb)[1])

    return Sequence(
        SyncMoveTo(pre(l), pre(r)),
        SyncMoveTo(l, r, lin_vel=0.08),
        Parallel(Close("left"), Close("right")),
        SpatialSync(delta=([0.0, 0.0, 0.15], [0.0, 0.0, 0.0])),
    )


def lift_pot_success(robot):
    p, R = robot.body_pose(POT)
    tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
    return (p[2] >= robot.info["pot_z0"] + 0.10 and tilt < 20.0 and robot.holding("left", "kitchenpot")
            and robot.holding("right", "kitchenpot") and not robot.contacts("kitchenpot", "cabinet"))


def lift_pot_setup(robot):
    robot.info["pot_z0"] = robot.body_pose(POT)[0][2]


# ---------------------------------------------------------------------------------------------- LiftTray
TRAY = "breakfast_tray/wood_tray"
TRAY_END = 0.266        # end-wall centre from the tray origin along its long axis [m]
TRAY_TOP = 0.097        # end-wall top above the tray origin [m]


def tray_end(side: str):
    """Top-down pinch on the tray's end wall on `side` (+y left, -y right), fingers across the wall."""
    sign = 1.0 if side == "left" else -1.0

    def g(robot):
        p, R = robot.body_pose(TRAY)
        u = axis_closest(R, [0.0, sign, 0.0])
        return p + TRAY_END * u + np.array([0.0, 0.0, TRAY_TOP - 0.025]), top_down(facing(u, [0.0, 1.0, 0.0]))
    return g


def lift_tray_plan(robot):
    l, r = tray_end("left"), tray_end("right")
    return Sequence(
        SyncMoveTo(lambda rb: (above(l(rb)[0], APPROACH), l(rb)[1]), lambda rb: (above(r(rb)[0], APPROACH), r(rb)[1])),
        SyncMoveTo(l, r, lin_vel=0.08),
        Parallel(Close("left"), Close("right")),
        SpatialSync(delta=([0.0, 0.0, 0.15], [0.0, 0.0, 0.0])),
    )


def tray_setup(robot):
    robot.set_mass(TRAY, 1.5)     # RoboEval's mesh-volume mass (34 kg / 24 kg) is beyond two Pandas
    robot.info["tray_z0"] = robot.body_pose(TRAY)[0][2]


def lift_tray_success(robot):
    held = robot.holding("left", "breakfast_tray") and robot.holding("right", "breakfast_tray")
    return held and not robot.contacts("breakfast_tray", "table") and \
        robot.body_pose(TRAY)[0][2] >= robot.info["tray_z0"] + 0.05


# ---------------------------------------------------------------------------------------------- DragOverAndLiftTray
def drag_over_plan(robot):
    """The tray starts on the left counter, beyond the right arm's reach: the left arm drags it 0.40 m towards
    the right (over the gap between the counters), lets go, then both arms lift it."""
    l, r = tray_end("left"), tray_end("right")
    near = tray_end("right")                      # the end nearest the robot centre, grasped by the left arm

    def left_on_near(robot):
        p, R = near(robot)
        return p, top_down(facing(R[:, 1], [0.0, 1.0, 0.0]))

    return Sequence(
        pick("left", left_on_near),
        MoveTo("left", lambda rb: (rb.target["left"][0] + np.array([0.0, -0.40, 0.0]), rb.target["left"][1]),
               lin_vel=0.08),
        release("left"),
        SyncMoveTo(lambda rb: (above(l(rb)[0], APPROACH), l(rb)[1]), lambda rb: (above(r(rb)[0], APPROACH), r(rb)[1])),
        SyncMoveTo(l, r, lin_vel=0.08),
        Parallel(Close("left"), Close("right")),
        SpatialSync(delta=([0.0, 0.0, 0.15], [0.0, 0.0, 0.0])),
    )


def drag_over_success(robot):
    held = robot.holding("left", "breakfast_tray") and robot.holding("right", "breakfast_tray")
    return held and not robot.contacts("breakfast_tray", "table") and \
        not robot.contacts("breakfast_tray", "target_table") and \
        robot.body_pose(TRAY)[0][2] >= robot.info["tray_z0"] + 0.05


# ---------------------------------------------------------------------------------------------- CubeHandover
ROD = "cube/cube"
ROD_GRIP = 0.05          # grasp points from the rod centre along its long axis [m]
ROD_TILT = np.radians(20.0)   # each hand leans away from the rod centre (keeps the two wrists apart)


def rod_grasp(sign: float):
    """Grasp at centre + sign * ROD_GRIP * axis (axis = the rod's long axis, pointing +y), fingers across the rod,
    approach from above tilted towards the rod centre."""

    def g(robot):
        p, R = robot.body_pose(ROD)
        ax = axis_closest(R, [0.0, 1.0, 0.0])
        across = facing(np.cross(ax, [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0])
        z = DOWN - sign * np.tan(ROD_TILT) * ax
        return p + sign * ROD_GRIP * ax, frame(z, across)
    return g


def cube_handover_plan(robot):
    return Sequence(
        pick("right", rod_grasp(-1.0), lift=0.15),
        Handover("right", "left", point=[0.45, -ROD_GRIP, 1.15], receiver_grasp=rod_grasp(+1.0)),
    )


def cube_handover_success(robot):
    return robot.holding("left", "cube") and not robot.holding("right", "cube")


# ---------------------------------------------------------------------------------------------- StackTwoBlocks
def block_grasp(name: str):
    def g(robot):
        p, R = robot.body_pose(f"{name}/cube")
        return p + np.array([0.0, 0.0, 0.005]), top_down(facing(axis_closest(R, [1.0, 0.0, 0.0])))
    return g


def stack_two_blocks_plan(robot):
    """Each arm picks the block on its side (left = larger y); the left arm puts its block down in the middle,
    the right arm stacks its block on it."""
    blocks = sorted(("block_0", "block_1"), key=lambda b: robot.body_pose(f"{b}/cube")[0][1])
    right_b, left_b = blocks
    robot.info["stack"] = (right_b, left_b)                    # (top, bottom)
    middle = np.array([0.50, 0.06])

    def place_left(robot):
        p, R = robot.target["left"]
        return np.array([middle[0], middle[1], p[2]]), R

    def over_middle(dz):
        def g(robot):
            pb, _ = robot.body_pose(f"{left_b}/cube")
            return above(pb, 0.04 + dz + 0.005), robot.target["right"][1]
        return g

    return Sequence(
        Parallel(pick("left", block_grasp(left_b), lift=0.10), pick("right", block_grasp(right_b), lift=0.15)),
        MoveTo("left", place_left),
        MoveTo("left", lambda rb: (above(rb.target["left"][0], -0.095), rb.target["left"][1]), lin_vel=0.05),
        release("left", back=0.15),
        MoveTo("left", lambda rb: (np.array([0.40, 0.40, 1.15]), rb.target["left"][1])),   # out of the way
        MoveTo("right", over_middle(0.08)),
        MoveTo("right", over_middle(0.0), lin_vel=0.04),
        release("right"),
    )


def stack_two_blocks_success(robot):
    top, bottom = robot.info["stack"]
    held = any(robot.holding(a, b) for a in ("left", "right") for b in ("block_0", "block_1"))
    return (robot.contacts(bottom, "table") and robot.contacts(top, bottom)
            and not robot.contacts(top, "table") and not held)


# ---------------------------------------------------------------------------------------------- RotateValve
def valve_grasp(k: int):
    """Top-down grasp across the whole hand wheel (6.2 cm), TCP on the valve axis."""

    def g(robot):
        p, _ = robot.body_pose(f"valve_{k}/valve")
        return np.array([p[0], p[1], p[2] + 0.005]), top_down([1.0, 0.0, 0.0])
    return g


def rotate_valve_plan(robot):
    """Each arm grabs its valve and turns it 0.3 rad counter-clockwise (sigma8: rotation about the TCP z, which
    points down: -0.3 rad in the TCP frame)."""
    def turn(arm, k):
        return Sequence(pick(arm, valve_grasp(k)), TcpMove(arm, drot=(0.0, 0.0, -0.3)), release(arm))
    right_k, left_k = sorted((0, 1), key=lambda k: robot.body_pose(f"valve_{k}/valve")[0][1])   # by side
    return Parallel(turn("right", right_k), turn("left", left_k))


def rotate_valve_setup(robot):
    robot.info["valve_q0"] = [robot.qpos(f"valve_{k}/Revolute") for k in (0, 1)]


def rotate_valve_success(robot):
    return all(abs(robot.qpos(f"valve_{k}/Revolute") - robot.info["valve_q0"][k]) >= 0.10 for k in (0, 1))


# ---------------------------------------------------------------------------------------------- PackBox
FLAPS = {"right": ("packing_box/link_0", "packing_box/joint_0"), "left": ("packing_box/link_1", "packing_box/joint_1")}


def flap_geometry(robot, arm):
    """(hinge point, hinge axis, outward plate direction, plate normal pointing up, far-edge point) of a flap."""
    body, joint = FLAPS[arm]
    j = robot.m.joint(joint).id
    anchor, axis = robot.d.xanchor[j].copy(), robot.d.xaxis[j].copy()
    pts = body_points(robot, body)
    rel = pts - anchor
    rel -= np.outer(rel @ axis, axis)                          # perpendicular to the hinge
    out = rel[np.argmax(np.linalg.norm(rel, axis=1))]
    reach = np.linalg.norm(out)
    out /= reach
    n = np.cross(axis, out)
    n *= np.sign(n[2]) if n[2] != 0 else 1.0
    mid = anchor + axis * float(np.mean(pts @ axis) - anchor @ axis)
    return mid, axis, out, n, mid + (reach - 0.03) * out


def flap_grasp(arm):
    """Pinch the flap 3 cm in from its outer edge: hand pointing at the hinge, fingers across the plate."""
    def g(robot):
        _, _, out, n, edge = flap_geometry(robot, arm)
        return edge, frame(-out, n)
    return g


def close_flap(arm):
    """sigma8: rotate the grasped flap about its hinge (pivot) by -q, which brings its joint to 0."""
    _, joint = FLAPS[arm]

    class _Close(TcpMove):
        def start(self, robot):
            mid, axis, _, _, _ = flap_geometry(robot, arm)
            R0 = robot.target[arm][1]
            self.drot = R0.T @ (axis * -robot.qpos(joint))
            self.pivot_world = mid
            super().start(robot)

    return _Close(arm, ang_vel=0.4)


def pack_box_plan(robot):
    """Both arms pinch their flap and swing it about its hinge to q = 0, then keep holding it there: q = 0
    leans outwards, so a released flap falls back open (RoboEval only checks the joint angles)."""
    def side(arm):
        return Sequence(pick(arm, flap_grasp(arm), approach=0.08), close_flap(arm))
    return Parallel(side("right"), side("left"))


def pack_box_success(robot):
    return all(abs(robot.qpos(j)) < 0.1 for _, j in FLAPS.values())


TASKS = [
    Task("lift_pot", "roboeval/lift_pot", lift_pot_plan, lift_pot_success,
         variant="LiftPotPositionAndOrientation", setup=lift_pot_setup),
    Task("lift_tray", "roboeval/lift_tray", lift_tray_plan, lift_tray_success,
         variant="LiftTrayPositionAndOrientation", setup=tray_setup, notes="tray mass set to 1.5 kg"),
    Task("drag_over_and_lift_tray", "roboeval/drag_over_and_lift_tray", drag_over_plan, drag_over_success,
         variant="DragOverAndLiftTray", setup=tray_setup, notes="tray mass set to 1.5 kg"),
    Task("cube_handover", "roboeval/cube_handover", cube_handover_plan, cube_handover_success,
         variant="CubeHandoverPositionAndOrientation"),
    Task("stack_two_blocks", "roboeval/stack_two_blocks", stack_two_blocks_plan, stack_two_blocks_success,
         variant="StackTwoBlocksPositionAndOrientation"),
    Task("rotate_valve", "roboeval/rotate_valve", rotate_valve_plan, rotate_valve_success,
         variant="RotateValvePositionAndOrientation", setup=rotate_valve_setup),
    Task("pack_box", "roboeval/pack_box", pack_box_plan, pack_box_success, variant="PackBoxPositionAndOrientation"),
]

_ = rot_to_rotvec   # re-exported for recipes written interactively
