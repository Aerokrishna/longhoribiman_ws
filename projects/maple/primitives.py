"""The MAPLE primitive library over the skill silos (sim/skills/silos.py).

Each primitive type is (silo recipe, arm(s), parameter bounds). The policy outputs D_A = 7 numbers in [-1, 1]; a type
uses the first d_a of them, scaled linearly to its bounds. Positions are world-frame TCP positions (MAPLE's choice);
the x / y bounds come from the task's workspace, the rest are fixed here.

    reach_{L,R}      x y z                 up to the hover height, across, down; keeps hand orientation and gripper
    grasp_{L,R}      x y z psi             open, hover above top-down (closing axis at yaw psi), down, close, lift
    push_{L,R}       x y z psi dx dy dz    close, hover, down to the start, push by d (sigma9), back off, up, open
    release_{L,R}    -                     open, retreat up
    pull_{L,R}       dx dy dz              straight TCP translation (sigma8), gripper unchanged
    atomic_{L,R}     dx dy dz dpsi grip    0.5 s small move and a gripper command
    handover_{LR,RL} x y z                 sigma5: giver carries to the point, receiver grasps the item's other half
    lift_both        dz                    sigma4: both hands move the object they hold together

A primitive whose precondition cannot hold returns None from `build` and the env runs a 0.5 s no-op instead.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from sim.skills.silos import (Close, Grasp, Handover, MoveTo, Open, Push, Sequence, Skill, SpatialSync, TcpMove)
from sim.skills.tasks.common import DOWN, facing, frame, top_down

D_A = 7
HOVER_Z = 1.15           # table-top hover height of the reach / grasp / push primitives [m] (table at 0.95)
SLOW = 0.08              # last approach speed [m/s]
LIFT_AFTER_GRASP = 0.10  # [m]
RETREAT = 0.08           # release: back up this far [m]
PUSH_BACKOFF = 0.04      # push: back off this far along -d before lifting [m]
PUSH_VEL = 0.10          # [m/s]
HANDOVER_GRIP = 0.05     # receiver grasps the item this far from its centre, on its own side [m]
HANDOVER_TILT = np.radians(20.0)
SIGN = {"left": 1.0, "right": -1.0}    # +y is the left arm's side
SHORT = {"left": "L", "right": "R"}


@dataclass
class Prim:
    name: str
    kind: str                      # reach / grasp / push / release / pull / atomic / handover / lift_both
    arm: str                       # "left", "right", or for handover the giver; "both" for lift_both
    lo: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hi: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def d(self) -> int:
        return len(self.lo)

    def scale(self, u: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(u, float)[:self.d], -1.0, 1.0)
        return self.lo + 0.5 * (u + 1.0) * (self.hi - self.lo)

    def unscale(self, x: np.ndarray) -> np.ndarray:
        """Inverse of `scale`, padded to D_A (for scripted actions)."""
        u = np.zeros(D_A)
        if self.d:
            u[:self.d] = np.clip(2.0 * (np.asarray(x, float) - self.lo) / (self.hi - self.lo) - 1.0, -1.0, 1.0)
        return u

    @property
    def other(self) -> str:
        return "right" if self.arm == "left" else "left"


def library(ws: dict) -> dict[str, Prim]:
    """All primitive types for a workspace ws = {"x": (lo, hi), "y": (lo, hi)} (table-top TCP positions)."""
    x, y = ws["x"], ws["y"]
    psi = (-np.pi / 2, np.pi / 2)
    B = lambda *pairs: (np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float))  # noqa: E731
    out = {}
    for arm in ("left", "right"):
        s = SHORT[arm]
        out[f"reach_{s}"] = Prim(f"reach_{s}", "reach", arm, *B(x, y, (0.97, 1.35)))
        out[f"grasp_{s}"] = Prim(f"grasp_{s}", "grasp", arm, *B(x, y, (0.955, 1.10), psi))
        out[f"push_{s}"] = Prim(f"push_{s}", "push", arm,
                                *B(x, y, (0.96, 1.06), psi, (-0.6, 0.6), (-0.6, 0.6), (-0.03, 0.03)))
        out[f"release_{s}"] = Prim(f"release_{s}", "release", arm)
        out[f"pull_{s}"] = Prim(f"pull_{s}", "pull", arm, *B((-0.3, 0.3), (-0.3, 0.3), (-0.1, 0.1)))
        out[f"atomic_{s}"] = Prim(f"atomic_{s}", "atomic", arm,
                                  *B((-0.05, 0.05), (-0.05, 0.05), (-0.05, 0.05), (-0.3, 0.3), (-1.0, 1.0)))
    out["handover_LR"] = Prim("handover_LR", "handover", "left", *B((0.30, 0.60), (-0.25, 0.25), (1.05, 1.35)))
    out["handover_RL"] = Prim("handover_RL", "handover", "right", *B((0.30, 0.60), (-0.25, 0.25), (1.05, 1.35)))
    out["lift_both"] = Prim("lift_both", "lift_both", "both", *B((-0.15, 0.20)))
    return out


# ---------------------------------------------------------------------------------------------- builders
def _grasp_R(psi: float) -> np.ndarray:
    """Top-down hand, fingers closing along the horizontal direction at yaw psi."""
    return top_down(facing([np.cos(psi), np.sin(psi), 0.0], [1.0, 0.0, 0.0]))


def _hover_to(arm: str, xy, R, z_hover: float = HOVER_Z) -> list[Skill]:
    """Up to the hover height where the hand is, then across to (x, y) at the hover height with rotation R."""
    def lift(rb):
        p, Rc = rb.target[arm]
        return np.array([p[0], p[1], max(p[2], z_hover)]), Rc

    def across(rb):
        return np.array([xy[0], xy[1], max(rb.target[arm][0][2], z_hover)]), (rb.target[arm][1] if R is None else R)

    return [MoveTo(arm, lift), MoveTo(arm, across)]


def _open_if_closed(robot, arm: str) -> list[Skill]:
    return [Open(arm)] if robot.grip_cmd[arm] < 0.99 else []


def _held_object(env, arm: str) -> str | None:
    return next((o for o in env.task.objects if env.touching(arm, o)), None)


def build(env, prim: Prim, x: np.ndarray) -> Skill | None:
    """The silo recipe for primitive `prim` with scaled parameters `x`, or None if its precondition fails."""
    robot, arm, k = env.robot, prim.arm, prim.kind
    if k == "reach":
        goal = lambda rb: (np.array(x[:3]), rb.target[arm][1])                                # noqa: E731
        return Sequence(*_hover_to(arm, x[:2], None), MoveTo(arm, goal))
    if k == "grasp":
        R = _grasp_R(x[3])
        return Sequence(*_open_if_closed(robot, arm), *_hover_to(arm, x[:2], R),
                        MoveTo(arm, (np.array(x[:3]), R), lin_vel=SLOW), Close(arm),
                        MoveTo(arm, lambda rb: (rb.target[arm][0] + [0.0, 0.0, LIFT_AFTER_GRASP], rb.target[arm][1])))
    if k == "push":
        R = _grasp_R(x[3])
        d = np.array(x[4:7])
        steps = ([] if robot.grip_cmd[arm] < 0.01 else [Close(arm, 0.4)]) + _hover_to(arm, x[:2], R)
        steps.append(MoveTo(arm, (np.array(x[:3]), R), lin_vel=SLOW))
        if np.linalg.norm(d) > 0.01:
            back = PUSH_BACKOFF * d / np.linalg.norm(d)
            steps += [Push(arm, d, float(np.linalg.norm(d)), lin_vel=PUSH_VEL),
                      MoveTo(arm, lambda rb: (rb.target[arm][0] - back, rb.target[arm][1]), lin_vel=SLOW)]
        steps += [MoveTo(arm, lambda rb: (np.array([*rb.target[arm][0][:2], HOVER_Z]), rb.target[arm][1])),
                  Open(arm, 0.4)]
        return Sequence(*steps)
    if k == "release":
        return Sequence(Open(arm), MoveTo(arm, lambda rb: (rb.target[arm][0] + [0.0, 0.0, RETREAT],
                                                            rb.target[arm][1])))
    if k == "pull":
        return TcpMove(arm, dp=robot.target[arm][1].T @ np.array(x[:3]), lin_vel=0.06)
    if k == "atomic":
        R = robot.target[arm][1]
        steps = [TcpMove(arm, dp=R.T @ np.array(x[:3]), drot=R.T @ np.array([0.0, 0.0, x[3]]),
                         lin_vel=0.1, ang_vel=0.6)]
        g = 1.0 if x[4] > 0.0 else 0.0
        if abs(g - robot.grip_cmd[arm]) > 0.5:
            steps.append(Grasp(arm, g, 0.4))
        return Sequence(*steps)
    if k == "handover":
        giver, receiver = arm, prim.other
        item = _held_object(env, giver)
        if item is None or _held_object(env, receiver) is not None:
            return None
        return Handover(giver, receiver, point=np.array(x[:3]),
                        receiver_grasp=lambda rb: receiver_grasp(env, item, receiver))
    if k == "lift_both":
        held = [_held_object(env, a) for a in ("left", "right")]
        if held[0] is None or held[0] != held[1]:
            return None
        return SpatialSync(delta=([0.0, 0.0, float(x[0])], [0.0, 0.0, 0.0]))
    raise ValueError(k)


def receiver_grasp(env, item: str, receiver: str):
    """Receiver's grasp on a held item: HANDOVER_GRIP from the centre along the item's long axis, on the receiver's
    side, the hand leaning HANDOVER_TILT towards the centre (keeps the two wrists apart). As run_pddl_plan's bar grasp."""
    p, R = env.robot.body_pose(item)
    half = np.asarray(env.task.objects[item]["half"], float)
    ax = R[:, int(np.argmax(half))].copy()
    ax[2] = 0.0
    if np.linalg.norm(ax) < 1e-6:
        ax = np.array([0.0, 1.0, 0.0])
    ax /= np.linalg.norm(ax)
    ax *= np.sign(ax[1]) or 1.0                                   # long axis towards +y
    s = SIGN[receiver]
    across = facing(np.cross(ax, [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0])
    return p + s * HANDOVER_GRIP * ax, frame(DOWN - s * np.tan(HANDOVER_TILT) * ax, across)


def reach_point(prim: Prim, x: np.ndarray) -> np.ndarray | None:
    """x_reach of MAPLE's affordance: the location the primitive reaches (None: no reaching location)."""
    if prim.kind in ("reach", "grasp", "push", "handover"):
        return np.asarray(x[:3], float)
    return None

