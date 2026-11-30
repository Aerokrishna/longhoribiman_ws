"""The skill silos, one deterministic controller each.

    sigma1 MoveTo        one arm to a TCP pose: linear interpolation in Cartesian space (armos BimanualSync,
                         one arm, "independent") or in joint space (JOINT_IMPEDANCE). No collision avoidance.

    sigma2 SyncMoveTo    both arms to their poses, arriving together (armos BimanualSync, "temporal").

    sigma3 Grasp         open (1) or close (0) a gripper.

    sigma4 SpatialSync   move an object held by both hands: armos BimanualSync "spatial" mode with every object axis
                         in pose mode (no force axes, zero wrenches), so the hands keep their grasp transforms.

    sigma5 Handover      giver -> receiver, hand-coded from sigma1/3/8, the same for every task.

    sigma6 Hold          freeze an arm at its current pose (optionally pressed into a surface along TCP z).

    sigma7 Insert        move along the TCP approach axis by a depth, slowly.

    sigma8 TcpMove       translate and/or rotate in the TCP frame, optionally about a pivot point (doors, valves,
                         flaps: rotation about a hinge axis).
                         
    sigma9 Push          non-prehensile push: one arm (or both, together) moves along a world direction, commanded
                         past the contact, and stops as soon as a condition on the pushed object holds.

A skill has `start(robot)` and `update(robot) -> done`; `run(robot, skill)` steps the simulation until it is done
(or times out). `Sequence` and `Parallel` compose skills; in `Parallel` each arm must be driven by one skill.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from armos_core.control.bimanual import BimanualCfg, BimanualSync
from armos_core.math.so3 import rot_to_rotvec, rotvec_to_rot

from .robot import ARMS, BimanualRobot

Pose = tuple[np.ndarray, np.ndarray]
PoseLike = Pose | Callable[[BimanualRobot], Pose]

LIN_VEL, ANG_VEL = 0.20, 0.8          # default path speed limits [m/s, rad/s]
LIN_ACC, ANG_ACC = 0.5, 2.0
SETTLE = 0.3                          # time to let the impedance catch up after the path ends [s]


def _resolve(goal: PoseLike, robot: BimanualRobot) -> Pose:
    p, R = goal(robot) if callable(goal) else goal
    return np.asarray(p, float), np.asarray(R, float)


class Skill:
    arms: tuple[str, ...] = ()
    timeout: float = 15.0

    def start(self, robot: BimanualRobot) -> None:
        self.t0 = robot.t

    def update(self, robot: BimanualRobot) -> bool:
        raise NotImplementedError

    def elapsed(self, robot: BimanualRobot) -> float:
        return robot.t - self.t0


def run(robot: BimanualRobot, skill: Skill, timeout: float | None = None) -> bool:
    """Step until the skill is done; False on timeout."""
    skill.start(robot)
    limit = robot.t + (timeout if timeout is not None else skill.timeout)
    while robot.t < limit:
        if skill.update(robot):
            return True
        robot.step()
    return False


class Sequence(Skill):
    def __init__(self, *skills: Skill):
        self.skills = list(skills)
        self.arms = tuple(sorted({a for s in skills for a in s.arms}))
        self.timeout = sum(s.timeout for s in skills)

    def start(self, robot):
        super().start(robot)
        self.i = 0
        if self.skills:
            self.skills[0].start(robot)

    def update(self, robot):
        while self.i < len(self.skills):
            if not self.skills[self.i].update(robot):
                return False
            self.i += 1
            if self.i < len(self.skills):
                self.skills[self.i].start(robot)
        return True


class Parallel(Skill):
    """Run skills side by side (one per arm, e.g. Hold on one arm while the other moves); done when all are."""

    def __init__(self, *skills: Skill):
        self.skills = list(skills)
        self.arms = tuple(a for s in skills for a in s.arms)
        if len(set(self.arms)) != len(self.arms):
            raise ValueError(f"Parallel: an arm is driven by two skills: {self.arms}")
        self.timeout = max(s.timeout for s in skills)

    def start(self, robot):
        super().start(robot)
        for s in self.skills:
            s.start(robot)
        self.done = [False] * len(self.skills)

    def update(self, robot):
        for i, s in enumerate(self.skills):
            if not self.done[i]:
                self.done[i] = s.update(robot)
        return all(self.done)


class Guarded(Skill):
    """Run `skill` but stop as soon as `until(robot)` holds; the arms it drives then freeze at their measured
    poses. For pushes: command past the contact (the impedance needs the lag for force) and stop on the object."""

    def __init__(self, skill: Skill, until: Callable[[BimanualRobot], bool]):
        self.skill, self.until = skill, until
        self.arms, self.timeout = skill.arms, skill.timeout

    def start(self, robot):
        super().start(robot)
        self.skill.start(robot)

    def update(self, robot):
        if self.until(robot):
            for a in self.arms:
                robot.command(a, *robot.tcp(a))
            return True
        return self.skill.update(robot)


class Wait(Skill):
    def __init__(self, seconds: float):
        self.seconds = seconds
        self.timeout = seconds + 1.0

    def update(self, robot):
        return self.elapsed(robot) >= self.seconds


# ---------------------------------------------------------------------------------------------- sigma1, sigma2
TRACK_TOL = (0.003, 0.02)             # a tracking move is there when this close to its live goal [m, rad]
TRACK_REACH = 0.80                    # a tracked goal is kept within this distance of the arm's shoulder [m]


class _SyncMove(Skill):
    """Shared path follower: armos BimanualSync from the commanded poses to the goals.

    With track=True the goals (callables) are re-evaluated every control tick and each arm follows its live goal
    instead (velocity- and acceleration-limited steps towards it), so a move onto an object that is being pushed
    around ends on the object where it is now, not where it was when the move started."""

    mode = "independent"

    def __init__(self, goals: dict[str, PoseLike], lin_vel=LIN_VEL, ang_vel=ANG_VEL, track: bool = False):
        self.goals = goals
        self.arms = tuple(goals)
        self.cfg = dict(max_lin_vel=lin_vel, max_ang_vel=ang_vel, max_lin_acc=LIN_ACC, max_ang_acc=ANG_ACC)
        self.track = track and any(callable(g) for g in goals.values())
        self.lin_vel, self.ang_vel = lin_vel, ang_vel

    def start(self, robot):
        super().start(robot)
        self.t_end = None
        if self.track:
            self.speed = {a: 0.0 for a in self.arms}
            return
        self.sync = BimanualSync(BimanualCfg(mode=self.mode, **self.cfg), n_arms=len(self.arms))
        self.sync.reset([robot.target[a] for a in self.arms])
        self.sync.set_targets([_resolve(self.goals[a], robot) for a in self.arms])

    def _track_step(self, robot, a) -> bool:
        """One step of arm a towards its live goal; True if it is there."""
        p, R = robot.target[a]
        pg, Rg = _resolve(self.goals[a], robot)
        sh = robot.d.body(f"{a}_link1").xpos
        if np.linalg.norm(pg - sh) > TRACK_REACH:          # the target left this arm's reach: do not chase it
            pg = sh + (pg - sh) * (TRACK_REACH / np.linalg.norm(pg - sh))
        d = pg - p
        dist = float(np.linalg.norm(d))
        # trapezoidal speed: accelerate, cap, and brake so that it stops at the goal
        v = min(self.speed[a] + LIN_ACC * robot.dt, self.lin_vel, np.sqrt(2.0 * LIN_ACC * dist))
        self.speed[a] = v
        p_new = pg if dist <= v * robot.dt else p + d * (v * robot.dt / dist)
        err = rot_to_rotvec(Rg @ R.T)
        ang = float(np.linalg.norm(err))
        step = self.ang_vel * robot.dt
        R_new = Rg if ang <= step else rotvec_to_rot(err * (step / ang)) @ R
        robot.command(a, p_new, R_new)
        return dist < TRACK_TOL[0] and ang < TRACK_TOL[1]

    def update(self, robot):
        if self.track:
            there = [self._track_step(robot, a) for a in self.arms]
            if all(there):
                self.t_end = robot.t if self.t_end is None else self.t_end
            else:
                self.t_end = None                # the goal moved away again: keep following
            return self.t_end is not None and robot.t - self.t_end >= SETTLE
        for a, (p, R) in zip(self.arms, self.sync.step(robot.dt)):
            robot.command(a, p, R)
        if self.sync.done and self.t_end is None:
            self.t_end = robot.t
        return self.t_end is not None and robot.t - self.t_end >= SETTLE


class MoveTo(Skill):
    """sigma1: one arm to a TCP pose (world), straight-line interpolation in Cartesian or joint space.

    Args:
        arm: "left" / "right".
        goal: (p, R) or a callable robot -> (p, R), evaluated when the skill starts (cartesian space), or every
            control tick with track=True (follow a moving target).
        q: joint goal (7,) for space="joint".
        space: "cartesian" (path = straight line + constant-axis rotation) or "joint" (q interpolated linearly).
    """

    def __init__(self, arm: str, goal: PoseLike | None = None, q=None, space: str = "cartesian",
                 lin_vel=LIN_VEL, ang_vel=ANG_VEL, joint_vel=0.6, track: bool = False):
        self.arm, self.arms, self.space = arm, (arm,), space
        self.goal, self.q_goal, self.joint_vel = goal, q, joint_vel
        self._cart = _SyncMove({arm: goal}, lin_vel, ang_vel, track) if space == "cartesian" else None

    def start(self, robot):
        super().start(robot)
        if self._cart is not None:
            self._cart.start(robot)
            return
        self.q0 = robot.joint_q(self.arm)
        self.q1 = np.asarray(self.q_goal, float)
        self.T = max(np.abs(self.q1 - self.q0).max() / self.joint_vel, 0.2)

    def update(self, robot):
        if self._cart is not None:
            return self._cart.update(robot)
        s = min(self.elapsed(robot) / self.T, 1.0)
        robot.command_joints(self.arm, self.q0 + s * (self.q1 - self.q0))
        if self.elapsed(robot) >= self.T + SETTLE:
            robot.cartesian(self.arm)
            return True
        return False


CORNER_VEL = 0.10                     # PathMove: speed cap at a via-pose where the path turns [m/s]


def path_profile(poses: list, caps: list, corner_vel: float = CORNER_VEL, lin_vel: float = LIN_VEL):
    """Time-parametrised path through poses[0] -> poses[1] -> ... (straight lines, constant-axis rotations).

    Each segment is measured by u = max(length, angle * lin_vel / ANG_VEL), so that the linear speed limit also keeps
    the rotation under ANG_VEL. Speed along u: capped per segment (caps[i] for poses[i] -> poses[i+1]), at a via-pose
    by min(both caps, corner_vel), accelerating and braking at LIN_ACC, zero at both ends (forward / backward pass).
    Returns (segments, u samples, t samples); segments = [(p0, R0, p1, R1, u_start, u_len)]."""
    segs, u0 = [], 0.0
    for (p0, R0), (p1, R1), cap in zip(poses[:-1], poses[1:], caps):
        L = float(np.linalg.norm(p1 - p0))
        ang = float(np.linalg.norm(rot_to_rotvec(R1 @ R0.T)))
        Lu = max(L, ang * lin_vel / ANG_VEL)
        if Lu > 1e-6:
            segs.append((p0, R0, p1, R1, u0, Lu, cap))
            u0 += Lu
    if not segs:
        return [], np.zeros(1), np.zeros(1)
    us, vcap = [0.0], [0.0]
    for i, (*_, ua, Lu, cap) in enumerate(segs):
        n = max(2, int(np.ceil(Lu / 0.002)))
        for k in range(1, n + 1):
            us.append(ua + Lu * k / n)
            last = k == n
            vcap.append(0.0 if last and i == len(segs) - 1 else
                        min(cap, segs[i + 1][6], corner_vel) if last else cap)
    us, vcap = np.array(us), np.array(vcap)
    du = np.diff(us)
    v = vcap.copy()
    v[0] = 0.0
    for k in range(1, len(v)):
        v[k] = min(v[k], np.sqrt(v[k - 1] ** 2 + 2 * LIN_ACC * du[k - 1]))
    for k in range(len(v) - 2, -1, -1):
        v[k] = min(v[k], np.sqrt(v[k + 1] ** 2 + 2 * LIN_ACC * du[k]))
    dt = 2 * du / np.maximum(v[1:] + v[:-1], 1e-9)
    return [s[:6] for s in segs], us, np.concatenate([[0.0], np.cumsum(dt)])


def path_time(poses: list, caps: list, corner_vel: float = CORNER_VEL) -> float:
    """Seconds a PathMove through these poses takes (without the settle)."""
    return float(path_profile(poses, caps, corner_vel)[2][-1])


class PathMove(Skill):
    """sigma1 through via-poses: one continuous Cartesian path, no stop (and no settle) at the via-poses.

    waypoints: [(goal, cap)]: goal a pose or a callable robot -> pose (all evaluated when the skill starts), cap the
    speed limit of the segment that ends there (None: LIN_VEL), e.g. a slow last approach. The path starts at the
    commanded pose; speed profile as path_profile."""

    def __init__(self, arm: str, waypoints: list, corner_vel: float = CORNER_VEL):
        self.arm, self.arms = arm, (arm,)
        self.waypoints, self.corner_vel = list(waypoints), corner_vel
        self.timeout = 40.0

    def start(self, robot):
        super().start(robot)
        p0, R0 = robot.target[self.arm]
        poses = [(np.asarray(p0, float), np.asarray(R0, float))] + [_resolve(g, robot) for g, _ in self.waypoints]
        caps = [c if c is not None else LIN_VEL for _, c in self.waypoints]
        self.segs, self.us, self.ts = path_profile(poses, caps, self.corner_vel)
        self.T = float(self.ts[-1])
        self.end = poses[-1]

    def pose_at(self, t: float) -> Pose:
        if not self.segs or t >= self.T:
            return self.end
        u = float(np.interp(t, self.ts, self.us))
        for p0, R0, p1, R1, ua, Lu in self.segs:
            if u <= ua + Lu:
                f = (u - ua) / Lu
                return p0 + f * (p1 - p0), rotvec_to_rot(f * rot_to_rotvec(R1 @ R0.T)) @ R0
        return self.end

    def update(self, robot):
        t = self.elapsed(robot)
        robot.command(self.arm, *self.pose_at(t))
        return t >= self.T + SETTLE


class SyncMoveTo(_SyncMove):
    """sigma2: both arms to their TCP poses on one shared phase, so they start and arrive together."""

    mode = "temporal"

    def __init__(self, left: PoseLike, right: PoseLike, lin_vel=LIN_VEL, ang_vel=ANG_VEL, track: bool = False):
        super().__init__({"left": left, "right": right}, lin_vel, ang_vel, track)   # track: each arm on its own


# ---------------------------------------------------------------------------------------------- sigma3
class Grasp(Skill):
    """sigma3: gripper open (1) or closed (0). The command ramps there over the first half of `seconds` (fingers at
    ~0.1 m/s, as a real Panda hand: a step slams them into light objects and knocks them away), then the fingers
    settle."""

    def __init__(self, arm: str, value: float, seconds: float = 0.8):
        self.arm, self.arms, self.value, self.seconds = arm, (arm,), value, seconds
        self.timeout = seconds + 1.0

    def start(self, robot):
        super().start(robot)
        self.v0 = robot.grip_cmd[self.arm]

    def update(self, robot):
        s = min(self.elapsed(robot) / (0.5 * self.seconds), 1.0)
        robot.gripper(self.arm, self.v0 + s * (self.value - self.v0))
        return self.elapsed(robot) >= self.seconds


def Close(arm: str, seconds: float = 0.8) -> Grasp:
    return Grasp(arm, 0.0, seconds)


def Open(arm: str, seconds: float = 0.6) -> Grasp:
    return Grasp(arm, 1.0, seconds)


# ---------------------------------------------------------------------------------------------- sigma4
class SpatialSync(Skill):
    """sigma4: move an object held by both hands, keeping the hand-in-object transforms fixed.

    armos BimanualSync in "spatial" mode with all six object axes in pose mode and zero wrenches: the object
    admittance only moves its virtual pose towards the target, and each hand is commanded to
    T_obj,virtual @ T_obj->ee. The object frame is midway between the TCPs, axes of the left hand.

    Args:
        delta: (dp (3,), drot rotvec (3,)) of the object frame in the world frame, or
        goal: absolute object pose (p, R) or callable robot -> (p, R).
    """

    arms = ARMS

    def __init__(self, delta=None, goal: PoseLike | None = None, tol=(0.005, 0.02)):
        self.delta, self.goal, self.tol = delta, goal, tol
        self.timeout = 20.0

    def start(self, robot):
        super().start(robot)
        self.sync = BimanualSync(BimanualCfg(mode="spatial"), n_arms=2)
        cmd = [robot.target[a] for a in ARMS]
        self.sync.engage_object(cmd)
        p0, R0 = 0.5 * (cmd[0][0] + cmd[1][0]), cmd[0][1]
        if self.goal is not None:
            pg, Rg = _resolve(self.goal, robot)
        else:
            dp, dr = self.delta
            pg, Rg = p0 + np.asarray(dp, float), rotvec_to_rot(np.asarray(dr, float)) @ R0
        self.goal_pose = (pg, Rg)
        self.sync.set_object_target(pg, Rg)

    def update(self, robot):
        poses = self.sync.step(robot.dt, [np.zeros(6), np.zeros(6)], [robot.target[a] for a in ARMS])
        for a, (p, R) in zip(ARMS, poses):
            robot.command(a, p, R)
        law = self.sync.object_law
        pg, Rg = self.goal_pose
        ok = (np.linalg.norm(law.virtual_pos - pg) < self.tol[0]
              and np.linalg.norm(rot_to_rotvec(Rg @ law.virtual_R.T)) < self.tol[1]
              and np.linalg.norm(law.virtual_vel[:3]) < 0.01)
        return ok and self.elapsed(robot) > SETTLE


# ---------------------------------------------------------------------------------------------- sigma6
class Hold(Skill):
    """sigma6: keep an arm still at its current commanded pose, optionally pressed `press` [m] further along its
    TCP z (into a surface). Done after `seconds` (0 = at once; the arm keeps holding afterwards)."""

    def __init__(self, arm: str, seconds: float = 0.0, press: float = 0.0):
        self.arm, self.arms, self.seconds, self.press = arm, (arm,), seconds, press
        self.timeout = seconds + 1.0

    def start(self, robot):
        super().start(robot)
        p, R = robot.target[self.arm]
        robot.command(self.arm, p + self.press * R[:, 2], R)

    def update(self, robot):
        return self.elapsed(robot) >= self.seconds


# ---------------------------------------------------------------------------------------------- sigma8
class TcpMove(Skill):
    """sigma8: relative motion in the TCP frame: translate by `dp` and rotate by `drot` (rotation vector, TCP
    axes) about `pivot` (a point in the TCP frame; default the TCP). `pivot_world` gives the pivot in world
    coordinates instead (converted at start). Interpolated linearly along the arc, at constant speed.
    """

    def __init__(self, arm: str, dp=(0, 0, 0), drot=(0, 0, 0), pivot=None, pivot_world=None,
                 lin_vel=0.1, ang_vel=0.5):
        self.arm, self.arms = arm, (arm,)
        self.dp, self.drot = np.asarray(dp, float), np.asarray(drot, float)
        self.pivot, self.pivot_world = pivot, pivot_world
        self.lin_vel, self.ang_vel = lin_vel, ang_vel

    def start(self, robot):
        super().start(robot)
        self.p0, self.R0 = robot.target[self.arm]
        if self.pivot_world is not None:
            pw = self.pivot_world(robot) if callable(self.pivot_world) else self.pivot_world
            self.c = self.R0.T @ (np.asarray(pw, float) - self.p0)
        else:
            self.c = np.zeros(3) if self.pivot is None else np.asarray(self.pivot, float)
        self.T = max(np.linalg.norm(self.dp) / self.lin_vel, np.linalg.norm(self.drot) / self.ang_vel, 0.2)
        self.timeout = self.T + 2.0

    def pose_at(self, s: float) -> Pose:
        Rr = rotvec_to_rot(s * self.drot)                      # rotation in TCP axes about the pivot
        p_local = self.c + Rr @ (s * self.dp - self.c)         # TCP origin after translate-then-rotate
        return self.p0 + self.R0 @ p_local, self.R0 @ Rr

    def update(self, robot):
        s = min(self.elapsed(robot) / self.T, 1.0)
        robot.command(self.arm, *self.pose_at(s))
        return self.elapsed(robot) >= self.T + SETTLE


# ---------------------------------------------------------------------------------------------- sigma7
class Insert(TcpMove):
    """sigma7: push `depth` [m] along the TCP approach axis (z), slowly."""

    def __init__(self, arm: str, depth: float, vel: float = 0.02):
        super().__init__(arm, dp=(0.0, 0.0, depth), lin_vel=vel)


# ---------------------------------------------------------------------------------------------- sigma9
class Push(Guarded):
    """sigma9: push an object without grasping it. The arm ("left" / "right", or "both" on one shared phase, as
    sigma2) moves its TCP up to `distance` [m] along the world `direction`, keeping its orientation, and stops when
    `until(robot)` holds (e.g. the object reached its goal). Start it with the hand(s) in front of the contact: the
    target lies past the object, so the impedance lag supplies the pushing force."""

    def __init__(self, arm: str, direction, distance: float, until: Callable[[BimanualRobot], bool] | None = None,
                 lin_vel: float = 0.06):
        d = np.asarray(direction, float)
        d = distance * d / np.linalg.norm(d)

        def past(a):
            return lambda robot: (robot.target[a][0] + d, robot.target[a][1])

        skill = (SyncMoveTo(past("left"), past("right"), lin_vel=lin_vel) if arm == "both"
                 else MoveTo(arm, past(arm), lin_vel=lin_vel))
        super().__init__(skill, until or (lambda robot: False))


# ---------------------------------------------------------------------------------------------- sigma5
class _IfHeld(Skill):
    """Run `ok` if `arm` holds `obj` (both fingers touch it) when this skill starts, else `fail`."""

    def __init__(self, arm: str, obj: str, ok: Skill, fail: Skill):
        self.arm, self.obj, self.ok, self.fail = arm, obj, ok, fail
        self.arms = tuple(sorted(set(ok.arms) | set(fail.arms)))
        self.timeout = max(ok.timeout, fail.timeout)

    def start(self, robot):
        super().start(robot)
        self.chosen = self.ok if robot.holding(self.arm, self.obj) else self.fail
        self.chosen.start(robot)

    def update(self, robot):
        return self.chosen.update(robot)


class Handover(Sequence):
    """sigma5: hand an object from `giver` to `receiver`, the same hand-coded sequence for every task:

        giver   carries the object to `point` (keeping its hand orientation)            sigma1
        receiver goes to its pre-grasp, `approach` back along its own z, then in          sigma1, sigma1
        receiver closes, giver opens, giver retreats `approach` along its own -z         sigma3, sigma3, sigma8

    `receiver_grasp(robot) -> (p, R)` is the receiver's grasp pose, evaluated once the object is at `point`
    (so it can be written relative to the object's actual pose). With `obj` given, the giver only opens if the
    receiver has the object after closing; otherwise the receiver opens and backs off and the giver keeps it.
    `receiver_prep` (a skill of the receiver, e.g. open the hand and go to a pre-pose computed from the planned
    point) runs while the giver carries, so the receiver does not idle; its pre-grasp is then only a short correction.
    `giver_move` replaces the giver's straight MoveTo to the point (e.g. a path that first lifts the object).
    """

    def __init__(self, giver: str, receiver: str, point, receiver_grasp: Callable[[BimanualRobot], Pose],
                 approach: float = 0.10, obj: str | None = None, receiver_prep: Skill | None = None,
                 giver_move: Skill | None = None):
        point = np.asarray(point, float)

        def carry(robot):
            return point, robot.target[giver][1]

        def pre(robot):
            p, R = receiver_grasp(robot)
            return p - approach * R[:, 2], R

        first = giver_move if giver_move is not None else MoveTo(giver, carry)
        super().__init__(
            Parallel(first, receiver_prep) if receiver_prep is not None else first,
            MoveTo(receiver, pre),
            MoveTo(receiver, receiver_grasp, lin_vel=0.08),
            Close(receiver),
            *([Open(giver), TcpMove(giver, dp=(0.0, 0.0, -approach))] if obj is None else [_IfHeld(
                receiver, obj,
                ok=Sequence(Open(giver), TcpMove(giver, dp=(0.0, 0.0, -approach))),
                fail=Sequence(Open(receiver), TcpMove(receiver, dp=(0.0, 0.0, -approach))))]),
        )
