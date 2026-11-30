"""Scripted disturbances that act during skills, as per-tick robot hooks (BimanualRobot.hooks).

They fire on physical conditions or on the sim clock, never on a runner's step count, so every runner
(policy_direct, realtime_view, replan) meets exactly the same disturbance. Spec "<kind>|<obj>|<args...>":

    slip|h|0.30                  h slips out of the hand that holds it, once it has been carried 0.30 m (mid-transport)
    bounce|*|0,0.8,1.5           the first item (or the named one) that falls into a container is thrown back out
                                 with this velocity [m/s] (y: outwards, away from the container's centre)
    miss|left                    the first time `left` closes on an object the other hand holds (a handover), its
                                 fingers stay open: the grasp misses
    drift|q|0,-0.025|t=24        from sim time 24 s, q creeps across the table at (vx, vy) [m/s] until a hand
                                 touches it; past the table's edge it falls off
"""
from __future__ import annotations

import numpy as np


class Disturbance:
    def __init__(self, g, label: str):
        self.g, self.label, self.done = g, label, False

    def say(self, robot, msg: str) -> None:
        print(f"  [{self.label}] {msg} (t = {robot.t:.1f} s)", flush=True)

    def holder(self, obj: str) -> str | None:
        return next((a for a in self.g.map["arms"] if self.g.touching(a, obj)), None)


class Slip(Disturbance):
    def __init__(self, g, obj: str, dist: str):
        super().__init__(g, "slip")
        self.obj, self.dist, self.p0, self.open_until, self.arm = obj, float(dist), None, None, None

    def __call__(self, robot):
        if self.open_until is not None:                       # keep the hand open while the object falls clear
            if robot.t < self.open_until:
                robot.gripper(self.arm, 1.0)
            else:
                self.open_until = None
            return
        if self.done:
            return
        arm = self.holder(self.obj)
        p = robot.body_pose(self.obj)[0]
        if arm is None:
            self.p0 = None
            return
        if self.p0 is None:
            self.p0 = p.copy()
        elif np.linalg.norm(p - self.p0) >= self.dist:
            self.done, self.arm, self.open_until = True, arm, robot.t + 0.6
            self.g.held.pop(arm, None)
            robot.gripper(arm, 1.0)
            self.say(robot, f"{self.obj} slips out of the {arm} hand at {np.round(p, 3).tolist()}")


class Bounce(Disturbance):
    def __init__(self, g, obj: str, vel: str):
        super().__init__(g, "bounce")
        self.obj, self.vel = obj, np.array([float(v) for v in vel.split(",")])
        self.containers = [b for b, info in g.bodies.items() if info["type"] == "tray"]

    def __call__(self, robot):
        if self.done:
            return
        items = list(self.g.items) if self.obj == "*" else [self.obj]
        for o in items:
            if self.holder(o) is not None:
                continue
            for c in self.containers:
                if self.g.holds(("in", o, c)):
                    j = robot.m.joint(o).id
                    va = robot.m.jnt_dofadr[j]
                    v = self.vel.copy()                     # y component: outwards, away from the container's centre
                    v[1] = abs(v[1]) * (np.sign(robot.body_pose(o)[0][1] - robot.body_pose(c)[0][1]) or 1.0)
                    robot.d.qvel[va:va + 3] = v
                    self.done = True
                    self.say(robot, f"{o} bounces out of the {c}")
                    return


class Miss(Disturbance):
    def __init__(self, g, arm: str):
        super().__init__(g, "miss")
        self.arm, self.other = arm, next(a for a in g.map["arms"] if a != arm)
        self.until = None

    def __call__(self, robot):
        if self.until is not None:
            if robot.t < self.until:
                robot.gripper(self.arm, 1.0)                  # the fingers do not close
            else:
                self.until = None
            return
        if self.done or robot.grip_cmd[self.arm] > 0.9:
            return
        held = [o for o in self.g.items if self.g.touching(self.other, o)]
        near = np.linalg.norm(robot.tcp(self.arm)[0] - robot.tcp(self.other)[0]) < 0.35
        if held and near:
            self.done, self.until = True, robot.t + 1.2
            robot.gripper(self.arm, 1.0)
            self.say(robot, f"the {self.arm} hand misses {held[0]} in the handover")


class Drift(Disturbance):
    def __init__(self, g, obj: str, vel: str, when: str):
        super().__init__(g, "drift")
        self.obj, self.v = obj, np.array([float(v) for v in vel.split(",")])
        self.t_start = float(when[2:])
        tid = g.robot.m.geom("table").id
        c, h = g.robot.d.geom_xpos[tid], g.robot.m.geom_size[tid]
        self.lo, self.hi = c[:2] - h[:2], c[:2] + h[:2]
        self.started = False

    def __call__(self, robot):
        if self.done or robot.t < self.t_start:
            return
        j = robot.m.joint(self.obj).id
        qa, va = robot.m.jnt_qposadr[j], robot.m.jnt_dofadr[j]
        p = robot.d.qpos[qa:qa + 3]
        if not self.started:
            self.started = True
            self.say(robot, f"{self.obj} starts drifting at {self.v.tolist()} m/s from {np.round(p, 3).tolist()}")
        if self.holder(self.obj) is not None:
            self.done = True
            self.say(robot, f"{self.obj} caught at {np.round(p, 3).tolist()}")
            return
        if np.any(p[:2] < self.lo) or np.any(p[:2] > self.hi):
            self.done = True                                    # past the edge: physics takes over, it falls
            self.say(robot, f"{self.obj} goes over the table's edge")
            return
        robot.d.qpos[qa:qa + 2] = p[:2] + self.v * robot.dt
        robot.d.qvel[va:va + 2] = self.v
        robot.d.qvel[va + 3:va + 6] = 0.0


def install(robot, g, specs: list[str]) -> list[Disturbance]:
    out = []
    for spec in specs:
        kind, *args = spec.split("|")
        cls = {"slip": Slip, "bounce": Bounce, "miss": Miss, "drift": Drift}.get(kind)
        if cls is None:
            raise ValueError(f"unknown disturbance {spec!r}; kinds: slip, bounce, miss, drift")
        d = cls(g, *args)
        robot.hooks.append(d)
        out.append(d)
    return out


def moving_away(g, o: str, v: np.ndarray, horizon: float, reach: float = 0.80) -> float | None:
    """Seconds until item o, moving at v (world, m/s), leaves the table or every arm's reach (None: not within
    `horizon`)."""
    rb = g.robot
    tid = rb.m.geom("table").id
    c, h = rb.d.geom_xpos[tid], rb.m.geom_size[tid]
    lo, hi = c[:2] - h[:2], c[:2] + h[:2]
    p = rb.body_pose(o)[0]
    shoulders = [rb.d.body(f"{a}_link1").xpos for a in g.map["arms"]]
    for t in np.arange(0.0, horizon, 0.1):
        q = p + v * t
        if np.any(q[:2] < lo) or np.any(q[:2] > hi) or min(np.linalg.norm(q - s) for s in shoulders) > reach:
            return float(t)
    return None

