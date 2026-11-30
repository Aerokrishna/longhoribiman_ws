"""SiloEnv: one MAPLE decision = one parameterized primitive executed with the silos in MuJoCo.

    env = SiloEnv(tasks.make("t1"), seed=0)
    obs = env.reset()
    obs, reward, done, info = env.step(type_index, u)      # u in [-1, 1]^D_A, truncated to the type's d_a

Reward per decision (projects/maple/maple.md §1):
    r = sum over the primitive's sim time of r_stage(s) * (0.1 s / ATOM)       staged task reward, sampled every 0.1 s
      + [success] * (budget left / ATOM)                                        as if the agent sat in the success state
      + lambda_aff * (s_aff(s, x; a) - 1)                                       MAPLE's affordance score, as a penalty
The affordance enters as a penalty in [-lambda_aff, 0]. As a bonus (+lambda_aff * s_aff per decision) it pays per
decision, so the policy learned to spam short always-afforded primitives (atomic, release, no-op handovers): ~100
decisions x 3 beats solving the task (first T1 run, 2026-11-05).
r_task (first two terms) and s_aff are also returned in `info`; the learner applies the reward scale.

The episode ends on success, when an object leaves the table or the physics fails, or when the sim-time budget is
used up. The observation carries the fraction of the budget left, so the time limit is part of the state.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sim.skills import BimanualRobot, Wait                       # noqa: E402

import primitives as P                                           # noqa: E402

ATOM = 0.5                 # one MAPLE atomic step in sim seconds (reward units)
SAMPLE = 0.1               # staged reward sampling period [s]
PRIM_TIMEOUT = 20.0        # a primitive is cut off after this many sim seconds
NOOP = 0.5                 # sim seconds a failed-precondition primitive costs
SETTLE = 0.3               # after reset [s]
OFF_TABLE_Z = 0.80         # an object below this height has left the table [m]


def rot6(R: np.ndarray) -> np.ndarray:
    return R[:, :2].reshape(-1, order="F")


def teleport(robot, body: str, pos, yaw: float = 0.0) -> None:
    j = robot.m.joint(body).id
    qa, va = robot.m.jnt_qposadr[j], robot.m.jnt_dofadr[j]
    robot.d.qpos[qa:qa + 3] = pos
    robot.d.qpos[qa + 3:qa + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    robot.d.qvel[va:va + 6] = 0.0


class SiloEnv:
    def __init__(self, task, seed: int = 0, viewer: bool = False, lambda_aff: float = 3.0):
        self.task = task
        self.robot = BimanualRobot(task.scene, viewer=viewer)
        self.lib = P.library(task.ws)
        self.prims = [self.lib[n] for n in task.types]
        self.k = len(self.prims)
        self.rng = np.random.default_rng(seed)
        self.lambda_aff = lambda_aff
        self._fingers = {a: {self.robot.m.body(f"{a}_left_finger").id, self.robot.m.body(f"{a}_right_finger").id}
                         for a in ("left", "right")}
        self._bid = {o: self.robot.m.body(o).id for o in task.objects}
        self.obs_dim = len(self.reset())

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        rb = self.robot
        rb.reset()
        for body, (pos, yaw) in self.task.sample(self, self.rng).items():
            teleport(rb, body, pos, yaw)
        mujoco.mj_forward(rb.m, rb.d)
        rb.step(int(SETTLE / rb.dt))
        self.t0 = rb.t
        self.n_decisions = 0
        self.sketch: list[str] = []
        return self.obs()

    @property
    def t_left(self) -> float:
        return max(self.task.budget - (self.robot.t - self.t0), 0.0)

    def step(self, type_index: int, u) -> tuple[np.ndarray, float, bool, dict]:
        rb, prim = self.robot, self.prims[int(type_index)]
        x = prim.scale(u)
        s_aff = self.task.affordance(self, prim, x)
        skill = P.build(self, prim, x)
        noop = skill is None
        if noop:                      # failed precondition: not afforded (else a free 0.5 s action)
            skill, s_aff = Wait(NOOP), 0.0
        t_start = rb.t
        limit = min(t_start + PRIM_TIMEOUT, self.t0 + self.task.budget)
        n_sample = max(int(round(SAMPLE / rb.dt)), 1)
        r_task, i, failed, completed = 0.0, 0, False, False
        skill.start(rb)
        while rb.t < limit:
            if skill.update(rb):
                completed = True
                break
            rb.step()
            i += 1
            if i % n_sample == 0:
                r_task += self.task.stage(self) * SAMPLE / ATOM
                if not self._physics_ok():
                    failed = True
                    break
        success = (not failed) and self.task.success(self)
        failed = failed or not self._physics_ok()
        if success:
            r_task += self.t_left / ATOM
        out_of_time = self.t_left <= 1e-6
        done = success or failed or out_of_time
        self.n_decisions += 1
        self.sketch.append(prim.name)
        info = {"prim": prim.name, "x": x, "noop": noop, "completed": completed, "dt": rb.t - t_start,
                "r_task": r_task, "s_aff": s_aff, "success": success, "failed": failed,
                "t": rb.t - self.t0, "stage": self.task.stage(self)}
        if done:
            info["final"] = {o: np.round(rb.body_pose(o)[0], 3).tolist() for o in self.task.objects}
        return self.obs(), r_task + self.lambda_aff * (s_aff - 1.0), done, info

    def _physics_ok(self) -> bool:
        d = self.robot.d
        if not np.all(np.isfinite(d.qpos)) or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            return False
        return all(d.xpos[b][2] > OFF_TABLE_Z for b in self._bid.values())

    # ------------------------------------------------------------------ state
    def touching(self, arm: str, body: str) -> bool:
        """Both fingers of `arm` touch `body` (as run_pddl_plan's Grounding.touching)."""
        rb, b = self.robot, self._bid[body]
        touched = set()
        for c in rb.d.contact[:rb.d.ncon]:
            b1, b2 = rb.m.geom_bodyid[c.geom1], rb.m.geom_bodyid[c.geom2]
            for f, o in ((b1, b2), (b2, b1)):
                if o == b and f in self._fingers[arm]:
                    touched.add(f)
        return touched == self._fingers[arm]

    def held_by(self, body: str) -> list[str]:
        return [a for a in ("left", "right") if self.touching(a, body)]

    def obs(self) -> np.ndarray:
        rb, parts = self.robot, []
        objs = {o: rb.body_pose(o) for o in self.task.objects}
        for arm in ("left", "right"):
            p, R = rb.tcp(arm)
            fingers = rb.d.joint(f"{arm}_finger_joint1").qpos[0] + rb.d.joint(f"{arm}_finger_joint2").qpos[0]
            parts += [p, rot6(R), [fingers / 0.08]]
            parts += [[float(self.touching(arm, o)) for o in objs]]
            parts += [po - p for po, _ in objs.values()]
        for po, Ro in objs.values():
            parts += [po, rot6(Ro)]
        parts.append([self.t_left / self.task.budget])
        return np.concatenate([np.asarray(v, np.float32).ravel() for v in parts])

    def close(self) -> None:
        self.robot.close()
