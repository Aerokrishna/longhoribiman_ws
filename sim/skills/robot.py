"""BimanualRobot: one environment in sim/envs driven through armos (CyRoSimulator + Cartesian impedance).

Every skill talks to the arms through this class. Poses are TCP poses in the WORLD frame: position (3,) and
rotation (3, 3). The TCP is the finger-pad centre, `TCP_IN_SITE` below each arm's attachment site along the hand z
axis (as in armos_sim/examples/bimanual_handover.py). Hand axes at the TCP: z = approach (out of the fingers),
y = finger closing direction.

Both arms always run armos' CARTESIAN_IMPEDANCE (torque actuation). An arm tracks its last commanded pose until a
skill commands a new one, so an arm no skill is driving holds still. Object state comes from MuJoCo (privileged).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mujoco
import numpy as np
from armos_core.math.se3 import inv_T, make_T
from armos_sim import ControlMode

try:
    from armos_sim import ArmosSimulator as CyRoSimulator   # armos renamed CyRoSimulator -> ArmosSimulator
except ImportError:
    from armos_sim import CyRoSimulator

SIM = Path(__file__).resolve().parents[1]
ENVS = SIM / "envs"
ARMS = ("left", "right")
TCP_IN_SITE = np.array([0.0, 0.0, 0.0129])                 # finger-pad centre in the attachment-site frame
KP = [2000.0, 2000.0, 2000.0, 100.0, 100.0, 100.0]         # Cartesian impedance gains (stiffer than crisp's,
KD = [90.0, 90.0, 90.0, 6.0, 6.0, 6.0]                     # to carry a few kg without sagging much)
GRIP_SCALE = 100.0   # gripper gain scale: the closed hand saturates the 100 N tendon force on objects > ~1 cm
GRIP_DAMP_SCALE = 10.0   # its damping only x10: x100 (1000 N s/m) clamps the force above 0.1 m/s, and the clamped
                         # force against the integrator's implicit damping makes the fingers chatter on light objects
PAD_TORSION = 0.1    # torsional friction of the finger geoms [m] (condim 4): a pinched object can resist twisting
                     # about the closing axis, as real pads do through their contact area


class BimanualRobot:
    """The dual Panda in one sim/envs environment.

    Args:
        env: Environment key, e.g. "roboeval/lift_pot" (sim/envs/<env>.xml and .yaml).
        viewer: Open a passive MuJoCo viewer that is synced every tick.
    """

    def __init__(self, env: str, viewer: bool = False):
        self.env = env
        self.sim = CyRoSimulator(config_path=ENVS / f"{env}.yaml", realtime_factor=0.0)
        self.m, self.d = self.sim._mj.model, self.sim._mj.data
        self.dt = self.sim._dt
        self.t = 0.0
        self._T_wb = {a: make_T(self.sim.arm_config(a).base_world, self.sim.arm_config(a).base_world_rot)
                      for a in ARMS}
        for a in ARMS:
            aid = self.m.actuator(f"{a}_actuator8").id
            self.m.actuator_gainprm[aid, 0] *= GRIP_SCALE
            self.m.actuator_biasprm[aid, 1] *= GRIP_SCALE
            self.m.actuator_biasprm[aid, 2] *= GRIP_DAMP_SCALE
            self.sim.set_impedance_gains(a, kp=KP, kd=KD, space="cartesian")
        self._init = self._keyframe_props(ENVS / f"{env}.xml")
        self._fingers = {a: {self.m.body(f"{a}_left_finger").id, self.m.body(f"{a}_right_finger").id} for a in ARMS}
        for g in range(self.m.ngeom):
            if self.m.geom_bodyid[g] in self._fingers["left"] | self._fingers["right"] and self.m.geom_contype[g]:
                self.m.geom_condim[g] = 4
                self.m.geom_friction[g, 1] = PAD_TORSION
        self.viewer = None
        if viewer:
            import mujoco.viewer  # noqa: PLC0415 - only with a display
            self.viewer = mujoco.viewer.launch_passive(self.m, self.d, show_left_ui=False, show_right_ui=False)
            with self.viewer.lock():           # hide all sites (region patches, target points, flange markers);
                self.viewer.opt.sitegroup[:] = 0   # they stay in the model for the code. Shift+0..5 shows a group
        self.target: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.grip_cmd = {a: 1.0 for a in ARMS}                 # last gripper command per arm
        self.hooks: list = []          # callables hook(robot), run every control tick before the physics step
                                       # (scripted disturbances: projects/alphabi/exec/disturb.py)
        self.reset()

    # ------------------------------------------------------------------ episode
    def reset(self, init_state: dict | None = None) -> None:
        """Scene keyframe 'init' (props), arms at q_home, grippers open; then `init_state` (joint name -> qpos)
        on top, e.g. a sample from sim/envs/<suite>/init_states/<Variant>.npz."""
        mujoco.mj_resetData(self.m, self.d)
        self.sim.reset()                                     # arms to q_home, controllers reset
        for name, q in {**self._init, **(init_state or {})}.items():
            j = self.m.joint(name)
            adr = self.m.jnt_qposadr[j.id]
            self.d.qpos[adr:adr + len(q)] = q
        self.d.qvel[:] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.t = 0.0
        for a in ARMS:
            self.gripper(a, 1.0)
            self.command(a, *self.tcp(a))                     # target first, mode last (bumpless)
            self.sim.set_mode(a, ControlMode.CARTESIAN_IMPEDANCE)

    @staticmethod
    def _keyframe_props(xml: Path) -> dict:
        """Prop joint positions of the scene's keyframe 'init' (armos' loader rebuilds the model without it)."""
        raw = mujoco.MjModel.from_xml_path(str(xml))
        q = raw.key("init").qpos
        out = {}
        for j in range(raw.njnt):
            name = raw.joint(j).name
            if not name or name.startswith(("left_", "right_")):
                continue
            adr = raw.jnt_qposadr[j]
            n = {mujoco.mjtJoint.mjJNT_FREE: 7, mujoco.mjtJoint.mjJNT_BALL: 4}.get(raw.jnt_type[j], 1)
            out[name] = q[adr:adr + n].copy()
        return out

    def init_states(self, variant: str) -> list[dict]:
        """All sampled initial states of a randomised variant (see sim/envs/<suite>/index.json)."""
        suite = self.env.split("/")[0]
        for task in json.loads((ENVS / suite / "index.json").read_text()).values():
            v = task.get("variants", {}).get(variant)
            if v:
                data = np.load(ENVS / suite / v["file"])
                n = len(data[data.files[0]])
                return [{k: data[k][i] for k in data.files if "#" not in k} for i in range(n)]
        raise KeyError(variant)

    # ------------------------------------------------------------------ arms
    def tcp(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        """Measured TCP pose (world)."""
        s = self.d.site(f"{arm}_attachment_site")
        R = s.xmat.reshape(3, 3).copy()
        return s.xpos + R @ TCP_IN_SITE, R

    def command(self, arm: str, p, R) -> None:
        """Commanded TCP pose (world); the arm tracks it until the next command."""
        p, R = np.asarray(p, float).copy(), np.asarray(R, float).copy()
        self.target[arm] = (p, R)
        T_b = inv_T(self._T_wb[arm]) @ make_T(p - R @ TCP_IN_SITE, R)
        self.sim.set_tcp_pose(arm, T_b[:3, 3], T_b[:3, :3])

    def joint_q(self, arm: str) -> np.ndarray:
        return np.array([self.d.joint(f"{arm}_joint{i}").qpos[0] for i in range(1, 8)])

    def command_joints(self, arm: str, q) -> None:
        """Joint-space target (switches the arm to armos' JOINT_IMPEDANCE until `cartesian` is called)."""
        if self.sim.mode(arm) != ControlMode.JOINT_IMPEDANCE:
            self.sim.set_joint_pos(arm, self.joint_q(arm))
            self.sim.set_mode(arm, ControlMode.JOINT_IMPEDANCE)
        self.sim.set_joint_pos(arm, q)

    def cartesian(self, arm: str) -> None:
        """Back to Cartesian impedance, holding the measured pose."""
        if self.sim.mode(arm) != ControlMode.CARTESIAN_IMPEDANCE:
            self.command(arm, *self.tcp(arm))
            self.sim.set_mode(arm, ControlMode.CARTESIAN_IMPEDANCE)

    def gripper(self, arm: str, value: float) -> None:
        """1 = open, 0 = closed."""
        self.grip_cmd[arm] = float(value)
        self.sim.set_gripper(arm, float(value))

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            t0 = time.perf_counter()
            for hook in self.hooks:
                hook(self)
            self.sim.step()
            self.t += self.dt
            if self.viewer is not None:
                self.viewer.sync()
                time.sleep(max(0.0, self.dt - (time.perf_counter() - t0)))   # real time when watched

    # ------------------------------------------------------------------ world state (privileged)
    def body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.d.body(name)
        return b.xpos.copy(), b.xmat.reshape(3, 3).copy()

    def site_pos(self, name: str) -> np.ndarray:
        return self.d.site(name).xpos.copy()

    def qpos(self, joint: str) -> float:
        return float(self.d.joint(joint).qpos[0])

    def _bodies(self, prefix: str) -> set[int]:
        return {b for b in range(self.m.nbody) if self.m.body(b).name.startswith(prefix)}

    def contacts(self, prefix_a: str, prefix_b: str) -> bool:
        """Any contact between a body named prefix_a* and a body named prefix_b*."""
        A, B = self._bodies(prefix_a), self._bodies(prefix_b)
        for c in self.d.contact[:self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if (b1 in A and b2 in B) or (b1 in B and b2 in A):
                return True
        return False

    def holding(self, arm: str, prefix: str) -> bool:
        """Both fingers of `arm` touch a body named prefix*."""
        obj = self._bodies(prefix)
        touched = set()
        for c in self.d.contact[:self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            for f, o in ((b1, b2), (b2, b1)):
                if f in self._fingers[arm] and o in obj:
                    touched.add(f)
        return touched == self._fingers[arm]

    def set_mass(self, body: str, mass: float) -> None:
        """Scale a body's mass and inertia to `mass` [kg] (keeps its inertia shape)."""
        b = self.m.body(body).id
        s = mass / self.m.body_mass[b]
        self.m.body_mass[b] = mass
        self.m.body_inertia[b] *= s

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
        self.sim.close()
        
