"""ROS interface of one arm: target pose out, measured TCP pose in, gripper. Topic names come from topics.yaml.

Gripper backends
    topic    command: std_msgs/Float64MultiArray [cmd, width, speed, force] with cmd 0 = move (open / close to width),
             1 = grasp; state: sensor_msgs/JointState of the fingers (width = sum of the finger positions).
             Done when the width has been still for 0.3 s (after at least 0.3 s), or after the timeout.
    franka   franka_msgs actions <ns>/move and <ns>/grasp (as armos demos/spiral_demo) and <ns>/joint_states.
"""
from __future__ import annotations

import time

from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from .geometry import Pose

PLACEHOLDER = "PLACEHOLDER"


def placeholders(topics: dict) -> list[str]:
    out = []
    for arm, d in topics.items():
        if isinstance(d, dict):
            out += [f"{arm}.{k}: {v}" for k, v in d.items() if isinstance(v, str) and PLACEHOLDER in v]
    return out


class Gripper:
    def __init__(self, node: Node, cfg: dict, arm: str):
        self.node, self.cfg, self.arm = node, cfg, arm
        self.width: float | None = None
        self.width_t = 0.0
        self.backend = cfg.get("gripper_backend", "topic")
        self.open_width = float(cfg.get("open_width", 0.08))
        self.force = float(cfg.get("grasp_force", 30.0))
        self.speed = float(cfg.get("gripper_speed", 0.05))
        self.timeout = float(cfg.get("gripper_timeout", 5.0))
        node.create_subscription(JointState, cfg["gripper_state"], self._on_state, 10)
        self._busy = None               # (t0, kind)
        self._last_change = 0.0
        self._fut = None
        self._rfut = None
        self._result = None
        if self.backend == "franka":
            from franka_msgs.action import Grasp, Move   # noqa: F401  (only needed on the real robot)
            from rclpy.action import ActionClient
            self._Grasp, self._Move = Grasp, Move
            self._move_ac = ActionClient(node, Move, cfg["gripper_move_action"])
            self._grasp_ac = ActionClient(node, Grasp, cfg["gripper_grasp_action"])
        else:
            self._pub = node.create_publisher(Float64MultiArray, cfg["gripper_cmd"], 10)

    def _on_state(self, msg: JointState):
        w = float(sum(msg.position[:2])) if msg.position else None
        now = time.monotonic()
        if w is not None and (self.width is None or abs(w - self.width) > 2e-4):
            self._last_change = now
        self.width, self.width_t = w, now

    def command(self, cmd: str):
        """open | close | grasp. Non-blocking; poll done()."""
        self._busy, self._result = (time.monotonic(), cmd), None
        self._last_change = time.monotonic()
        if self.backend == "franka":
            if cmd == "grasp":
                g = self._Grasp.Goal(width=0.0, speed=self.speed, force=self.force)
                g.epsilon.inner, g.epsilon.outer = 0.005, 0.08     # succeed wherever the fingers stop
                ac, goal = self._grasp_ac, g
            else:
                ac, goal = self._move_ac, self._Move.Goal(width=self.open_width if cmd == "open" else 0.0,
                                                          speed=self.speed)
            if not ac.wait_for_server(timeout_sec=2.0):
                raise RuntimeError(f"{self.arm}: gripper action server not available")
            self._fut = ac.send_goal_async(goal)
            return
        width = self.open_width if cmd == "open" else 0.0
        self._pub.publish(Float64MultiArray(data=[1.0 if cmd == "grasp" else 0.0, width, self.speed, self.force]))

    def done(self) -> bool:
        if self._busy is None:
            return True
        t0, _ = self._busy
        now = time.monotonic()
        if now - t0 > self.timeout:
            self.node.get_logger().warn(f"{self.arm}: gripper timeout")
            self._busy = None
            return True
        if self.backend == "franka":
            f = self._fut
            if f is None or not f.done():
                return False
            gh = f.result()
            if not getattr(gh, "accepted", False):
                self._busy = None
                return True
            if self._rfut is None:
                self._rfut = gh.get_result_async()
                return False
            if not self._rfut.done():
                return False
            self._result = self._rfut.result().result
            self._rfut, self._fut, self._busy = None, None, None
            time.sleep(0.2)                      # let the joint states settle
            return True
        if now - t0 > 0.3 and now - self._last_change > 0.3:
            self._busy = None
            return True
        return False

    def holding(self, min_width: float) -> bool:
        return self.width is not None and min_width < self.width < self.open_width - 0.002


class ArmIO:
    def __init__(self, node: Node, arm: str, cfg: dict):
        self.node, self.arm, self.cfg = node, arm, cfg
        self.frame = cfg.get("frame_id", "base")
        self.pub = node.create_publisher(PoseStamped, cfg["target_pose"], 10)
        node.create_subscription(PoseStamped, cfg["current_pose"], self._on_pose, 10)
        self.measured: Pose | None = None
        self.measured_t = 0.0
        self.gripper = Gripper(node, cfg, arm)
        self.enabled = True              # False: dry run, nothing is published

    def _on_pose(self, msg: PoseStamped):
        p, q = msg.pose.position, msg.pose.orientation
        self.measured = Pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
        self.measured_t = time.monotonic()

    def fresh(self, max_age: float) -> bool:
        return self.measured is not None and time.monotonic() - self.measured_t < max_age

    def send(self, pose: Pose):
        if not self.enabled:
            return
        m = PoseStamped()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.header.frame_id = self.frame
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in pose.p)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = (float(v) for v in pose.q)
        self.pub.publish(m)

    def hold(self):
        """Command the measured pose (a pose-mode controller then stays there)."""
        if self.measured is not None:
            for _ in range(3):
                self.send(self.measured)
