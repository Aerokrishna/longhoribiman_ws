"""fake_arms node: stands in for both FR3s + dls_ik + grippers, to test calibrate / skills without hardware.

Per arm (topics from topics_file, e.g. topics_fake.yaml): follows target_pose like a pose-mode P controller (gain
kp, speed limit), publishes current_pose; the gripper (topic backend) moves its width towards the command, and a
grasp stops at `object_width` (something is always there to grasp).

    ros2 run gnn_demo_ros fake_arms --ros-args -p topics_file:=topics_fake.yaml
"""
from __future__ import annotations

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from . import config as C
from .geometry import Pose, slerp


class FakeArm:
    def __init__(self, node: Node, arm: str, cfg: dict, start: Pose, kp: float, vmax: float, obj_w: float):
        self.node, self.arm, self.kp, self.vmax, self.obj_w = node, arm, kp, vmax, obj_w
        self.pose, self.target = start, start
        self.width, self.width_cmd = 0.08, 0.08
        self.pub = node.create_publisher(PoseStamped, cfg["current_pose"], 10)
        self.gpub = node.create_publisher(JointState, cfg["gripper_state"], 10)
        node.create_subscription(PoseStamped, cfg["target_pose"], self._on_target, 10)
        node.create_subscription(Float64MultiArray, cfg["gripper_cmd"], self._on_grip, 10)

    def _on_target(self, m: PoseStamped):
        p, q = m.pose.position, m.pose.orientation
        self.target = Pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])

    def _on_grip(self, m: Float64MultiArray):
        grasp, width = m.data[0] > 0.5, m.data[1]
        self.width_cmd = self.obj_w if grasp else width

    def tick(self, dt: float):
        e = self.target.p - self.pose.p
        v = self.kp * e
        n = np.linalg.norm(v)
        if n > self.vmax:
            v *= self.vmax / n
        self.pose = Pose(self.pose.p + v * dt, slerp(self.pose.q, self.target.q, min(1.0, self.kp * dt)))
        dw = self.width_cmd - self.width
        self.width += float(np.clip(dw, -0.1 * dt, 0.1 * dt))
        m = PoseStamped()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.header.frame_id = "base"
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(x) for x in self.pose.p)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = (float(x) for x in self.pose.q)
        self.pub.publish(m)
        js = JointState()
        js.header.stamp = m.header.stamp
        js.name = [f"{self.arm}_finger_joint1", f"{self.arm}_finger_joint2"]
        js.position = [self.width / 2, self.width / 2]
        self.gpub.publish(js)


class FakeArms(Node):
    def __init__(self):
        super().__init__("gnn_demo_fake_arms")
        P = lambda n, v: self.declare_parameter(n, v).value           # noqa: E731
        cfg_dir = P("config_dir", str(C.default_config_dir()))
        topics = C.load_yaml(C.resolve(P("topics_file", "topics_fake.yaml"), cfg_dir))
        poses = C.load_poses(C.resolve(P("poses_file", "taught_poses_fake.yaml"), cfg_dir))
        rate = float(P("rate", 200.0))
        kp, vmax, obj_w = float(P("kp", 4.0)), float(P("max_lin_vel", 0.5)), float(P("object_width", 0.055))
        self.arms = [FakeArm(self, a, topics[a], poses.get((a, "home"), Pose([0.4, 0, 0.5], [1, 0, 0, 0])).up(0.05),
                             kp, vmax, obj_w) for a in C.ARMS]
        self.dt = 1.0 / rate
        self.create_timer(self.dt, lambda: [a.tick(self.dt) for a in self.arms])
        self.get_logger().info("fake arms up")


def main(argv=None):
    rclpy.init(args=argv)
    node = FakeArms()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
