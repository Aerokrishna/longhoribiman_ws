"""calibrate node: teach the demo's poses by hand-guiding, one after the other (teach_list.yaml).

For each pose it prints which arm, the name and how to place the hand; hand-guide that arm (free-drive / gravity
compensation, the velocity controller must not be commanding it), then press a key:
    Enter     record the arm's current measured TCP pose (its base frame) under this name
    o / c     open / close that arm's gripper (e.g. close it before teaching the push poses), then ask again
    s         skip this pose (keep an earlier value if there is one)
    b         back to the previous pose
    q         save and quit
Every record is saved at once to taught_poses.yaml (atomic write), so nothing is lost on a crash.

    ros2 run gnn_demo_ros calibrate
    ros2 run gnn_demo_ros calibrate --ros-args -p only:="left/push_start,left/push_end"
"""
from __future__ import annotations

import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from . import config as C
from .arm_io import ArmIO, placeholders
from .skills import carry_check


class CalibrateNode(Node):
    def __init__(self):
        super().__init__("gnn_demo_calibrate")
        P = lambda n, v: self.declare_parameter(n, v).value           # noqa: E731
        cfg_dir = P("config_dir", str(C.default_config_dir()))
        self.out = C.resolve(P("poses_file", "taught_poses.yaml"), cfg_dir)
        self.teach_path = C.resolve(P("teach_file", "teach_list.yaml"), cfg_dir)
        self.items = C.load_teach_list(self.teach_path)
        self.binding = C.load_yaml(C.resolve(P("skills_file", "skills.yaml"), cfg_dir))["binding"]
        topics = C.load_yaml(C.resolve(P("topics_file", "topics.yaml"), cfg_dir))
        for w in placeholders(topics):
            self.get_logger().warn(f"topic is still a placeholder: {w}")
        only = [s.strip() for s in P("only", "").split(",") if s.strip()]
        if only:
            self.items = [it for it in self.items if f"{it['arm']}/{it['name']}" in only]
        self.arms = {a: ArmIO(self, a, topics[a]) for a in C.ARMS}
        for io in self.arms.values():
            io.enabled = False           # never command motion while teaching
        self.data = C.load_yaml(self.out) if self.out.exists() else {}
        self.data.setdefault("meta", {})
        for a in C.ARMS:
            self.data[a] = self.data.get(a) or {}

    def save(self):
        self.data["meta"].update({"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "frame": "each arm's base frame (TCP pose)"})
        C.save_yaml(self.out, self.data, header="Taught poses of gnn_demo_ros (written by the calibrate node).")

    def record(self, arm: str, name: str) -> bool:
        io = self.arms[arm]
        if not io.fresh(0.5):
            print(f"  !! no fresh current pose from {arm} ({io.cfg['current_pose']}); not recorded")
            return False
        samples, t0 = [], time.monotonic()            # average 0.3 s of measurements (hand off the robot!)
        while time.monotonic() - t0 < 0.3:
            samples.append((io.measured.p.copy(), io.measured.q.copy()))
            time.sleep(0.01)
        p = np.mean([s[0] for s in samples], axis=0)
        q = samples[-1][1]
        spread = float(max(np.linalg.norm(s[0] - p) for s in samples))
        if spread > 0.002:
            print(f"  !! the arm moved {spread * 1000:.1f} mm while recording; hold still and record again")
            return False
        old = self.data[arm].get(name)
        self.data[arm][name] = {"position": [round(float(v), 5) for v in p], "quaternion": [round(float(v), 6) for v in q],
                                "width": None if io.gripper.width is None else round(io.gripper.width, 4),
                                "stamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.save()
        msg = f"  recorded {arm}/{name}: [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]"
        if old:
            msg += f"  (moved {np.linalg.norm(p - np.array(old['position'])) * 1000:.1f} mm from the old value)"
        print(msg)
        return True

    def run(self):
        print(f"\nTeaching {len(self.items)} poses -> {self.out}")
        i = 0
        while 0 <= i < len(self.items):
            it = self.items[i]
            arm, name = it["arm"], it["name"]
            have = " (taught before)" if name in self.data[arm] else ""
            print(f"\n[{i + 1}/{len(self.items)}] {arm.upper()} arm: {name}{have}\n  {it.get('hint', '')}")
            try:
                k = input("  Enter = record, o/c = open/close gripper, s = skip, b = back, q = quit > ").strip().lower()
            except EOFError:
                k = "q"
            if k == "":
                if self.record(arm, name):
                    i += 1
            elif k in ("o", "c"):
                io = self.arms[arm]
                io.gripper.command("open" if k == "o" else "close")
                while not io.gripper.done():
                    time.sleep(0.05)
            elif k == "s":
                i += 1
            elif k == "b":
                i = max(0, i - 1)
            elif k == "q":
                break
        poses = C.load_poses(self.out) if self.out.exists() else {}
        for w in carry_check(poses, self.binding):
            print(f"  WARNING: {w}")
        missing = [f"{it['arm']}/{it['name']}" for it in C.load_teach_list(self.teach_path)
                   if (it["arm"], it["name"]) not in poses]
        print(f"\nSaved {self.out}. Missing: {', '.join(missing) if missing else 'none'}")


def main(argv=None):
    rclpy.init(args=argv, signal_handler_options=SignalHandlerOptions.NO)
    node = CalibrateNode()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        time.sleep(0.5)
        node.run()
    except KeyboardInterrupt:
        print("\ninterrupted; everything recorded so far is saved")
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
