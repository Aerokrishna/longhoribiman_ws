"""skills node: runs the offline plan (plan_basket.yaml) on both arms with the taught poses, in lockstep.

For each joint step of the plan: compile it into phases (skills.py), run each phase on both arms in parallel
(streaming interpolated target poses at `rate` Hz, gripper commands), wait until both arms are done, then the next
step. A grasp is checked on the gripper width; a missed grasp stops the run (the plan is offline: no replanning).

    ros2 run gnn_demo_ros skills                                   # step mode: Enter before every joint step
    ros2 run gnn_demo_ros skills --ros-args -p confirm:=false      # continuous
    ros2 run gnn_demo_ros skills --ros-args -p mode:=dry           # print what it would do, publish nothing
    ros2 run gnn_demo_ros skills --ros-args -p mode:=replay        # visit every taught pose (via its hover)

Ctrl-C: both arms hold where they are (their measured pose is commanded) and the node exits.
Parameters: config_dir, plan_file, poses_file, skills_file, topics_file, mode (run | dry | replay), confirm, rate,
speed_factor, max_peak_speed (> 0: override skills.yaml).
"""
from __future__ import annotations

import sys
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from . import config as C
from .arm_io import ArmIO, placeholders
from .geometry import min_jerk
from .skills import Compiler, CompileError, Grip, Line, Settings, carry_check, describe, line_duration


class Abort(RuntimeError):
    pass


class SkillsNode(Node):
    def __init__(self):
        super().__init__("gnn_demo_skills")
        P = lambda n, v: self.declare_parameter(n, v).value           # noqa: E731
        self.cfg_dir = P("config_dir", str(C.default_config_dir()))
        self.plan_file = C.resolve(P("plan_file", "plan_basket.yaml"), self.cfg_dir)
        self.poses_file = C.resolve(P("poses_file", "taught_poses.yaml"), self.cfg_dir)
        self.skills_file = C.resolve(P("skills_file", "skills.yaml"), self.cfg_dir)
        self.topics_file = C.resolve(P("topics_file", "topics.yaml"), self.cfg_dir)
        self.mode = P("mode", "run")
        self.confirm = bool(P("confirm", True))
        self.rate = float(P("rate", 100.0))

        sk = C.load_yaml(self.skills_file)
        self.settings = Settings.from_dict(sk.get("motion"))
        sf = float(P("speed_factor", -1.0))             # > 0: overrides motion.speed_factor of skills.yaml
        if sf > 0:
            self.settings.speed_factor = sf
        mp = float(P("max_peak_speed", -1.0))           # > 0: overrides motion.max_peak_speed (fake tests only)
        if mp > 0:
            self.settings.max_peak_speed = mp
        self.binding = sk["binding"]
        self.safety = sk.get("safety", {})
        self.workspace = sk.get("workspace", {})
        self.topics = C.load_yaml(self.topics_file)
        for w in placeholders(self.topics):
            self.get_logger().warn(f"topic is still a placeholder: {w}")
        self.poses = C.load_poses(self.poses_file)
        self.plan = C.load_plan(self.plan_file)
        self.arms = {a: ArmIO(self, a, self.topics[a]) for a in C.ARMS}
        self.decision_pub = self.create_publisher(String, "/gnn_demo/step", 10)
        if self.mode == "dry":
            for io in self.arms.values():
                io.enabled = False
        self.get_logger().info(f"plan {self.plan_file.name}: {len(self.plan)} joint steps; poses {self.poses_file.name}: "
                               f"{len(self.poses)}; mode {self.mode}")

    # ------------------------------------------------------------------------------------------ checks
    def check_workspace(self, phases):
        for ph in phases:
            for arm, prims in ph.items():
                box = self.workspace.get(arm)
                if not box:
                    continue
                for p in prims:
                    if isinstance(p, Line):
                        x = p.target.p
                        if any(x[i] < box["min"][i] or x[i] > box["max"][i] for i in range(3)):
                            raise Abort(f"{arm}: target {p.target} of '{p.label}' is outside the workspace box")

    def wait_states(self, timeout=5.0):
        if self.mode == "dry":
            return
        t0 = time.monotonic()
        while not all(io.fresh(0.5) for io in self.arms.values()):
            if time.monotonic() - t0 > timeout:
                missing = [a for a, io in self.arms.items() if not io.fresh(0.5)]
                raise Abort(f"no current pose from {missing} on {[self.topics[a]['current_pose'] for a in missing]}")
            time.sleep(0.05)

    # ------------------------------------------------------------------------------------------ execution
    def run_phases(self, phases):
        """Run phases one after the other; in each, both arms' primitives side by side."""
        st = self.settings
        dt = 1.0 / self.rate
        tol = float(self.safety.get("settle_tol", 0.005))
        tol_slow = float(self.safety.get("settle_tol_slow", 0.003))
        settle_timeout = float(self.safety.get("settle_timeout", 4.0))
        max_err = float(self.safety.get("max_track_err", 0.10))
        stale = float(self.safety.get("state_timeout", 0.2))
        min_width = float(self.safety.get("grasp_min_width", 0.003))
        for ph in phases:
            queue = {a: list(prims) for a, prims in ph.items()}
            cur = {a: None for a in ph}           # arm -> dict(prim, t0, start, dur, settling)
            while any(queue[a] or cur[a] for a in ph):
                now = time.monotonic()
                for a in ph:
                    io = self.arms[a]
                    if self.mode != "dry" and not io.fresh(stale):
                        raise Abort(f"{a}: current pose is stale (> {stale} s)")
                    if cur[a] is None and queue[a]:
                        p = queue[a].pop(0)
                        if isinstance(p, Line):
                            start = self.ref[a]
                            cur[a] = {"p": p, "t0": now, "start": start, "dur": line_duration(start, p, st),
                                      "settle_t0": None}
                        else:
                            self.get_logger().info(f"{a}: gripper {p.cmd}  ({p.label})")
                            if self.mode != "dry":
                                io.gripper.command(p.cmd)
                            cur[a] = {"p": p, "t0": now}
                    c = cur[a]
                    if c is None:
                        continue
                    p = c["p"]
                    if isinstance(p, Grip):
                        if self.mode == "dry" or io.gripper.done():
                            if p.cmd == "grasp" and self.mode != "dry" and not io.gripper.holding(min_width):
                                raise Abort(f"{a}: grasp failed ({p.label}), width {io.gripper.width}")
                            cur[a] = None
                        continue
                    s = (now - c["t0"]) / c["dur"]
                    ref = c["start"].lerp(p.target, min_jerk(s))
                    self.ref[a] = ref
                    io.send(ref)
                    if self.mode == "dry":
                        if s >= 1.0:
                            cur[a] = None
                        continue
                    err = io.measured.dist(ref)
                    if err > max_err:
                        raise Abort(f"{a}: tracking error {err * 100:.1f} cm > {max_err * 100:.0f} cm ({p.label})")
                    if s >= 1.0:
                        if c["settle_t0"] is None:
                            c["settle_t0"] = now
                        if err < (tol_slow if p.slow else tol):
                            cur[a] = None
                        elif now - c["settle_t0"] > settle_timeout:
                            self.get_logger().warn(f"{a}: not settled ({err * 1000:.1f} mm) after {settle_timeout} s, "
                                                   f"continuing ({p.label})")
                            cur[a] = None
                time.sleep(max(0.0, dt - (time.monotonic() - now)))

    def prompt(self, text: str) -> bool:
        if not self.confirm:
            return True
        try:
            ans = input(f"\n{text}  [Enter = go, q = quit] ").strip().lower()
        except EOFError:
            return False
        return ans != "q"

    def start_refs(self):
        """References start at the measured poses (dry run: at home)."""
        if self.mode == "dry":
            self.ref = {a: self.poses[(a, "home")] for a in C.ARMS}
        else:
            self.ref = {a: self.arms[a].measured for a in C.ARMS}

    def execute(self):
        for w in carry_check(self.poses, self.binding):
            self.get_logger().warn(w)
        self.wait_states()
        self.start_refs()
        comp = Compiler(self.poses, self.binding, self.settings, dict(self.ref))
        if self.mode == "replay":
            return self.replay(comp)
        # compile everything first: a missing pose or a target outside the box stops before anything moves
        compiled = [("home", comp.home())]
        for k, acts in enumerate(self.plan):
            compiled.append((" || ".join(C.act_str(x) for x in acts), comp.step(acts)))
        compiled.append(("end: let go, up, home", comp.epilogue()))
        for _, phases in compiled:
            self.check_workspace(phases)
        if self.mode == "dry":
            for i, (title, phases) in enumerate(compiled):
                print(f"\n{i:2d}. {title}\n{describe(phases)}")
            self.get_logger().info("dry run: compiled and checked, nothing sent")
            return
        t_run = time.monotonic()
        for i, (title, phases) in enumerate(compiled):
            if not self.prompt(f"step {i}/{len(compiled) - 1}: {title}"):
                self.get_logger().info("quit")
                return
            self.get_logger().info(f"step {i}: {title}")
            self.decision_pub.publish(String(data=f"{i}: {title}"))
            t0 = time.monotonic()
            self.run_phases(phases)
            self.get_logger().info(f"step {i} done in {time.monotonic() - t0:.1f} s")
        self.get_logger().info(f"plan done in {time.monotonic() - t_run:.1f} s")

    def replay(self, comp: Compiler):
        """Visit every taught pose of each arm (hover, down, up), one at a time, the other arm at home."""
        names = {a: [n for (b, n) in self.poses if b == a and n != "home"] for a in C.ARMS}
        if not self.prompt("both arms home"):
            return
        self.run_phases(comp.home())
        for a in C.ARMS:
            for n in names[a]:
                if not self.prompt(f"{a}: visit {n}"):
                    return
                out = []
                comp.goto(a, self.poses[(a, n)], out, label=f"replay {n}")
                comp._line(a, out, comp.ref[a].up(self.settings.hover_dz), label="up")
                self.check_workspace([{a: out}])
                self.run_phases([{a: out}])
            self.run_phases(comp.home((a,)))

    def hold_all(self):
        for io in self.arms.values():
            io.hold()


def main(argv=None):
    rclpy.init(args=argv, signal_handler_options=SignalHandlerOptions.NO)
    node = SkillsNode()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    code = 0
    try:
        node.execute()
    except KeyboardInterrupt:
        node.get_logger().warn("Ctrl-C: holding both arms")
        node.hold_all()
        code = 1
    except (Abort, CompileError) as e:
        node.get_logger().error(f"STOP: {e}")
        node.hold_all()
        code = 2
    finally:
        time.sleep(0.2)
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
