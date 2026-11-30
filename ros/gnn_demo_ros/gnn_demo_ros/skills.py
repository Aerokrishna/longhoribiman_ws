"""Plan acts -> motion primitives from the taught poses. Pure Python (no ROS), so it can be tested offline.

A joint step becomes a list of phases. A phase maps each arm to its primitives; the arms of one phase run in
parallel, and the next phase starts when both are done (lockstep). A normal joint step is one phase; the two-arm
carry is three phases (lift, over, lower) with equal durations for both arms, so the arms move on one clock.

Primitives
    Line(target, speed | duration)   straight line in the arm's base frame (min-jerk), then settle
    Grip(cmd)                        'open' | 'close' (fingers shut, for pushing) | 'grasp' (checked: something held)

Acts (the binding in skills.yaml says which taught pose a plan node means for each arm)
    move(a, n)        mode approach: back up to a safe height, over to the hover (pose + hover_dz), slowly down
                      mode hover:    the same, but stop at the hover (an empty hand going "to" the basket's spot)
                      a list of poses (drops into the basket): the k-th move to that node uses the k-th pose
    grasp(a, x)       Grip grasp (the move ended at the grasp pose)
    release(a, r)     Grip open (the next move goes up first)
    push(a, o, r)     close, to the push start (via its hover), straight to the push end at push speed, up, open
    carry(o, r)       lift, translate by each arm's (to - from) taught delta, lower; equal durations
    letgo(a)          open, up by hover_dz
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import act_str
from .geometry import Pose


@dataclass
class Line:
    target: Pose
    speed: float | None = None          # [m/s]; or a fixed duration
    duration: float | None = None       # [s]
    label: str = ""
    slow: bool = False                  # last approach / put down (tighter settle)


@dataclass
class Grip:
    cmd: str                            # open | close | grasp
    label: str = ""


@dataclass
class Settings:
    hover_dz: float = 0.15              # hover / pre-pose height above a taught pose [m]
    travel_speed: float = 0.10          # [m/s]
    approach_speed: float = 0.04        # last approach down to a taught pose [m/s]
    push_speed: float = 0.04
    carry_speed: float = 0.05
    carry_lift: float = 0.12            # lift before the carry's translation [m]
    set_down: float = 0.004             # the carried object is lowered to this far above its taught pose [m]
    ang_speed: float = 0.5              # [rad/s]
    min_duration: float = 0.4           # [s]
    speed_factor: float = 1.0           # scales every speed (start at 0.3-0.5 on the real robot)
    min_segment: float = 0.002          # shorter lines are skipped [m]
    max_peak_speed: float = 0.09        # hard cap on the reference's peak speed (min-jerk peak = 1.875 x mean); keep it
    #                                     below the arm's limit (dls_ik max_lin_vel), whatever speed_factor says [m/s]

    @staticmethod
    def from_dict(d: dict) -> "Settings":
        s = Settings()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, type(getattr(s, k))(v))
        return s


def line_duration(start: Pose, prim: Line, st: Settings) -> float:
    if prim.duration is not None:
        return prim.duration
    v = (prim.speed or st.travel_speed) * st.speed_factor
    d = start.dist(prim.target)
    return max(st.min_duration, d / v, PEAK * d / st.max_peak_speed,
               start.angle(prim.target) / (st.ang_speed * st.speed_factor))


PEAK = 1.875                            # peak / mean speed of a min-jerk profile


class CompileError(RuntimeError):
    pass


@dataclass
class Compiler:
    poses: dict                          # (arm, name) -> Pose
    binding: dict                        # skills.yaml 'binding'
    settings: Settings
    ref: dict                            # arm -> Pose: where the arm's reference is (start: measured / home)
    used: dict = field(default_factory=dict)   # (arm, node) -> how many moves to it so far (drop lists)

    # ------------------------------------------------------------------------------------------ helpers
    def pose(self, arm: str, name: str) -> Pose:
        try:
            return self.poses[(arm, name)]
        except KeyError:
            raise CompileError(f"pose {arm}/{name} is not taught (run the calibrate node)") from None

    def _line(self, arm, out, target: Pose, speed=None, label="", slow=False):
        if self.ref[arm].dist(target) < self.settings.min_segment and self.ref[arm].angle(target) < 0.01:
            return
        out.append(Line(target, speed=speed, label=label, slow=slow))
        self.ref[arm] = target

    def goto(self, arm: str, target: Pose, out: list, hover_only=False, label="", dz=None):
        """Up to a safe height, over to the hover above target (turning to its orientation), down to the hover, and
        (unless hover_only) slowly down to target. dz: hover height (default hover_dz; 0: target is in free space)."""
        st = self.settings
        h = target.up(st.hover_dz if dz is None else dz)
        z = max(self.ref[arm].p[2], h.p[2])
        self._line(arm, out, self.ref[arm].at_z(z), label=f"{label}: up")
        self._line(arm, out, h.at_z(z), label=f"{label}: over")
        self._line(arm, out, h, label=f"{label}: to hover")
        if not hover_only:
            self._line(arm, out, target, speed=st.approach_speed, label=f"{label}: approach", slow=True)

    def _bind_move(self, arm: str, node: str):
        b = (self.binding.get("moves", {}).get(arm) or {}).get(node)
        if b is None:
            raise CompileError(f"no binding for move({arm}, {node}) in skills.yaml binding.moves.{arm}")
        names = b["pose"] if isinstance(b["pose"], list) else [b["pose"]]
        k = self.used.get((arm, node), 0)
        if k >= len(names):
            raise CompileError(f"move({arm}, {node}) used {k + 1} times but only {len(names)} poses are bound")
        self.used[(arm, node)] = k + 1
        return self.pose(arm, names[k]), b.get("mode", "approach"), names[k]

    # ------------------------------------------------------------------------------------------ acts
    def act(self, x: dict) -> list[dict]:
        """Phases of one act (dict arm -> primitives)."""
        st, k = self.settings, x["kind"]
        label = act_str(x)
        a = x["arms"][0]
        out: list = []
        if k == "move":
            target, mode, name = self._bind_move(a, x["target"])
            self.goto(a, target, out, hover_only=(mode == "hover"), label=f"{label} [{name}]")
            return [{a: out}]
        if k == "grasp":
            return [{a: [Grip("grasp", label)]}]
        if k in ("release", "insert"):
            return [{a: [Grip("open", label)]}]
        if k == "letgo":
            out.append(Grip("open", label))
            self._line(a, out, self.ref[a].up(st.hover_dz), label=f"{label}: up")
            return [{a: out}]
        if k == "push":
            b = (self.binding.get("push", {}).get(a) or {}).get(f"{x['obj']}->{x['target']}")
            if b is None:
                raise CompileError(f"no binding for {label}: skills.yaml binding.push.{a}['{x['obj']}->{x['target']}']")
            p0, p1 = self.pose(a, b["start"]), self.pose(a, b["end"])
            out.append(Grip("close", f"{label}: close"))
            self.goto(a, p0, out, label=f"{label} start")
            self._line(a, out, p1, speed=st.push_speed, label=f"{label}: push", slow=True)
            self._line(a, out, p1.up(st.hover_dz), label=f"{label}: up")
            out.append(Grip("open", f"{label}: open"))
            return [{a: out}]
        if k == "carry":
            b = self.binding.get("carry", {}).get(f"{x['obj']}->{x['target']}")
            if b is None:
                raise CompileError(f"no binding for {label}: skills.yaml binding.carry['{x['obj']}->{x['target']}']")
            arms = x["arms"]
            delta = {c: self.pose(c, b[c][1]).p - self.pose(c, b[c][0]).p for c in arms}
            lift = np.array([0.0, 0.0, st.carry_lift])
            down = np.array([0.0, 0.0, -(st.carry_lift - st.set_down)])
            phases = []
            for name, d in (("lift", {c: lift for c in arms}), ("over", delta), ("lower", {c: down for c in arms})):
                dist = max(float(np.linalg.norm(d[c])) for c in arms)
                dur = max(st.min_duration, dist / (st.carry_speed * st.speed_factor), PEAK * dist / st.max_peak_speed)
                ph = {}
                for c in arms:
                    tgt = self.ref[c].moved(d[c])
                    ph[c] = [Line(tgt, duration=dur, label=f"{label}: {name}", slow=name == "lower")]
                    self.ref[c] = tgt
                phases.append(ph)
            return phases
        raise CompileError(f"no skill for {label}")

    def step(self, acts: list[dict]) -> list[dict]:
        """Phases of one joint step: the single-arm acts side by side in one phase; a two-arm act alone."""
        two = [x for x in acts if len(x["arms"]) == 2]
        if two:
            if len(acts) != 1:
                raise CompileError("a two-arm act must be alone in its joint step")
            return self.act(two[0])
        phase: dict = {}
        for x in acts:
            for ph in self.act(x):
                for arm, prims in ph.items():
                    if arm in phase:
                        raise CompileError(f"two acts for {arm} in one joint step")
                    phase[arm] = prims
        return [phase] if phase else []

    def home(self, arms=("left", "right")) -> list[dict]:
        """Open, up, and to the taught home pose (no approach: home is a free-space pose)."""
        ph = {}
        for a in arms:
            out = [Grip("open", "home: open")]
            self.goto(a, self.pose(a, "home"), out, hover_only=True, dz=0.0, label="home")
            ph[a] = out
        return [ph]

    def epilogue(self) -> list[dict]:
        """After the plan: both arms let go, go up, and go home."""
        ph = {}
        for a in ("left", "right"):
            out = [Grip("open", "end: open")]
            self._line(a, out, self.ref[a].up(self.settings.hover_dz), label="end: up")
            ph[a] = out
        return [ph] + self.home()


def carry_check(poses: dict, binding: dict) -> list[str]:
    """The carry deltas of the two arms are taught in different base frames, but their lengths must agree (the basket
    is rigid). Returns warnings."""
    out = []
    for key, b in (binding.get("carry") or {}).items():
        try:
            n = {c: float(np.linalg.norm(poses[(c, b[c][1])].p - poses[(c, b[c][0])].p)) for c in ("left", "right")}
        except KeyError:
            continue
        if abs(n["left"] - n["right"]) > 0.005:
            out.append(f"carry {key}: left moves {n['left'] * 100:.1f} cm, right {n['right'] * 100:.1f} cm "
                       f"(> 0.5 cm apart): re-teach the handle poses")
    return out


def describe(phases: list[dict]) -> str:
    lines = []
    for i, ph in enumerate(phases):
        for arm, prims in ph.items():
            for p in prims:
                if isinstance(p, Line):
                    how = f"{p.duration:.1f} s" if p.duration else f"{(p.speed or 0) * 100:.0f} cm/s" if p.speed else "travel"
                    lines.append(f"  [{i}] {arm:<5} line -> {p.target}  ({how})  {p.label}")
                else:
                    lines.append(f"  [{i}] {arm:<5} grip {p.cmd:<5}  {p.label}")
    return "\n".join(lines)
