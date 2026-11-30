"""Poses (position + quaternion x, y, z, w) and the interpolation the skills use. No ROS here."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def q_norm(q) -> np.ndarray:
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def q_dot(a, b) -> float:
    return float(np.dot(q_norm(a), q_norm(b)))


def q_angle(a, b) -> float:
    """Rotation angle between two orientations [rad]."""
    return 2.0 * float(np.arccos(min(1.0, abs(q_dot(a, b)))))


def slerp(a, b, t: float) -> np.ndarray:
    a, b = q_norm(a), q_norm(b)
    d = float(np.dot(a, b))
    if d < 0.0:                       # shortest way round
        b, d = -b, -d
    if d > 0.9995:
        return q_norm(a + t * (b - a))
    th = np.arccos(d)
    return (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)


def min_jerk(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * t * (10 - 15 * t + 6 * t * t)


@dataclass
class Pose:
    p: np.ndarray            # [m], in the arm's base frame
    q: np.ndarray            # x, y, z, w

    def __post_init__(self):
        self.p = np.asarray(self.p, float).reshape(3)
        self.q = q_norm(self.q)

    def up(self, dz: float) -> "Pose":
        return Pose(self.p + np.array([0.0, 0.0, dz]), self.q.copy())

    def moved(self, dp) -> "Pose":
        return Pose(self.p + np.asarray(dp, float), self.q.copy())

    def at_z(self, z: float) -> "Pose":
        return Pose(np.array([self.p[0], self.p[1], z]), self.q.copy())

    def with_q(self, q) -> "Pose":
        return Pose(self.p.copy(), q)

    def dist(self, other: "Pose") -> float:
        return float(np.linalg.norm(self.p - other.p))

    def angle(self, other: "Pose") -> float:
        return q_angle(self.q, other.q)

    def lerp(self, other: "Pose", s: float) -> "Pose":
        return Pose(self.p + s * (other.p - self.p), slerp(self.q, other.q, s))

    def to_dict(self) -> dict:
        return {"position": [round(float(v), 5) for v in self.p], "quaternion": [round(float(v), 6) for v in self.q]}

    @staticmethod
    def from_dict(d: dict) -> "Pose":
        return Pose(d["position"], d["quaternion"])

    def __repr__(self):
        return f"Pose(p=[{self.p[0]:.3f}, {self.p[1]:.3f}, {self.p[2]:.3f}])"
