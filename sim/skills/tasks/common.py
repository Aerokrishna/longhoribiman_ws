"""Helpers shared by the hardcoded task recipes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from ..robot import BimanualRobot
from ..silos import Skill

DOWN = np.array([0.0, 0.0, -1.0])


def frame(z, y) -> np.ndarray:
    """Hand rotation with approach axis z and finger closing axis y (y is orthogonalised against z)."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    y = np.asarray(y, float)
    y = y - z * z.dot(y)
    y /= np.linalg.norm(y)
    return np.column_stack((np.cross(y, z), y, z))


def top_down(close_dir) -> np.ndarray:
    """Hand pointing straight down, fingers closing along the horizontal direction `close_dir`."""
    return frame(DOWN, close_dir)


def facing(close_dir, ref=(1.0, 0.0, 0.0)) -> np.ndarray:
    """`close_dir` flipped if needed so it points along +ref (keeps the wrist away from its limit)."""
    c = np.asarray(close_dir, float)
    return c if c.dot(ref) >= 0.0 else -c


def axis_closest(R: np.ndarray, direction) -> np.ndarray:
    """Column of R (signed) most aligned with `direction`."""
    d = np.asarray(direction, float)
    k = int(np.argmax(np.abs(R.T @ d)))
    return R[:, k] * np.sign(R[:, k].dot(d))


def above(p, dz: float):
    return np.asarray(p, float) + np.array([0.0, 0.0, dz])


def body_points(robot: BimanualRobot, body: str, collision_only: bool = True) -> np.ndarray:
    """World coordinates of a body's mesh vertices (primitive geoms: the corners of their bounding boxes)."""
    m, d = robot.m, robot.d
    b = m.body(body).id
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or (collision_only and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        R, c = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            pts.append(v @ R.T + c)
        else:
            ac, ah = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            corners = ac + ah * np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
            pts.append(corners @ R.T + c)
    return np.concatenate(pts)


def body_box(robot: BimanualRobot, body: str, collision_only: bool = True):
    """World axis-aligned bounding box (lo, hi) of a body's geoms."""
    pts = body_points(robot, body, collision_only)
    return pts.min(0), pts.max(0)


@dataclass
class Task:
    """A hardcoded task: environment, the variant whose sampled initial states are used, recipe and check."""

    name: str
    env: str
    plan: Callable[[BimanualRobot], Skill]
    success: Callable[[BimanualRobot], bool]
    variant: str | None = None                      # randomised variant to draw initial states from
    setup: Callable[[BimanualRobot], None] = lambda robot: None
    timeout: float = 60.0
    notes: str = ""
    info: dict = field(default_factory=dict)
