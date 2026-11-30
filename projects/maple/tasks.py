"""Task definitions for MAPLE on the silos: scene, objects, initial-state sampler, staged reward, success, affordance
keypoints, enabled primitive types, sim-time budget.

T1 basket relay (scene env5_basket_relay = env4 with b-l at y = 0.60): put the bar x into the basket. The bar starts at xr, where only the right arm
reaches. The basket stands at b-r (y -0.33, right only), bm (0, both) or b-l (0.60, left only), jittered by +-2 cm (within the 3 cm the Z3
baseline's region check accepts). Ways to solve it: the right arm places it directly (b-r, bm); a handover to the left
arm, which drops it in (b-l); or the left arm pushes the basket towards the middle and the right arm drops it in.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import primitives as P                                           # noqa: E402

TABLE_Z = 0.95


def mapple_aff(x_reach: np.ndarray, keypoints: list[tuple[np.ndarray, float]]) -> float:
    """MAPLE: s_aff = max_p 1 - tanh(max(|x_reach - p| - tau, 0))."""
    return max((1.0 - np.tanh(max(np.linalg.norm(x_reach - p) - tau, 0.0)) for p, tau in keypoints), default=0.0)


@dataclass
class Task:
    name: str
    scene: str
    objects: dict                      # body -> {"half": (3,), ...}
    types: list[str]
    budget: float                      # sim seconds
    ws: dict = field(default_factory=lambda: {"x": (0.25, 0.95), "y": (-0.80, 0.80)})

    def sample(self, env, rng) -> dict:
        raise NotImplementedError

    def stage(self, env) -> float:
        raise NotImplementedError

    def success(self, env) -> bool:
        raise NotImplementedError

    def keypoints(self, env, prim: P.Prim) -> list[tuple[np.ndarray, float]] | None:
        """[(p, tau)] for the reaching location of `prim`; None: affordance 1 (release, atomic)."""
        raise NotImplementedError

    def affordance(self, env, prim: P.Prim, x: np.ndarray) -> float:
        kp = self.keypoints(env, prim)
        if kp is None:
            return 1.0
        xr = P.reach_point(prim, x)
        return 0.0 if xr is None else mapple_aff(xr, kp)


class T1(Task):
    REGIONS = ("b-l", "bm", "b-r")
    BASKET_INNER = 0.124          # inner half-width of the basket (walls at 0.124..0.130) [m], basket frame
    BASKET_FLOOR = -0.027         # top of the floor plate, relative to the body origin [m]
    BASKET_TOP = 0.055            # wall top (0.035) + 2 cm [m]

    def __init__(self, basket: str | None = None):
        super().__init__(
            name="t1", scene="optimality_benchmark/archive/env5_basket_relay",
            objects={"x": {"half": (0.02, 0.10, 0.02)}, "basket": {"half": (0.13, 0.13, 0.035)}},
            types=["reach_L", "reach_R", "grasp_L", "grasp_R", "push_L", "push_R", "release_L", "release_R",
                   "handover_LR", "handover_RL", "atomic_L", "atomic_R"],
            budget=60.0)
        self.basket_region = basket          # fix the basket's region (scripted checks); None: uniform

    def sample(self, env, rng):
        rb = env.robot
        region = self.basket_region or self.REGIONS[rng.integers(3)]
        jitter = lambda: np.r_[rng.uniform(-0.02, 0.02, 2), 0.0]                  # noqa: E731
        basket = rb.site_pos(region) + [0.0, 0.0, 0.035] + jitter()
        bar = rb.site_pos("xr") + [0.0, 0.0, 0.02] + jitter()
        return {"basket": (basket, 0.0), "x": (bar, rng.uniform(-np.radians(10), np.radians(10)))}

    def stage(self, env):
        """robosuite pick-place staging: reach 0.1 (shaped), grasp 0.35, lift + carry 0.35..0.5 (shaped), success 1."""
        if self.success(env):
            return 1.0
        rb = env.robot
        bar, basket = rb.body_pose("x")[0], rb.body_pose("basket")[0]
        d = min(np.linalg.norm(rb.tcp(a)[0] - bar) for a in ("left", "right"))
        r = 0.1 * (1.0 - np.tanh(10.0 * d))
        if env.held_by("x"):
            r = 0.35
            if bar[2] > TABLE_Z + 0.02 + 0.04:
                r = 0.35 + 0.15 * (1.0 - np.tanh(10.0 * np.linalg.norm((bar - basket)[:2])))
        return float(r)

    def success(self, env):
        """The bar's centre inside the basket's walls and above its floor, in the basket's own frame; not held, not
        touching the table, basket upright. Stricter than Z3's `in` check (world bounding box), which accepted
        push-only 'successes' in the T1 runs: a bar on the table under a tilted basket, and a bar outside the walls
        but inside the larger world box of a rotated basket."""
        rb = env.robot
        pb, Rb = rb.body_pose("basket")
        if env.held_by("x") or rb.contacts("x", "table") or Rb[2, 2] < 0.95:
            return False
        q = Rb.T @ (rb.body_pose("x")[0] - pb)               # bar centre in the basket frame
        return bool(np.all(np.abs(q[:2]) < self.BASKET_INNER) and self.BASKET_FLOOR < q[2] < self.BASKET_TOP)

    def keypoints(self, env, prim):
        rb = env.robot
        bar, basket = rb.body_pose("x")[0], rb.body_pose("basket")[0]
        return {"grasp": [(bar, 0.03)],
                "push": [(basket, 0.18)],
                "reach": [(basket + [0.0, 0.0, 0.10], 0.10)],
                "handover": [(np.array([0.40, 0.0, 1.20]), 0.15)],
                }.get(prim.kind, None if prim.kind in ("release", "atomic") else [])


TASKS = {"t1": T1}


def make(name: str, **kw) -> Task:
    return TASKS[name](**kw)
