"""Compile the exported plan with the fake (sim-layout) poses, without ROS:  python -m pytest test/ -q"""
from pathlib import Path

import numpy as np

from gnn_demo_ros import config as C
from gnn_demo_ros import fake_poses
from gnn_demo_ros.geometry import Pose
from gnn_demo_ros.skills import Compiler, Grip, Line, Settings, carry_check

CFG = Path(__file__).resolve().parents[1] / "config"
BASE_Y = {"left": 0.30, "right": -0.30}


def setup():
    data = fake_poses.poses()
    poses = {(a, n): Pose.from_dict(d) for a in C.ARMS for n, d in data[a].items()}
    sk = C.load_yaml(CFG / "skills.yaml")
    plan = C.load_plan(CFG / "plan_basket.yaml")
    st = Settings.from_dict(sk["motion"])
    comp = Compiler(poses, sk["binding"], st, {a: poses[(a, "home")] for a in C.ARMS})
    return poses, sk, plan, st, comp


def world(arm, p):
    return np.asarray(p) + np.array([0.0, BASE_Y[arm], 0.0])


def test_plan_compiles_and_ends_right():
    poses, sk, plan, st, comp = setup()
    assert len(plan) == 11
    phases = comp.home() + [ph for acts in plan for ph in comp.step(acts)]
    for ph in phases:                       # every target in the workspace box
        for arm, prims in ph.items():
            box = sk["workspace"][arm]
            for p in prims:
                if isinstance(p, Line):
                    assert all(box["min"][i] <= p.target.p[i] <= box["max"][i] for i in range(3)), (arm, p)
    # after the carry each hand is at its handle_right pose (+ set_down)
    for a in C.ARMS:
        want = poses[(a, "handle_right")].p + [0, 0, st.set_down]
        assert np.allclose(comp.ref[a].p, want, atol=1e-6), (a, comp.ref[a], want)
    # the right arm's two moves to bk-in used both drop poses
    assert comp.used[("right", "bk-in")] == 2


def test_grasps_and_releases():
    _, _, plan, _, comp = setup()
    grips = [p.cmd for acts in plan for ph in comp.step(acts) for prims in ph.values() for p in prims if isinstance(p, Grip)]
    assert grips.count("grasp") == 5        # lemon, apple, orange, two handles
    assert grips.count("open") == 4         # three releases + the push's open
    assert grips.count("close") == 1        # the push


def test_carry_is_synchronous():
    _, _, plan, _, comp = setup()
    for acts in plan[:-1]:
        comp.step(acts)
    phases = comp.step(plan[-1])
    assert len(phases) == 3
    for ph in phases:
        d = {a: ph[a][0].duration for a in C.ARMS}
        assert d["left"] == d["right"] and d["left"] > 0


def test_carry_check_fake_consistent():
    poses, sk, *_ = setup()
    assert carry_check(poses, sk["binding"]) == []


def test_hands_apart_at_step_ends():
    """Where both hands end each joint step, they are > 10 cm apart (world, sim layout)."""
    _, _, plan, _, comp = setup()
    for acts in plan:
        comp.step(acts)
        d = np.linalg.norm(world("left", comp.ref["left"].p) - world("right", comp.ref["right"].p))
        assert d > 0.10, (acts, d)
