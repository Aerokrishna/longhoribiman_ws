"""Write a taught-poses file from the sim layout (bases at y = +/-0.30 m, table 0.20 m above the bases), to test the
nodes with fake_arms before anything is taught on the robot.

    ros2 run gnn_demo_ros fake_poses            # -> config/taught_poses_fake.yaml
"""
from __future__ import annotations

import sys

from . import config as C

TOP_DOWN = [1.0, 0.0, 0.0, 0.0]       # x, y, z, w: TCP z axis pointing down
BASE_Y = {"left": 0.30, "right": -0.30}
TABLE = 0.20                          # table top above the bases [m]

# world (sim frame: x forward, y left), z above the table
WORLD = {
    "left": {
        "home": (0.40, 0.30, 0.35),
        "apple_l1": (0.45, 0.35, 0.035),
        "push_start": (0.55, 0.755, 0.03),        # basket (half width 0.18) at home (0.55, 0.55): outside its +y wall
        "push_end": (0.55, 0.205, 0.03),          # the same contact with the basket at mid (0.55, 0.00)
        "drop_L": (0.55, 0.08, 0.12),
        "handle_mid": (0.55, 0.16, 0.08),
        "handle_right": (0.55, -0.09, 0.08),      # basket at bk-right (0.55, -0.25)
    },
    "right": {
        "home": (0.40, -0.30, 0.35),
        "orange_r1": (0.45, -0.40, 0.035),
        "lemon_r2": (0.60, -0.25, 0.035),
        "drop_R1": (0.50, -0.08, 0.12),
        "drop_R2": (0.60, -0.08, 0.12),
        "handle_mid": (0.55, -0.16, 0.08),
        "handle_right": (0.55, -0.41, 0.08),
    },
}


def poses() -> dict:
    out = {"meta": {"note": "FAKE poses from the sim layout, for testing with fake_arms only"}}
    for arm, d in WORLD.items():
        out[arm] = {n: {"position": [x, y - BASE_Y[arm], TABLE + z], "quaternion": TOP_DOWN} for n, (x, y, z) in d.items()}
    return out


def main(argv=None):
    name = (argv or sys.argv[1:] or ["taught_poses_fake.yaml"])[0]
    path = C.resolve(name)
    C.save_yaml(path, poses(), header="FAKE taught poses (sim layout), written by gnn_demo_ros/fake_poses.py")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
