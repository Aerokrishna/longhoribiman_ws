"""Scripted physical disturbances for the real-time policy runs (run_sim.py --perturb).

    drop-move   the hand carrying object o to a region opens halfway there (horizontally): o falls onto the table
    drop-place  the hand bringing o to its goal region opens PLACE_EARLY before it (horizontally), while it is still
                up at the carrying height: o falls next to its target
    displace    while an arm moves to take o, a person moves o to a free spot on the other arm's side; the arm
                arrives at the empty place

Each fires once per run. Afterwards the object rests where the task has no region: run_sim.py adds one there (a
place that perception reports, reached by the arm(s) on that side) and the policy goes on from the new state.
"""
from __future__ import annotations

import numpy as np

KINDS = ("drop-move", "drop-place", "displace")
TABLE = 0.95                 # table top [m]
PLACE_EARLY = 0.12           # drop-place: the hand opens this far (horizontally) before the place [m]
DISPLACE_AFTER = 1.0         # displace: this long after the arm started its move [s]

# env -> kind -> object (displace: object and where it is put, on the other arm's side)
SCRIPT = {
    "env1": {"drop-move": "lemon", "drop-place": "banana", "displace": ("banana", (0.62, 0.55))},
    "env2": {"drop-move": "plum", "drop-place": "banana", "displace": ("lemon", (0.55, -0.22))},
    "env5": {"drop-move": "plum", "drop-place": "peach", "displace": ("lemon", (0.46, -0.26))},
}


class Disturber:
    def __init__(self, env: str, kinds, sc, T):
        if env not in SCRIPT:
            raise SystemExit(f"--perturb: no disturbances scripted for {env} (have {', '.join(SCRIPT)})")
        self.sc, self.T = sc, T
        self.todo = {k: SCRIPT[env][k] for k in kinds}
        self.start: dict = {}            # (kind, id of the running record) -> where the object was when it started

    def _xy(self, o):
        return self.sc.pose(self.sc.objects[o]["body"])[0]

    def _drop(self, a: str, o: str):
        sc = self.sc
        sc.robot.gripper(a, 1.0)
        sc.held.pop(a, None)
        sc.held_obj.pop(a, None)

    def tick(self, running: dict) -> str | None:
        """Fire a disturbance whose moment has come; returns a line for the log, or None."""
        sc, T, rb = self.sc, self.T, self.sc.robot
        for rec in {id(v): v for v in running.values()}.values():
            x, s0 = rec["x"], rec["before"]
            if x.kind != "move" or x.target not in T.regions or T.regions[x.target].role == "air":
                continue
            a = x.arms[0]
            o = s0.hold[a]
            if o is None:                                                 # an empty hand going to take something
                spec = self.todo.get("displace")
                if spec and s0.loc.get(spec[0]) == x.target and rb.t - rec["t"] >= DISPLACE_AFTER:
                    self._displace(*spec)
                    del self.todo["displace"]
                    return f"DISTURB displace: {spec[0]} moved to {spec[1]} while {a} reaches for it"
                continue
            if o not in T.objects or sc.held_obj.get(a) != o:
                continue
            p = self._xy(o)
            goal = sc.region_site(x.target)
            p0 = self.start.setdefault(id(rec), p.copy())
            if self.todo.get("drop-move") == o:
                total = np.linalg.norm((goal - p0)[:2])
                if total > 0.15 and np.linalg.norm((p - p0)[:2]) >= 0.5 * total:
                    self._drop(a, o)
                    del self.todo["drop-move"]
                    return f"DISTURB drop-move: {a} drops {o} on the way to {x.target}"
            if self.todo.get("drop-place") == o and T.goal.get(o) == x.target:
                if np.linalg.norm((goal - p)[:2]) <= PLACE_EARLY and np.linalg.norm((p - p0)[:2]) > 0.05:
                    self._drop(a, o)
                    del self.todo["drop-place"]
                    return f"DISTURB drop-place: {a} drops {o} just before {x.target}"
        return None

    def _displace(self, o: str, xy):
        sc = self.sc
        m, d = sc.robot.m, sc.robot.d
        b = m.body(sc.objects[o]["body"])
        j = int(b.jntadr[0])
        qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        d.qpos[qa:qa + 3] = [xy[0], xy[1], TABLE + sc.rest(o) + 0.002]
        d.qvel[va:va + 6] = 0.0
        import mujoco
        mujoco.mj_forward(m, d)


def speed(sc, o: str) -> float:
    m, d = sc.robot.m, sc.robot.d
    j = int(m.body(sc.objects[o]["body"]).jntadr[0])
    va = int(m.jnt_dofadr[j])
    return float(np.linalg.norm(d.qvel[va:va + 3]))
