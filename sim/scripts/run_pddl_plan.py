#!/usr/bin/env python
"""Execute a joint PDDL plan (projects/z3_smt) on its optimality_benchmark scene with the skill silos.

Each joint step A_t = (a_left, a_right) becomes one skill, built when the step starts (poses come from the live
scene through the map of sim/tools/pddl_map.py):

    move-to                  sigma1 MoveTo to the hover pose of the region; two in one step: sigma2 SyncMoveTo
    grasp                    sigma1 down to the grasp, sigma3 close, sigma1 back up
    release / release-into   sigma1 down to the place / drop pose, sigma3 open, sigma1 back up
    stack                    as release, on top of the item below
    insert                   sigma1 down until the item is just above the hole, sigma7 Insert, sigma3 open, sigma1 up
    grasp-handle             sigma1 down to the pinch point, sigma3 close
    release-*handle*         sigma3 open, sigma1 up (a self-closing drawer then shuts on its spring)
    pull-open                sigma8 TcpMove along the drawer's opening direction
    lift / lower             sigma4 SpatialSync by +-LIFT along z (lower: down to the spot the body stands at)
    carry / carry-onto       sigma4 SpatialSync over the target spot (high enough to clear what stands there)
    handover                 sigma5 Handover (the hands are already at the point)
    push                     sigma3 close, sigma1 down behind the item, sigma9 Push until it reaches the target
    an idle arm that grips   sigma6 Hold

Both arms' skills of a step run in Parallel. After each step the observable facts (holding, gripping, at, in,
lifted, closed, tray-at) read from the sim are compared with the plan's symbolic state; at the end the goal is checked.

    python sim/scripts/run_pddl_plan.py env2 --viewer
    python sim/scripts/run_pddl_plan.py env3 --objective duration
    python sim/scripts/run_pddl_plan.py env1 --plan projects/search_based/out/env1_long_horizon__oracle__steps.json
    python sim/scripts/run_pddl_plan.py env1 --replan          # plan now instead of reading projects/z3_smt/out

Build the map first: python sim/tools/pddl_map.py
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "projects" / "common"))   # joint, pddl_ground
sys.path.insert(0, str(ROOT / "projects" / "z3_smt"))   # smt_planner

import numpy as np                                                       # noqa: E402

import smt_planner                                                       # noqa: E402
from joint import table                                                  # noqa: E402
from pddl_ground import load                                             # noqa: E402
from sim.skills import BimanualRobot, Wait, run                          # noqa: E402
from sim.skills.silos import (Close, Handover, Hold, Insert, MoveTo, Open, Parallel, Push, Sequence, Skill,  # noqa: E402
                              SpatialSync, SyncMoveTo, TcpMove)
from sim.skills.tasks.common import DOWN, axis_closest, body_box, facing, frame, top_down     # noqa: E402

SUITE = ROOT / "sim" / "envs" / "optimality_benchmark"
DOMAIN = ROOT / "pddl" / "domains" / "bimanual_silos.pddl"
OUT = ROOT / "projects" / "z3_smt" / "out"

HOVER = 0.15             # hover height above a grasp / place pose [m]
WAIT_ABOVE = 0.15        # an empty hand going where the other hand is (or goes) waits this much higher [m]
APPROACH = 0.10          # pre-grasp distance in front of a drawer handle [m]
SLOW = 0.08              # speed of the last approach and the place [m/s]
PLACE_CLEAR = 0.005      # an item is put down this far above its resting height [m]
LIFT = 0.15              # sigma4 lift / lower distance [m]
BAR_GRIP = 0.05          # bars are held this far from their centre, towards the holding arm [m]
BAR_TILT = np.radians(20.0)   # hands on a bar lean away from its centre (keeps two wrists apart)
SIGN = {"left": 1.0, "right": -1.0}   # +y is the left arm's side
PUSH_GAP = 0.025         # fingertips start this far behind the pushed item [m]
PULL = 0.95              # a drawer is pulled to this fraction of its travel
TRAY_AT = 0.06           # a tray / two-handed body is at a spot while its centre is this close to the spot's [m]
CARRY_CLEAR = 0.06       # a carried body's base passes this high over the spot it goes to [m]
SET_DOWN = 0.004         # a body is lowered to this height above its spot [m]
INSERT_ABOVE = 0.045     # sigma7 starts with the item's centre this far above its inserted rest pose [m]
DROP = [(0.0, 0.0), (0.045, 0.0), (-0.045, 0.0), (0.0, 0.05), (0.045, 0.05), (-0.045, 0.05)]  # into a container:
                         # first free point (x, y outward) around the opening, so dropped items do not pile up [m]
OBSERVED = ("holding", "gripping", "at", "in", "lifted", "closed", "tray-at")


class Call(Skill):
    """Run a function once (bookkeeping between silos); drives no arm."""

    def __init__(self, fn):
        self.fn, self.timeout = fn, 1.0

    def update(self, robot):
        self.fn(robot)
        return True


def up(pose, dz: float):
    p, R = pose
    return p + np.array([0.0, 0.0, dz]), R


class Grounding:
    """Poses and observed facts of the map's symbols in the live scene."""

    def __init__(self, robot: BimanualRobot, smap: dict):
        self.robot, self.map = robot, smap
        self.items, self.regions, self.bodies = smap["items"], smap["regions"], smap["bodies"]
        self.home = {a: robot.target[a] for a in smap["arms"]}
        self.z0 = {b: robot.body_pose(b)[0][2] for b, info in self.bodies.items() if info["movable"]}
        self.spots = [r for r, info in self.regions.items() if info["kind"] == "spot"]
        self.held: dict[str, tuple[np.ndarray, np.ndarray]] = {}   # arm -> (TCP - item centre (world), hand R)
        self._fingers = {a: {robot.m.body(f"{a}_left_finger").id, robot.m.body(f"{a}_right_finger").id}
                         for a in smap["arms"]}

    # ------------------------------------------------------------------ poses
    def site(self, region: str) -> np.ndarray:
        info = self.regions[region]
        if "site" not in info:                  # a region added at run time (where a dropped item came to rest)
            return np.array(info["pos"], dtype=float)
        return self.robot.site_pos(info["site"])

    def rest_z(self, item: str) -> float:
        """Height of the item's centre above its support (half its world-z extent)."""
        _, R = self.robot.body_pose(item)
        return float((np.abs(R) @ np.array(self.items[item]["half"]))[2])

    def grasp(self, item: str, arm: str):
        """Grasp pose of `arm` on the item where it is now."""
        p, R = self.robot.body_pose(item)
        it = self.items[item]
        if it["shape"] == "bar":
            ax = R[:, it["long_axis"]] * np.sign(R[:, it["long_axis"]][1] or 1.0)     # long axis towards +y
            return self._bar_grasp(p, ax, arm)
        return p + np.array([0.0, 0.0, 0.005]), top_down(facing(axis_closest(R, [1.0, 0.0, 0.0])))

    def _bar_grasp(self, centre, ax, arm: str):
        s = SIGN[arm]
        across = facing(np.cross(ax, [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0])
        return centre + s * BAR_GRIP * ax, frame(DOWN - s * np.tan(BAR_TILT) * ax, across)

    def _drawer(self, region: str) -> dict | None:
        body = self.bodies[self.regions[region]["body"]]
        return body if "open_dir" in body else None

    def handle(self, region: str):
        """Grasp on a handle. Drawer: the hand points into the drawer (against its opening direction), fingers
        closing vertically on the handle bar, TCP on the bar's axis (as the PerAct^2 drawer recipe). Otherwise a
        top-down pinch across the wall the handle site sits on (the body axis closest to the site's offset)."""
        p = self.site(region)
        drawer = self._drawer(region)
        if drawer is not None:
            return p, frame(-np.array(drawer["open_dir"]), [0.0, 0.0, 1.0])
        pb, Rb = self.robot.body_pose(self.regions[region]["body"])
        u = axis_closest(Rb, p - pb)
        ref = [1.0, 0.0, 0.0] if abs(u[0]) >= abs(u[1]) else [0.0, 1.0, 0.0]
        return p, top_down(facing(u, ref))

    def handle_pre(self, region: str):
        """Pre-grasp: APPROACH back along the hand's approach axis for a drawer bar, HOVER above for a pinch."""
        p, R = self.handle(region)
        if self._drawer(region) is not None:
            return p - APPROACH * R[:, 2], R
        return up((p, R), HOVER)

    def push_dir(self, region: str) -> np.ndarray:
        d = self.site(self.regions[region]["push_to"]) - self.site(region)
        d[2] = 0.0
        return d / np.linalg.norm(d)

    def push_start(self, item: str, region: str):
        """Closed fingers just behind the item (opposite the push direction), at its centre height."""
        d = self.push_dir(region)
        p, R = self.robot.body_pose(item)
        extent = float(np.abs(d) @ (np.abs(R) @ np.array(self.items[item]["half"])))
        return p - (extent + PUSH_GAP) * d, top_down(facing(np.cross([0.0, 0.0, 1.0], d), [0.0, 1.0, 0.0]))

    def site_open(self, region: str) -> np.ndarray:
        """The site, but for one on a drawer where it will be once the drawer is pulled open (a move there can
        start while the other arm is still pulling)."""
        p, on = self.site(region), self.regions[region].get("on")
        if on is None:
            return p
        body = self.bodies[on]
        left = max(PULL * body["travel"] - abs(self.robot.qpos(body["joint"])), 0.0)
        return p + left * np.array(body["open_dir"])

    def drop_point(self, item: str, region: str) -> np.ndarray:
        """Release point over a container opening: the first of DROP around the site with no other item under it."""
        s = self.site(region)
        out = np.sign(s[1] - self.robot.body_pose(self.regions[region]["container"])[0][1]) or 1.0
        others = [self.robot.body_pose(o)[0] for o in self.items if o != item]
        for dx, dy in DROP:
            c = s + np.array([dx, out * dy, 0.0])
            if all(np.linalg.norm(q[:2] - c[:2]) > 0.035 for q in others):
                return c
        return s

    def centre_target(self, item: str, region: str) -> np.ndarray:
        """Where the item's centre goes when put at the region."""
        if self.regions[region]["kind"] == "opening":
            return self.drop_point(item, region)
        return self.site_open(region) + np.array([0.0, 0.0, self.rest_z(item) + PLACE_CLEAR])

    def carry(self, arm: str, centre: np.ndarray):
        """TCP pose that puts the held item's centre at `centre` (the arm's current target if it holds nothing any
        more, e.g. the item slipped out while a tracking move was carrying it)."""
        if arm not in self.held:
            return self.robot.target[arm]
        dp, R = self.held[arm]
        return centre + dp, R

    def turn_for(self, arm: str, region: str) -> None:
        """Into a drawer, turn the held item's hand about the vertical so its fingers close across the drawer's
        opening direction: the hand is then narrow between the drawer front and the cabinet."""
        on = self.regions[region].get("on")
        if on is None or arm not in self.held:
            return
        dp, R = self.held[arm]
        R_new = top_down(facing(np.cross([0.0, 0.0, 1.0], self.bodies[on]["open_dir"]), [0.0, 1.0, 0.0]))
        turn = R_new @ R.T                                         # about the vertical: both hands point down
        self.held[arm] = (turn @ dp, R_new)

    def record(self, arm: str, item: str):
        p_obj = self.robot.body_pose(item)[0]
        self.held[arm] = (self.robot.tcp(arm)[0] - p_obj, self.robot.target[arm][1].copy())

    # ------------------------------------------------------------------ observed facts
    def touching(self, arm: str, body: str) -> bool:
        """Both fingers of `arm` touch `body` (exact body, not a name prefix)."""
        b = self.robot.m.body(body).id
        touched = set()
        for c in self.robot.d.contact[:self.robot.d.ncon]:
            b1, b2 = self.robot.m.geom_bodyid[c.geom1], self.robot.m.geom_bodyid[c.geom2]
            for f, o in ((b1, b2), (b2, b1)):
                if o == b and f in self._fingers[arm]:
                    touched.add(f)
        return touched == self._fingers[arm]

    def holds(self, atom: tuple) -> bool:
        pred, *args = atom
        if pred in ("holding", "gripping"):
            return self.touching(args[0], args[1])
        if pred == "lifted":
            p = self.robot.body_pose(args[0])[0]
            base = self.z0[args[0]]
            if self.spots:      # the height of the spot it stands over (a table spot, or the top of a tower)
                base = self.site(min(self.spots, key=lambda r: np.linalg.norm(self.site(r)[:2] - p[:2])))[2]
            return p[2] > base + 0.05
        if pred == "tray-at":
            p, s = self.robot.body_pose(args[0])[0], self.site(args[1])
            return bool(np.linalg.norm(p[:2] - s[:2]) < TRAY_AT)     # over the spot, lifted or set down
        if pred == "closed":
            return abs(self.robot.qpos(self.bodies[args[0]]["joint"])) < 0.01
        item = args[0]
        if any(self.touching(a, item) for a in self.map["arms"]):
            return False
        p = self.robot.body_pose(item)[0]
        if pred == "at":
            s = self.site(args[1])
            return bool(np.linalg.norm(p[:2] - s[:2]) < 0.03 and abs(p[2] - s[2] - self.rest_z(item)) < 0.015)
        if pred == "in":
            lo, hi = body_box(self.robot, args[1])
            return bool(np.all(p[:2] > lo[:2]) and np.all(p[:2] < hi[:2]) and lo[2] < p[2] < hi[2] + 0.02)
        raise ValueError(atom)


class Executor:
    """Turns one joint step (ground actions + the planned symbolic state before it) into a skill."""

    def __init__(self, g: Grounding, task, track: bool = False):
        self.g, self.task = g, task
        self.track = track        # moves onto objects follow them while they move (re-aimed every control tick)

    def _true(self, state, pred: str, *args) -> bool:
        i = self.task.index.get((pred, *args))
        return i is not None and i in state

    def _held_item(self, state, arm: str) -> str | None:
        return next((o for o in self.g.items if self._true(state, "holding", arm, o)), None)

    def _item_at(self, state, region: str) -> str | None:
        return next((o for o in self.g.items if self._true(state, "at", o, region)), None)

    def move_goal(self, arm: str, region: str, state):
        """Hover pose for `arm` at `region` (a callable, evaluated when the move starts)."""
        g, info = self.g, self.g.regions[region]
        kind, held = info["kind"], self._held_item(state, arm)
        if kind == "home":
            return g.home[arm]
        if held is not None:
            if kind == "air":
                return lambda rb: g.carry(arm, g.site(region))
            return lambda rb: (g.turn_for(arm, region), up(g.carry(arm, g.centre_target(held, region)), HOVER))[1]
        if kind == "handle":
            return lambda rb: g.handle_pre(region)
        if kind == "air":     # receiver: pre-grasp on a bar whose centre will be at the point
            def pre(rb):
                p, R = g._bar_grasp(g.site(region), np.array([0.0, 1.0, 0.0]), arm)
                return p - 0.10 * R[:, 2], R
            return pre
        item = self._item_at(state, region)
        if item is not None and g.items[item].get("heavy"):
            return lambda rb: up(g.push_start(item, region), HOVER)
        if item is not None:
            return lambda rb: up(g.grasp(item, arm), HOVER)
        return lambda rb: (g.site(region) + np.array([0.0, 0.0, HOVER]), top_down([1.0, 0.0, 0.0]))

    def skill(self, action, state) -> Skill:
        g, s, a = self.g, action.schema, action.args
        if s == "move-to":
            return MoveTo(a[0], self.move_goal(a[0], a[2], state), track=self.track)
        if s == "grasp":
            arm, item = a[0], a[1]
            return Sequence(MoveTo(arm, lambda rb: g.grasp(item, arm), lin_vel=SLOW, track=self.track), Close(arm),
                            Call(lambda rb: g.record(arm, item)),
                            MoveTo(arm, lambda rb: up(rb.target[arm], HOVER)))
        if s in ("release", "release-into", "stack"):
            arm, item, region = a[0], a[1], (a[2] if s == "stack" else a[-1])
            return Sequence(MoveTo(arm, lambda rb: g.carry(arm, g.centre_target(item, region)), lin_vel=SLOW,
                                   track=self.track),
                            Open(arm), Call(lambda rb: g.held.pop(arm, None)),
                            MoveTo(arm, lambda rb: up(rb.target[arm], HOVER)))
        if s == "grasp-handle":
            arm, region = a[0], a[2]
            return Sequence(MoveTo(arm, lambda rb: g.handle(region), lin_vel=SLOW, track=self.track), Close(arm))
        if s in ("release-tray-handle", "release-handle", "release-handle-closing"):
            arm = a[0]
            if s != "release-tray-handle":       # off a drawer bar: back out along the approach axis first
                return Sequence(Open(arm), TcpMove(arm, dp=(0.0, 0.0, -APPROACH)),
                                MoveTo(arm, lambda rb: up(rb.target[arm], HOVER)))
            return Sequence(Open(arm), MoveTo(arm, lambda rb: up(rb.target[arm], HOVER)))
        if s == "pull-open":
            arm, body = a[0], g.bodies[a[1]]
            dp = PULL * body["travel"] * np.array(body["open_dir"])
            return TcpMove(arm, dp=g.robot.target[arm][1].T @ dp, lin_vel=0.06)
        if s == "push":
            arm, item, frm, to = a
            d = g.push_dir(frm)
            target = g.site(to)
            reached = lambda rb: float((rb.body_pose(item)[0] - target)[:2] @ d[:2]) >= -0.005
            dist = float(np.linalg.norm((target - g.site(frm))[:2])) + 0.03
            return Sequence(Close(arm), MoveTo(arm, lambda rb: g.push_start(item, frm), lin_vel=SLOW, track=self.track),
                            Push(arm, d, dist, until=reached), MoveTo(arm, lambda rb: up(rb.target[arm], HOVER)),
                            Open(arm))
        if s == "insert":
            arm, item, region = a
            above = lambda rb: g.carry(arm, g.centre_target(item, region) + np.array([0.0, 0.0, INSERT_ABOVE]))
            return Sequence(MoveTo(arm, above, lin_vel=SLOW, track=self.track), Insert(arm, INSERT_ABOVE),
                            Open(arm), Call(lambda rb: g.held.pop(arm, None)),
                            MoveTo(arm, lambda rb: up(rb.target[arm], HOVER)))
        if s in ("carry", "carry-onto"):
            body, to = a[2], a[4]
            p, site = g.robot.body_pose(body)[0], g.site(to)
            goal = np.array([site[0], site[1], max(p[2], site[2] + CARRY_CLEAR)])
            return SpatialSync(delta=(goal - p, [0.0, 0.0, 0.0]))
        if s == "lift":
            return SpatialSync(delta=([0.0, 0.0, LIFT], [0.0, 0.0, 0.0]))
        if s == "lower":
            body = a[2]
            spot = next((r for r in g.spots if self._true(state, "tray-at", body, r)), None)
            if spot is None:
                return SpatialSync(delta=([0.0, 0.0, -LIFT], [0.0, 0.0, 0.0]))
            dz = g.site(spot)[2] + SET_DOWN - g.robot.body_pose(body)[0][2]
            return SpatialSync(delta=([0.0, 0.0, dz], [0.0, 0.0, 0.0]))
        if s == "handover":
            giver, receiver, item, region = a
            def bookkeep(rb):                  # who holds it now (the receiver, unless its grasp missed)
                if g.touching(receiver, item):
                    g.record(receiver, item)
                    g.held.pop(giver, None)
            return Sequence(Handover(giver, receiver, point=g.carry(giver, g.site(region))[0],
                                     receiver_grasp=lambda rb: g.grasp(item, receiver), obj=item),
                            Call(bookkeep))
        raise NotImplementedError(f"no sim execution for {action.name} yet")

    def _shared(self, actions, state, arm: str, region: str) -> bool:
        """`arm` (empty-handed) moves to a non-air region the other hand is at and stays at, or also goes to: the
        symbolic model lets two hands share a region, so the empty one waits above the other."""
        if self.g.regions[region]["kind"] == "air" or self._held_item(state, arm) is not None:
            return False
        other = next(a for a in self.g.map["arms"] if a != arm)
        moving = {x.args[0]: x.args[2] for x in actions if x.schema == "move-to"}
        if other in moving:
            return moving[other] == region
        return self._true(state, "hand-at", other, region)

    def _goal(self, actions, state, arm: str, region: str):
        goal = self.move_goal(arm, region, state)
        if not self._shared(actions, state, arm, region):
            return goal
        return lambda rb: up(goal(rb) if callable(goal) else goal, WAIT_ABOVE)

    def parts(self, actions, state) -> list[tuple[list, Skill]]:
        """The step as (actions, skill) parts that run side by side: both moves on one sigma2 phase, else one part
        per action, plus sigma6 Hold for an idle arm that grips a body (no action)."""
        moves = [x for x in actions if x.schema == "move-to"]
        if len(moves) == 2:                                    # sigma2: both arms on one shared phase
            goals = {x.args[0]: self._goal(actions, state, x.args[0], x.args[2]) for x in moves}
            return [(moves, SyncMoveTo(goals["left"], goals["right"], track=self.track))]
        out = [([x], MoveTo(x.args[0], self._goal(actions, state, x.args[0], x.args[2]), track=self.track)
                if x.schema == "move-to" else self.skill(x, state)) for x in actions]
        busy = {arm for x in actions for arm in x.arms}
        for arm in self.g.map["arms"]:                          # sigma6 for an idle arm that grips a body
            if arm not in busy and any(self._true(state, "gripping", arm, b) for b in self.g.bodies):
                out.append(([], Hold(arm)))
        return out

    def step(self, actions, state) -> Skill:
        skills = [sk for _, sk in self.parts(actions, state)]
        return skills[0] if len(skills) == 1 else Parallel(*skills)


def load_plan(task, env: str, args) -> tuple[list, str]:
    path = Path(args.plan).resolve() if args.plan else OUT / f"{env}__smt__{args.objective}.json"
    if not args.replan and path.exists():
        data = json.loads(path.read_text())
        if "actions" not in data:
            sys.exit(f"{path} has no 'actions'; re-run projects/z3_smt/run.py to regenerate it")
        by_name = {a.name: a for a in task.actions}
        return [[by_name[n] for n in step] for step in data["actions"]], str(path.relative_to(ROOT))
    plan, stats = smt_planner.plan(task, args.objective)
    if plan is None:
        sys.exit("no plan")
    return plan, f"SMT planner now ({args.objective}, {stats['time']:.1f} s)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("env", help="scene in sim/envs/optimality_benchmark, or a prefix of one (env1, env2, ...)")
    ap.add_argument("--plan", help="plan JSON from projects/z3_smt/run.py or search_based/run.py (default: out/<env>__smt__<objective>.json)")
    ap.add_argument("--objective", choices=["steps", "duration", "energy"], default="steps")
    ap.add_argument("--replan", action="store_true", help="plan with the SMT planner instead of reading a file")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--linger", type=float, default=3.0, help="seconds to keep the viewer open at the end")
    args = ap.parse_args()
    logging.getLogger().setLevel(logging.WARNING)

    hits = sorted(p.stem for p in SUITE.glob(f"{args.env}*.xml"))
    if not hits:
        sys.exit(f"no scene matches {args.env!r} in {SUITE}")
    env = hits[0]
    map_path = SUITE / f"{env}.map.json"
    if not map_path.exists():
        sys.exit(f"{map_path} missing: run python sim/tools/pddl_map.py {env}")
    smap = json.loads(map_path.read_text())
    task = load(str(DOMAIN), str(ROOT / smap["problem"]))
    plan, source = load_plan(task, env, args)
    labels = table(task, plan)
    print(f"{env}: {len(plan)} joint steps from {source}")

    robot = BimanualRobot(smap["env"], viewer=args.viewer)
    g = Grounding(robot, smap)
    ex = Executor(g, task)
    observed = [i for i, atom in enumerate(task.atoms) if atom[0] in OBSERVED]
    state, mismatches, t_wall = set(task.init), 0, time.time()
    try:
        for t, (step, row) in enumerate(zip(plan, labels)):
            skill = ex.step(step, state)
            t0 = robot.t
            done = run(robot, skill, timeout=skill.timeout + 5.0)
            run(robot, Wait(0.3))
            for a in step:
                state = (state - a.dele) | a.add
            wrong = [("" if i in state else "not ") + "(" + " ".join(task.atoms[i]) + ")"
                     for i in observed if g.holds(task.atoms[i]) != (i in state)]
            mismatches += bool(wrong)
            cells = "  ".join(f"{row[arm]:<40}" for arm in smap["arms"])
            print(f"{t:>3}  {cells} {robot.t - t0:5.1f} s  {'ok' if done and not wrong else ''}"
                  f"{'' if done else 'TIMEOUT '}{'expected ' + ', '.join(wrong) if wrong else ''}", flush=True)
        goal = [(p, atom) for p, atom in task.problem.goal]
        failed = [atom for p, atom in goal if g.holds(atom) != p]
        print(f"\n{'SUCCESS' if not failed else 'FAIL'}: goal {'holds' if not failed else 'misses ' + str(failed)}"
              f" | {mismatches} step(s) off the plan | {robot.t:.1f} s sim, {time.time() - t_wall:.1f} s wall")
        if args.viewer:
            run(robot, Wait(args.linger))
    finally:
        robot.close()


if __name__ == "__main__":
    main()
