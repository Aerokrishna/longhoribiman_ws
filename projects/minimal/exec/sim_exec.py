"""Minimal-model joint steps -> skill silos on the YCB benchmark scenes, and the scene -> minimal-model state.

The scene is bound to the task by <scene>.bind.json (sim/tools/build_ycb_envs.py): every object, region and grasp
point of the task has a body / site there, plus a hard-coded grasp. Poses come from the live scene when a silo
starts.

    Act                     silos
    move(a, n)              σ1 one continuous path (PathMove, no stop at the via-poses): back out along the hand's
                            last approach, up to the goal height, over to the pre-pose, slowly to the target pose.
                            Empty hand: target = the grasp of the object standing at n (pre: above / behind it), or of
                            grasp point n (pre: above / in front of the bar); else above n. Holding an object: target
                            = where it is put at n (pre: HOVER above; a slot: just above it); a handover point: at n.
    grasp(a, object)        σ3 close (the move ended at the grasp; the next move lifts it)
    grasp(a, grasp point)   σ3 close
    release(a, region)      σ3 open (the move ended at the place; the next move backs out)
    insert(a, slot)         σ7 Insert, weld on, σ3 open
    turn(a, g, pose)        prismatic: σ8 TcpMove along the drawer axis; screw (the jar lid): σ8 rotation about the
                            lid's pivot
    letgo(a)                σ3 open (the next move backs out of the bar along its approach)
    carry(tray, spot)       σ4 lift, σ4 over the spot, σ4 set down
    handover(g, r, n)       σ5 Handover at n
    push(a, o, r)           σ3 close, σ1 behind o, σ9 Push until o reaches r, σ1 up, σ3 open
    hold(a)                 (nothing: the arm keeps its commanded pose)

Grasps. A round object (a fruit) is pinched top-down through its centre (an off-centre pinch squeezes it out). In a
handover the receiver takes it from the side: hand horizontal, pointing at the giver's side, fingers closing
vertically between the giver's fingers. A hand that holds an object from the side drops it from above a container's
rim, or from just above a surface. The banana is held near the end on the arm's side, tilted BAR_TILT away from its
middle (two hands fit, as the old bars); a peg 2 cm above its middle; a jar / socket at its handle; a tray end wall,
the jar lid knob: a top-down pinch; the drawer bar: from the front, fingers closing vertically.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LHB_ROOT", HERE.parents[2]))   # the workspace (holds sim/); LHB_ROOT on the server
for p in (HERE.parent, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mujoco                                                            # noqa: E402

import rules as R                                                        # noqa: E402
from sim.skills import Wait                                              # noqa: E402
from sim.skills.silos import (Close, Grasp, Handover, Insert, MoveTo, Open, Parallel, PathMove, Push, Sequence,  # noqa: E402
                              Skill, SpatialSync, TcpMove)
from sim.skills.tasks.common import DOWN, axis_closest, facing, frame, top_down   # noqa: E402
from task import ARMS, State, Task, other                                # noqa: E402

SUITE = ROOT / "sim" / "envs" / "ycb_benchmark"

HOVER = 0.15             # hover height above a grasp / place pose [m]
WAIT_ABOVE = 0.15        # an empty hand going where the other hand is (or goes) waits this much higher [m]
APPROACH = 0.10          # pre-grasp distance in front of a drawer bar [m]
SLOW = 0.08              # speed of the last approach and of putting down [m/s]
PLACE_CLEAR = 0.005      # an object is put down this far above its resting height [m]
RIM_CLEAR = 0.012        # a dropped object's bottom is this far above a container's rim [m]
LIFT = 0.15              # σ4 lift [m]
CARRY_CLEAR = 0.06       # a carried tray's base passes this high over its target spot [m]
SET_DOWN = 0.004         # a tray is lowered to this height above its spot [m]
INSERT_ABOVE = 0.045     # σ7 starts with the object this far above its inserted pose [m]
INSERT_EXTRA = 0.006     # and pushes this much further (it stops on the socket floor) [m]
PULL = 0.95              # a drawer is pulled to this fraction of its travel
PUSH_GAP = 0.025         # closed fingers start this far behind a pushed object [m]
SIDE_DROP = 0.015        # a hand holding an object from the side lets go with it this far above a surface [m]
SIDE_TRAY_DROP = 0.05    # a fruit held from the side is let go this far above the tray's floor [m]
RECEIVE_OPEN = 0.92      # a hand taking a fruit from the side opens only this far (~7.4 cm), so its upper finger stays
                         # clear of the giver's hand above the fruit
RECEIVE_BACK = 0.05      # in a handover the receiver waits this much further back than its pre-grasp while the giver
                         # carries the object to the point [m]
RECEIVE_TILT = np.radians(25.0)   # and comes in this much from below (its upper finger moves away from the giver's hand)
BAR_TILT = np.radians(20.0)
SIGN = {"left": 1.0, "right": -1.0}      # +y is the left arm's side
TRAY_AT = 0.06           # a tray is at a spot while its centre is this close to the spot's [m]
LIFTED = 0.03            # a tray is in the air when its base is this far above the table [m]


class Call(Skill):
    """Run a function once (bookkeeping between silos); drives no arm."""

    def __init__(self, fn):
        self.fn, self.timeout = fn, 1.0

    def update(self, robot):
        self.fn(robot)
        return True


class Lazy(Skill):
    """A skill built when it starts (it needs the scene as the previous silo left it)."""

    def __init__(self, arms, build, timeout: float = 20.0):
        self.arms, self.build, self.timeout = tuple(arms), build, timeout

    def start(self, robot):
        super().start(robot)
        self.inner = self.build(robot)
        self.inner.start(robot)

    def update(self, robot):
        return self.inner.update(robot)


def up(pose, dz: float):
    p, Rm = pose
    return p + np.array([0.0, 0.0, dz]), Rm


def _unit(v):
    v = np.array(v, float)
    v[2] = 0.0
    return v / np.linalg.norm(v)


def load_bind(scene: str) -> dict:
    """scene: a name in sim/envs/ycb_benchmark, or a path under sim/envs (e.g. gen/g00012, generated scenes)."""
    base = ROOT / "sim" / "envs" if "/" in scene else SUITE
    return json.loads((base / f"{scene}.bind.json").read_text())


class Scene:
    """Poses and contacts of the task's nodes in the live scene."""

    def __init__(self, robot, bind: dict, T: Task):
        self.robot, self.b, self.T = robot, bind, T
        self.objects, self.regions, self.grasps = bind["objects"], bind["regions"], bind["grasps"]
        self.held: dict[str, tuple[np.ndarray, np.ndarray]] = {}       # arm -> (TCP - object origin, hand R)
        self.held_obj: dict[str, str] = {}
        m = robot.m
        self._fingers = {a: {m.body(f"{a}_left_finger").id, m.body(f"{a}_right_finger").id} for a in ARMS}
        self._sub = {}                     # body -> ids of it and its children, minus other bound bodies' subtrees
        bound = {v["body"] for v in self.objects.values()} | {v["body"] for v in self.grasps.values()}
        tree = {b: {i for i in range(m.nbody) if self._root_of(i, m.body(b).id)} for b in bound}
        for b in bound:
            self._sub[b] = tree[b] - set().union(*(tree[c] for c in bound if c != b and m.body(c).id in tree[b]))
        self.welds = {}                                                  # slot -> weld id
        self.virtual: dict[str, np.ndarray] = {}     # site name -> position, for regions added at runtime (a place
        #                                              where a dropped / displaced object came to rest)

    def _root_of(self, i, root):
        m = self.robot.m
        while i not in (0, root):
            i = m.body_parentid[i]
        return i == root

    # ------------------------------------------------------------------ poses
    def pose(self, body: str):
        return self.robot.body_pose(body)

    def site(self, name: str) -> np.ndarray:
        if name in self.virtual:
            return self.virtual[name].copy()
        return self.robot.site_pos(name)

    def region_site(self, r: str) -> np.ndarray:
        """Where region r is; the interior of a drawer that is still shut: where it will be once it is open."""
        info = self.regions[r]
        p = self.site(info["site"])
        h = info.get("moves_with")
        if h:
            g = self.grasps[h]
            q, full = self.robot.qpos(g["joint"]), PULL * g["travel"]
            if q < 0.5 * full:                               # open already: where it is now
                p = p + (full - q) * np.array(g["open_dir"])
        return p

    def rest(self, o: str) -> float:
        return float(self.objects[o]["rest"])

    def grasp(self, o: str, arm: str, centre=None, receive: bool = False):
        """Hard-coded grasp of object o by arm (with the object's origin moved to `centre`, if given). receive: the
        receiver's grasp in a handover."""
        p, Rb = self.pose(self.objects[o]["body"])
        if centre is not None:
            p = np.asarray(centre, float)
        spec = self.objects[o]["grasp"]
        s = SIGN[arm]
        if spec["type"] == "bar":
            ends = {k: p + Rb @ np.array(v) for k, v in spec["ends"].items()}
            key = max(ends, key=lambda k: s * ends[k][1])
            ax = Rb @ np.array(spec["axes"][key]) if "axes" in spec else Rb[:, 1]   # the bar's direction at the grip
            ax = ax * np.sign(ax[1] or 1.0)                                          # (curved: local), towards +y
            return ends[key], self._tilted(ax, s)
        if spec["type"] == "handle":
            return p + Rb @ np.array(spec["at"]), top_down(facing(Rb @ np.array(spec["close"])))
        if spec["type"] == "side":                                        # around the body, from the arm's side
            at = spec.get("receive_at", spec["at"]) if receive else spec["at"]   # low in a handover: hands fit
            return p + Rb @ np.array(at), frame([0.0, -s, 0.0], [1.0, 0.0, 0.0])
        if "at" in spec:                                                  # a peg
            return p + Rb @ np.array(spec["at"]), top_down(facing(axis_closest(Rb, [1.0, 0.0, 0.0])))
        if receive:                                                       # a fruit, from the side
            return p, frame([0.0, -s * np.cos(RECEIVE_TILT), np.sin(RECEIVE_TILT)], [0.0, 0.0, 1.0])
        return p + np.array([0.0, 0.0, 0.003]), top_down([1.0, 0.0, 0.0])     # a fruit, top-down

    def pre(self, o: str, arm: str):
        """Pre-grasp of object o: above it, or (held from the side) behind it at the same height."""
        p, Rm = self.grasp(o, arm)
        if self.objects[o]["grasp"]["type"] == "side":
            return p - 0.12 * Rm[:, 2], Rm
        return up((p, Rm), HOVER)

    def fruit(self, o: str) -> bool:
        if o not in self.objects:
            return False
        g = self.objects[o]["grasp"]
        return g is not None and g["type"] == "top" and "at" not in g

    def side(self, arm: str) -> bool:
        """The arm holds a fruit from the side (it took it in a handover)."""
        return (arm in self.held and self.fruit(self.held_obj.get(arm, ""))
                and abs(self.held[arm][1][2, 2]) < 0.5)

    @staticmethod
    def _tilted(ax, s):
        across = facing(np.cross(ax, [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0])
        return frame(DOWN - s * np.tan(BAR_TILT) * ax, across)

    def gpoint(self, g: str):
        """Grasp on grasp point g."""
        info = self.grasps[g]
        p = self.site(info["site"])
        _, Rb = self.pose(info["body"])
        if info["style"] == "bar":
            return p, frame(-np.array(info["open_dir"]), [0.0, 0.0, 1.0])
        return p, top_down(facing(Rb @ np.array(info["close"])))

    def gpoint_pre(self, g: str):
        p, Rm = self.gpoint(g)
        if self.grasps[g]["style"] == "bar":
            return p - APPROACH * Rm[:, 2], Rm
        return up((p, Rm), HOVER)

    def carry(self, arm: str, centre):
        """TCP pose that puts the held object's origin at `centre`."""
        if arm not in self.held:
            return self.robot.target[arm]
        dp, Rm = self.held[arm]
        return np.asarray(centre, float) + dp, Rm

    def turn_for(self, arm: str, r: str) -> None:
        """Into a drawer: turn a top-down hand about the vertical so its fingers close across the drawer's opening
        direction; the hand is then narrow towards the cabinet front above the drawer."""
        info = self.regions.get(r, {})
        if not info.get("moves_with") or arm not in self.held:
            return
        dp, Rm = self.held[arm]
        if Rm[2, 2] > -0.9:                                    # not top-down (held from the side): leave it
            return
        d = np.array(self.grasps[info["moves_with"]]["open_dir"])
        R_new = top_down(facing(np.cross([0.0, 0.0, 1.0], d), [0.0, 1.0, 0.0]))
        turn = R_new @ Rm.T
        self.held[arm] = (turn @ dp, R_new)

    def record(self, arm: str, o: str):
        self.held_obj[arm] = o
        self.held[arm] = (self.robot.tcp(arm)[0] - self.pose(self.objects[o]["body"])[0],
                          self.robot.target[arm][1].copy())

    def place_point(self, o: str, r: str, arm: str) -> np.ndarray:
        """Where object o's origin goes when put at region r (by `arm`)."""
        info = self.regions[r]
        kind = info["kind"]
        if kind == "interior":
            body = info["body"]
            pb, Rb = self.pose(body)
            if info.get("moves_with"):
                pb = pb + max(PULL * self.grasps[info["moves_with"]]["travel"]
                              - self.robot.qpos(self.grasps[info["moves_with"]]["joint"]), 0.0) \
                    * np.array(self.grasps[info["moves_with"]]["open_dir"])
            if body == "tray" and self.side(arm):                         # held from the side: the hand is wide
                q = pb + Rb @ np.array([0.0, SIGN[arm] * 0.03, 0.0])      # below the fruit, so near the middle,
                return np.array([q[0], q[1], pb[2] + 0.012 + self.rest(o) + SIDE_TRAY_DROP])   # from above the floor
            if body == "tray":                                            # first free drop point of this arm's half
                base = pb[2] + 0.012
                others = [self.pose(self.objects[x]["body"])[0] for x in self.objects
                          if x != o and self.objects[x]["half"] is not None]
                pts = [pb + Rb @ np.array([dx, dy, 0.0]) for dx, dy in info["drops"][arm]]
                xy = next((q for q in pts if all(np.linalg.norm(q[:2] - w[:2]) > 0.045 for w in others)), pts[0])
                return np.array([xy[0], xy[1], base + self.rest(o) + info["clear"]])
            if body == "jar":                                             # dropped in from above the rim
                c, h = np.array(info["box"][0]), np.array(info["box"][1])
                top = (pb + Rb @ c)[2] + h[2]
                return np.array([pb[0], pb[1], top + self.rest(o) + RIM_CLEAR])
            if info.get("drops"):                                         # a compartment with places: the first
                s0 = self.site(info["site"])                                  # free one, the arm's own side first
                taken = [self.pose(self.objects[x]["body"])[0] for x in self.objects
                         if x != o and self.objects[x]["half"] is not None]
                pts = [s0 + Rb @ np.array([dx, dy, 0.0]) for dx, dy in info["drops"][arm]]
                xy = next((q for q in pts if all(np.linalg.norm(q[:2] - w[:2]) > 0.05 for w in taken)), pts[0])
                if self.side(arm):
                    c, h = np.array(info["box"][0]), np.array(info["box"][1])
                    return np.array([xy[0], xy[1], (pb + Rb @ c)[2] + h[2] + self.rest(o) + RIM_CLEAR])
                return np.array([xy[0], xy[1], s0[2] + self.rest(o) + info["clear"]])
            s = self.region_site(r)                                       # drawer: onto its floor
            if self.side(arm):
                c, h = np.array(info["box"][0]), np.array(info["box"][1])
                return np.array([s[0], s[1], (pb + Rb @ c)[2] + h[2] + self.rest(o) + RIM_CLEAR])
            return np.array([s[0], s[1], s[2] + self.rest(o) + info["clear"]])
        if kind == "slot":
            return self.site(info["site"]) + np.array([0.0, 0.0, self.rest(o)])
        return self.site(info["site"]) + np.array([0.0, 0.0, self.rest(o) + (SIDE_DROP if self.side(arm) else PLACE_CLEAR)])

    # ------------------------------------------------------------------ contacts
    def touching(self, arm: str, body: str) -> bool:
        """Both fingers of `arm` touch `body` (or a body below it)."""
        ids, touched = self._sub[body], set()
        m, d = self.robot.m, self.robot.d
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for f, o in ((b1, b2), (b2, b1)):
                if o in ids and f in self._fingers[arm]:
                    touched.add(f)
        return touched == self._fingers[arm]

    def weld(self, slot: str, on: bool = True):
        """Fix (or free) the object in `slot` to its socket at their current relative pose."""
        m, d = self.robot.m, self.robot.d
        i = m.equality(self.regions[slot]["weld"]).id
        if on:                                    # relpose = body2 in body1's frame (checked: nothing moves)
            b1, b2 = m.eq_obj1id[i], m.eq_obj2id[i]
            p1, q1, p2, q2 = d.xpos[b1], d.xquat[b1], d.xpos[b2], d.xquat[b2]
            n1 = self._neg(q1)
            rel_p, rel_q = np.zeros(3), np.zeros(4)
            mujoco.mju_rotVecQuat(rel_p, p2 - p1, n1)
            mujoco.mju_mulQuat(rel_q, n1, q2)
            m.eq_data[i, 0:3] = 0.0
            m.eq_data[i, 3:6] = rel_p
            m.eq_data[i, 6:10] = rel_q
            m.eq_data[i, 10] = 1.0
        d.eq_active[i] = int(on)
        self.welds[slot] = i if on else None

    @staticmethod
    def _neg(q):
        out = np.zeros(4)
        mujoco.mju_negQuat(out, q)
        return out

    def welded(self, slot: str) -> bool:
        return bool(self.welds.get(slot) is not None and self.robot.d.eq_active[self.welds[slot]])


# ---------------------------------------------------------------------------------------------- observe
def observe(sc: Scene, pred: State) -> tuple[State, list[str]]:
    """The minimal-model state read from the scene. The hands' nodes come from `pred` (hands are not disturbed);
    hold / loc / joint poses from contacts and poses. Returns the state and the objects found at no place."""
    T, rb = sc.T, sc.robot
    s = State(dict(pred.at), {a: None for a in ARMS}, {})
    for a in ARMS:
        for o in T.movable:
            if T.objects[o].one_arm and sc.touching(a, sc.objects[o]["body"]):
                s.hold[a] = o
        if s.hold[a] is None:
            for g, info in sc.grasps.items():
                if sc.touching(a, info["body"]) and np.linalg.norm(rb.tcp(a)[0] - sc.site(info["site"])) < 0.05:
                    s.hold[a] = g
    missing = []
    for o in T.movable:
        if o in s.hold.values():
            s.loc[o] = None
            continue
        s.loc[o] = _where(sc, o)
        if s.loc[o] is None and not (T.objects[o].two_arm and _lifted(sc, o)):
            missing.append(o)
    for g in T.articulated:
        info = sc.grasps[g]
        q = rb.qpos(info["joint"])
        full = PULL * info["travel"] if info["type"] == "slide" else info["open"]
        s.loc[g] = T.grasps[g].poses[int(q > 0.5 * full)]
    return s, missing


def _lifted(sc: Scene, o: str) -> bool:
    return sc.pose(sc.objects[o]["body"])[0][2] > 0.95 + LIFTED


def _where(sc: Scene, o: str) -> str | None:
    T = sc.T
    p = sc.pose(sc.objects[o]["body"])[0]
    if T.objects[o].two_arm:
        if _lifted(sc, o):
            return None
        spots = [r for r in T.regions if T.fits(o, r)]
        return next((r for r in spots if np.linalg.norm(p[:2] - sc.site(sc.regions[r]["site"])[:2]) < TRAY_AT), None)
    cands = [r for r in T.regions if T.fits(o, r) or r == T.init.loc.get(o)]
    for r in cands:                                                      # inside a container / slot first
        info = sc.regions[r]
        if info["kind"] == "slot":
            if sc.welded(r):
                return r
            q = sc.site(info["site"])
            if np.linalg.norm(p[:2] - q[:2]) < info.get("tol", 0.008) and p[2] - q[2] < sc.rest(o) + 0.012:
                return r
        elif info["kind"] == "interior":
            pb, Rb = sc.pose(info["body"])
            c, h = np.array(info["box"][0]), np.array(info["box"][1])
            loc = Rb.T @ (p - pb) - c
            if np.all(np.abs(loc) <= h + np.array([0.0, 0.0, 0.02])):
                return r
    for r in cands:
        info = sc.regions[r]
        if info["kind"] == "surface":
            q = sc.site(info["site"])
            if np.linalg.norm(p[:2] - q[:2]) < info["radius"] and abs(p[2] - q[2] - sc.rest(o)) < 0.02:
                return r
    return None


def diff(T: Task, observed: State, predicted: State) -> list[str]:
    out = [f"{o}: {predicted.loc.get(o)} -> {observed.loc.get(o)}" for o in sorted(set(predicted.loc) | set(observed.loc))
           if predicted.loc.get(o) != observed.loc.get(o)]
    out += [f"hold({a}): {predicted.hold[a]} -> {observed.hold[a]}" for a in ARMS if predicted.hold[a] != observed.hold[a]]
    return out


# ---------------------------------------------------------------------------------------------- execute
class Executor:
    def __init__(self, sc: Scene):
        self.sc, self.T = sc, sc.T
        self.approach: dict = {}       # arm -> world offset from its last approached target back to the pre-pose,
        #                                while the hand is still there (the next move backs out along it)
        self.left_at: dict = {}        # arm -> what the hand released / let go of and is still at (the object, the
        #                                container or slot owner, the grasp point and its owner)

    def _item_at(self, s: State, n: str):
        return next((o for o in self.T.movable if s.loc.get(o) == n and self.T.objects[o].one_arm), None)

    def _pushable_at(self, s: State, n: str):
        return next((o for o in self.T.movable if s.loc.get(o) == n and self.T.objects[o].pushable
                     and not self.T.objects[o].one_arm and not self.T.objects[o].two_arm), None)

    def move_goal(self, s: State, arm: str, n: str):
        sc, T = self.sc, self.T
        held = s.hold[arm]
        role = T.regions[n].role if n in T.regions else None
        if held is not None and held in T.objects and n in T.grasps:          # holding something: above the
            return lambda rb: up(sc.gpoint_pre(n), HOVER)                        # grasp point (unusual)
        if held is not None and held in T.objects:
            if role == "air":
                return lambda rb: sc.carry(arm, sc.site(sc.regions[n]["site"]))
            if role == "slot":
                return lambda rb: up(sc.carry(arm, sc.place_point(held, n, arm)), HOVER)
            return lambda rb: (sc.turn_for(arm, n), up(sc.carry(arm, sc.place_point(held, n, arm)), HOVER))[1]
        if n in T.grasps:
            return lambda rb: sc.gpoint_pre(n)
        if role == "air":                                  # receiver: pre-grasp on what the other hand brings
            giver = other(arm)
            item = s.hold[giver] if s.hold[giver] in T.objects else None
            if item is None:
                return lambda rb: (sc.site(sc.regions[n]["site"]) + np.array([0, SIGN[arm] * 0.10, 0.0]),
                                   top_down([1.0, 0.0, 0.0]))

            def pre(rb):                                   # the giver brings the object's origin to the point
                p, Rm = sc.grasp(item, arm, centre=sc.site(sc.regions[n]["site"]), receive=True)
                return p - 0.10 * Rm[:, 2], Rm
            return pre
        o = self._item_at(s, n)
        if o is not None:
            return lambda rb: sc.pre(o, arm)
        o = self._pushable_at(s, n)
        if o is not None:
            return lambda rb: up(self._push_start(o, n, s), HOVER)
        return lambda rb: (self._site_any(n) + np.array([0.0, 0.0, HOVER]), top_down([1.0, 0.0, 0.0]))

    def move_target(self, s: State, arm: str, n: str):
        """(pre-pose, target pose) of move(arm, n) as callables robot -> pose; pre None: no approach, the target is
        the goal (a handover point, above a region or a pushable object)."""
        sc, T = self.sc, self.T
        held = s.hold[arm]
        role = T.regions[n].role if n in T.regions else None
        if held is not None and held in T.objects and n in T.regions and role != "air":
            put = lambda rb: sc.carry(arm, sc.place_point(held, n, arm))          # noqa: E731
            if role == "slot":
                return (lambda rb: up(put(rb), HOVER)), (lambda rb: up(put(rb), INSERT_ABOVE))

            def pre(rb):
                sc.turn_for(arm, n)
                return up(put(rb), HOVER)
            if not R.accessible(T, s, n):                 # e.g. into a drawer that is still shut: wait above it
                return None, pre
            return pre, put
        if held is None and n in T.grasps:
            return (lambda rb: sc.gpoint_pre(n)), (lambda rb: sc.gpoint(n))
        if held is None and role != "air":
            o = self._item_at(s, n)
            if o is not None:
                return (lambda rb: sc.pre(o, arm)), (lambda rb: sc.grasp(o, arm))
        return None, self.move_goal(s, arm, n)

    def _backed_out(self, rb, arm: str):
        p, Rm = rb.target[arm]
        d = self.approach.get(arm)
        return (p + d, Rm) if d is not None else (p, Rm)

    def _path(self, arm: str, pre, target) -> list:
        """Waypoints of one arm's move, evaluated now: back out, up, over to the pre-pose (or the goal), and slowly to
        the target. Records the new approach."""
        rb = self.sc.robot
        pts = []
        p, Rm = rb.target[arm]
        if self.approach.get(arm) is not None:
            p, Rm = self._backed_out(rb, arm)
            pts.append(((p, Rm), None))
        first = (pre or target)(rb)
        pts += [((np.array([p[0], p[1], max(p[2], first[0][2])]), Rm), None), (first, None)]
        self.approach.pop(arm, None)
        self.left_at.pop(arm, None)
        if pre is not None:
            goal = target(rb)
            pts.append((goal, SLOW))
            self.approach[arm] = np.asarray(first[0]) - np.asarray(goal[0])
        return pts

    def _go(self, arms: dict) -> Skill:
        """move for one or both arms (each its own continuous path, side by side). arms: arm -> (pre, target)."""
        def build(rb):
            skills = [PathMove(a, self._path(a, pre, tgt)) for a, (pre, tgt) in arms.items()]
            return skills[0] if len(skills) == 1 else Parallel(*skills)
        return Lazy(tuple(arms), build, timeout=40.0)

    def _transit(self, arm: str, goal) -> Skill:
        """One arm to a pose (callable) along back out, up, over: the start of a push / handover phase."""
        return Lazy((arm,), lambda rb: PathMove(arm, self._path(arm, None, goal)), timeout=40.0)

    def _targets(self, s, step, arm, n):
        pre, tgt = self.move_target(s, arm, n)
        if self._shared(s, step, arm, n):                 # wait above: no approach (the grasp then goes down)
            g0 = pre or tgt
            return None, (lambda rb: up(g0(rb), WAIT_ABOVE))
        return pre, tgt

    def _at(self, arm: str, target, tol: float = 0.01):
        """A skill: nothing if the hand is at target already (the move approached it), else the approach the move
        would have made (back out, up, over to pre, slowly down)."""
        def build(rb):
            pre, tgt = target
            if float(np.linalg.norm(rb.target[arm][0] - tgt(rb)[0])) < tol:
                return Sequence()
            return PathMove(arm, self._path(arm, pre, tgt))
        return Lazy((arm,), build, timeout=40.0)

    def _opened(self, arm: str) -> Skill:
        """Open the hand if it is closed (a grasp retried after a failed one): up out of the way first, so the
        approach starts again from above."""
        def build(rb):
            if rb.grip_cmd[arm] > 0.5:
                return Sequence()
            p, Rm = rb.target[arm]
            return Sequence(PathMove(arm, [((p, Rm), None), (up((p, Rm), 0.05), None)]), Open(arm))
        return Lazy((arm,), build, timeout=10.0)

    def moved_by(self, s: State, x) -> set:
        """Objects and grasp points that action x moves (what its hands hold, a carried / pushed object, a drawer
        and what is in it), with their contents."""
        T, sc = self.T, self.sc
        m = {s.hold[a] for a in x.arms if s.hold[a] in T.objects}
        if x.kind in ("carry", "push"):
            m.add(x.obj)
        if x.kind == "turn":
            m.add(x.obj)
            m |= {o for o, r in s.loc.items() if r in sc.regions and sc.regions[r].get("moves_with") == x.obj}
        m |= {o for o, r in s.loc.items() if r and T.owner.get(r) in m}
        return m | {g for g in T.grasps if T.grasps[g].owner in m}

    def in_the_way(self, s: State, x) -> list:
        """Idle hands (not in x) still at what they released or let go of, when x moves it: they back out first."""
        if x.kind == "hold":
            return []
        m = self.moved_by(s, x)
        return [b for b in ARMS if b not in x.arms and self.approach.get(b) is not None and self.left_at.get(b, set()) & m]

    def backout(self, arm: str) -> Skill:
        """The idle hand back along its last approach (to the pre-pose), then HOVER higher: the other arm lifts what
        the hand let go of (e.g. a socket with the peg just inserted) and must not hit it."""
        def build(rb):
            pose = self._backed_out(rb, arm)
            self.approach.pop(arm, None)
            self.left_at.pop(arm, None)
            return PathMove(arm, [(pose, None), (up(pose, HOVER), None)])
        return Lazy((arm,), build, timeout=20.0)

    def _left(self, arm: str, names) -> None:
        T = self.T
        out = set()
        for n in names:
            if n is None:
                continue
            out.add(n)
            if n in T.regions and T.owner.get(n):
                out.add(T.owner[n])
            if n in T.grasps:
                out.add(T.grasps[n].owner)
        self.left_at[arm] = out

    def _site_any(self, n):
        return self.sc.region_site(n)

    def _shared(self, s: State, step, arm: str, n: str) -> bool:
        """An empty hand going to a node the other hand is at (and stays at) or also goes to waits above it."""
        T = self.T
        if s.hold[arm] is not None or (n in T.regions and T.regions[n].role == "air") or n in T.grasps:
            return False
        moving = {x.arms[0]: x.target for x in step if x.kind == "move"}
        o = other(arm)
        return moving[o] == n if o in moving else s.at[o] == n

    def _push_start(self, o: str, frm: str, s: State, to: str | None = None):
        sc = self.sc
        if to is None:
            to = next(t for f, t in self.T.push_paths if f == frm)
        d = _unit(sc.site(sc.regions[to]["site"]) - sc.site(sc.regions[frm]["site"]))
        p, Rb = sc.pose(sc.objects[o]["body"])
        info = sc.objects[o]
        extent = float(np.abs(d) @ (np.abs(Rb) @ np.array(info.get("push_half") or info["half"])))
        p = p + np.array([0.0, 0.0, info.get("push_z", 0.0)])          # a body whose origin is at its base (the tray)
        return p - (extent + PUSH_GAP) * d, top_down(facing(np.cross([0.0, 0.0, 1.0], d), [0.0, 1.0, 0.0]))

    def act(self, s: State, step, x) -> Skill:
        sc, T, a = self.sc, self.T, x.arms[0]
        if x.kind == "move":
            return self._go({a: self._targets(s, step, a, x.target)})

        if x.kind == "grasp":
            if x.obj in T.objects:
                o = x.obj

                def lifted(rb):                                # the next move lifts it straight up (no back out:
                    sc.record(a, o)                            # a hand holding an object from the side would drag it)
                    self.approach.pop(a, None)
                return Sequence(self._opened(a), self._at(a, ((lambda rb: sc.pre(o, a)), (lambda rb: sc.grasp(o, a)))),
                                Close(a), Call(lifted))
            g = x.obj
            return Sequence(self._opened(a), self._at(a, ((lambda rb: sc.gpoint_pre(g)), (lambda rb: sc.gpoint(g)))),
                            Close(a))

        if x.kind in ("release", "insert"):
            o, r = s.hold[a], x.target
            after = [Open(a), Call(lambda rb: (sc.held.pop(a, None), self._left(a, (o, r))))]
            if x.kind == "insert":
                return Sequence(self._at(a, self.move_target(s, a, r)), Insert(a, INSERT_ABOVE + INSERT_EXTRA), Wait(0.3),
                                Call(lambda rb: sc.weld(r, True)), *after)
            return Sequence(self._at(a, self.move_target(s, a, r)), *after)

        if x.kind == "letgo":
            g = s.hold[a]
            return Sequence(Open(a), Call(lambda rb: self._left(a, (g,))))

        if x.kind == "turn":
            g, info = x.obj, sc.grasps[x.obj]
            opening = x.target == T.grasps[g].poses[1]
            if info["type"] == "slide":
                d = np.array(info["open_dir"])

                def slide(rb):
                    now = abs(rb.qpos(info["joint"]))
                    dist = PULL * info["travel"] - now if opening else -now
                    return TcpMove(a, dp=rb.target[a][1].T @ (dist * d), lin_vel=0.06)
                return Lazy((a,), slide)

            def swing(rb):                                     # top-down hand: world +z rotation = TCP -z
                now = rb.qpos(info["joint"])
                delta = (info["open"] if opening else 0.0) - now
                return TcpMove(a, drot=(0.0, 0.0, -delta), pivot_world=sc.site(info["pivot"]), lin_vel=0.05,
                               ang_vel=0.4)
            return Lazy((a,), swing)

        if x.kind == "carry":
            t = x.obj
            lift = SpatialSync(delta=([0.0, 0.0, LIFT], [0.0, 0.0, 0.0]))

            def over(rb):
                p, site = rb.body_pose(t)[0], sc.site(sc.regions[x.target]["site"])
                goal = np.array([site[0], site[1], max(p[2], site[2] + CARRY_CLEAR)])
                return SpatialSync(delta=(goal - p, [0.0, 0.0, 0.0]))

            def lower(rb):
                dz = sc.site(sc.regions[x.target]["site"])[2] + SET_DOWN - rb.body_pose(t)[0][2]
                return SpatialSync(delta=([0.0, 0.0, dz], [0.0, 0.0, 0.0]))
            return Sequence(lift, Wait(0.3), Lazy(ARMS, over), Wait(0.3), Lazy(ARMS, lower))

        if x.kind == "handover":
            giver, receiver, o, n = a, x.arms[1], s.hold[a], x.target

            def bookkeep(rb):
                for b in (giver, receiver):
                    self.approach.pop(b, None)
                if sc.touching(receiver, sc.objects[o]["body"]):
                    sc.record(receiver, o)
                    sc.held.pop(giver, None)
            site = sc.site(sc.regions[n]["site"])
            point = sc.carry(giver, site)[0]
            fruit = sc.fruit(o)

            def coarse(rb):                                # pre-grasp for the object at the planned point, further back
                p, Rm = sc.grasp(o, receiver, centre=site, receive=True)
                return p - (0.10 + RECEIVE_BACK) * Rm[:, 2], Rm
            prep = Sequence(*([Grasp(receiver, RECEIVE_OPEN)] if fruit else []), self._transit(receiver, coarse))
            carry = self._transit(giver, lambda rb: (point, rb.target[giver][1]))
            return Sequence(Handover(giver, receiver, point=point, receiver_grasp=lambda rb: sc.grasp(o, receiver, receive=True),
                                     obj=sc.objects[o]["body"], receiver_prep=prep, giver_move=carry),
                            Call(bookkeep))

        if x.kind == "push":
            o, frm, to = x.obj, s.loc[x.obj], x.target
            d = _unit(sc.site(sc.regions[to]["site"]) - sc.site(sc.regions[frm]["site"]))
            target = sc.site(sc.regions[to]["site"])
            body = sc.objects[o]["body"]
            reached = lambda rb: float((rb.body_pose(body)[0] - target)[:2] @ d[:2]) >= -0.005
            dist = float(np.linalg.norm((target - sc.site(sc.regions[frm]["site"]))[:2])) + 0.03
            start = lambda rb: self._push_start(o, frm, s, to)
            return Sequence(Close(a), self._transit(a, lambda rb: up(start(rb), HOVER)), MoveTo(a, start, lin_vel=SLOW),
                            Push(a, d, dist, until=reached), MoveTo(a, lambda rb: up(rb.target[a], HOVER)), Open(a))

        raise NotImplementedError(f"no silos for {x}")

    def step(self, s: State, step) -> Skill | None:
        acts = sorted((x for x in step if x.kind != "hold"), key=str)
        moves = [x for x in acts if x.kind == "move"]
        if len(moves) == 2:
            return self._go({x.arms[0]: self._targets(s, step, x.arms[0], x.target) for x in moves})
        skills = [self.act(s, step, x) for x in acts]
        if not skills:
            return None
        skill = skills[0] if len(skills) == 1 else Parallel(*skills)
        way = sorted({b for x in acts for b in self.in_the_way(s, x)})
        if way:
            outs = [self.backout(b) for b in way]
            return Sequence(outs[0] if len(outs) == 1 else Parallel(*outs), skill)
        return skill
