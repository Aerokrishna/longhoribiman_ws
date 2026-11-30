"""Minimal-model joint steps straight to the skill silos, and the minimal-model state read straight from MuJoCo.

No PDDL actions anywhere: the policy's output (a joint step of cpsat/model.py: one Act per arm, or one two-arm Act)
is turned into silos here, and the scene is read back into a model State (loc / hold / ee / q). Regions are the
model's node names, bound to the scene by the map (<env>.map.json, through Grounding): a node's site or position,
its kind (home, surface, handle, opening, air, spot), the body it belongs to. Poses come from the live scene when a
skill starts.

    Act                          silos
    move(a, n)                   σ1 MoveTo the hover pose of n (two moves in one step: σ2 SyncMoveTo)
    grasp(a, item)               σ1 down to the grasp, σ3 close, σ1 back up
    grasp(a, tray | drawer)      σ1 down to the handle at the hand's node, σ3 close
    release(a, place)            σ1 down to the place (a tray / container: the drop point over its opening), σ3 open,
                                 σ1 up; σ7 Insert when the place is an insertion site
    letgo(a)                     σ3 open, σ1 up (off a drawer bar: σ8 back out first; a self-closing drawer shuts)
    joint(a, d, open | closed)   σ8 TcpMove along (or against) the drawer's opening direction
    carry(o, up)                 σ4 SpatialSync up by LIFT
    carry(o, spot)               σ4 lift (if it stands), σ4 over the spot, σ4 set down (lowering onto its own spot:
                                 only the last)
    handover(g, n)               σ5 Handover at n
    push(a, o, to)               σ3 close, σ1 behind o, σ9 Push until o reaches `to`, σ1 up, σ3 open
    (an idle arm that grips a body)   σ6 Hold

The motion details (hover heights, grasp frames, drop points, waiting above a node the other hand uses) are those
of sim/scripts/run_pddl_plan.py's executor, which this replaces for the policy; its Grounding (poses and contact
checks on the scene map) is reused as is.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

import model as Mo                                                   # cpsat: the minimal model
from run_pddl_plan import (APPROACH, CARRY_CLEAR, HOVER, LIFT, PULL, PUSH_GAP, SET_DOWN, SLOW, WAIT_ABOVE, Call,
                           Grounding, up)                    # Grounding: scene map -> poses and contact checks
from sim.skills import Wait
from sim.skills.silos import (Close, Handover, Hold, Insert, MoveTo, Open, Parallel, Push, Sequence, Skill,
                              SpatialSync, SyncMoveTo, TcpMove)
from sim.skills.tasks.common import facing, top_down

INSERT_ABOVE = 0.045     # σ7 starts with the item's centre this far above its inserted rest pose [m]
RIM_CLEAR = 0.01         # a dropped item's bottom is this far above a container's rim [m]
RETREAT = 0.06           # after pushing a container, back off this far before lifting [m]


class Lazy(Skill):
    """A skill built when it starts (it needs the scene as the previous silo left it, e.g. a carry after a lift)."""

    def __init__(self, arms: tuple[str, ...], build, timeout: float = 20.0):
        self.arms, self.build, self.timeout = arms, build, timeout

    def start(self, robot):
        super().start(robot)
        self.inner = self.build(robot)
        self.inner.start(robot)

    def update(self, robot):
        return self.inner.update(robot)


# ------------------------------------------------------------------------------------------------ model
def task_model(problem, blocked=()) -> Mo.Model:
    """The minimal model of the task (its structure: places, spots, reach, goal), minus blocked (arm, node) reach.
    Its `init` is the task's initial state; the runners keep their own current state."""
    init = set(problem.init) - {("reachable", a, r) for a, r in blocked}
    return Mo.convert(replace(problem, init=init), keep_retrievable=True)


def facts(M: Mo.Model, s: Mo.State) -> set[tuple]:
    """The state as (pred, args...) tuples, for perturbation triggers such as "hand-at,right,mid"."""
    out = set()
    handle_of = {art.open_node: art.handle for art in M.articulated.values()}
    for a in M.arms:
        out.add(("hand-at", a, s.ee[a]))
        if s.ee[a] in handle_of:
            out.add(("hand-at", a, handle_of[s.ee[a]]))
        h = s.hold[a]
        if h is not None:
            out.add(("holding" if h in M.items else "gripping", a, h))
    for o, v in s.loc.items():
        if o in M.bimanual:
            out.add(("tray-at", o, v.removeprefix("up@")))
            if v.startswith("up@"):
                out.add(("lifted", o))
        elif v in M.places and M.places[v].kind in ("tray", "container"):
            out.add(("in", o, v))
        elif v != "hand":
            out.add(("at", o, v))
    out |= {("closed", d) for d, q in s.q.items() if q == "closed"}
    return out


# ------------------------------------------------------------------------------------------------ observe
def observe(g: Grounding, M: Mo.Model, pred: Mo.State) -> tuple[Mo.State, list[str]]:
    """The model state read from the scene. Hands are not perturbed, so ee comes from `pred` (the state the model
    predicted); loc / hold / q come from contacts and poses. Returns the state and the objects found nowhere (off
    every place: on the floor, or loose between nodes before adopt_loose gave them one)."""
    arms = M.arms
    s = Mo.State({}, {a: None for a in arms}, dict(pred.ee), {})
    holders = [p for p, pl in M.places.items() if pl.kind in ("tray", "container")]
    surfaces = [p for p, pl in M.places.items() if pl.kind in ("surface", "drawer", "site")
                and ("site" in g.regions.get(p, {}) or g.regions.get(p, {}).get("loose"))]
    for a in arms:
        for b in g.bodies:
            if g.touching(a, b):
                s.hold[a] = b
    missing = []
    for o in M.movable:
        if o in M.bimanual:
            continue
        held = [a for a in arms if g.touching(a, o)]
        if held:
            s.hold[held[0]], s.loc[o] = o, "hand"
            continue
        place = (next((t for t in holders if M.places[t].owner != o and g.holds(("in", o, M.places[t].owner))), None)
                 or next((r for r in surfaces if g.holds(("at", o, r))), None))
        if place is None:
            missing.append(o)
        else:
            s.loc[o] = place
    for t, spots in M.bimanual.items():
        here = next((x for x in spots if x in g.regions and g.holds(("tray-at", t, x))), None)
        here = here or pred.loc[t].removeprefix("up@")       # a fixed bin (one spot, no region): where it was
        lifted = t in g.z0 and g.holds(("lifted", t))
        s.loc[t] = f"up@{here}" if lifted else here
    for d in M.articulated:
        s.q[d] = "closed" if g.holds(("closed", d)) else "open"
    for a in arms:                                       # a hand on a drawer handle: at the open position while open
        for d, art in M.articulated.items():
            if s.ee[a] == art.handle and s.q[d] == "open" and s.hold[a] == d:
                s.ee[a] = art.open_node
    return s, missing


def diff(M: Mo.Model, observed: Mo.State, predicted: Mo.State) -> list[str]:
    """What the scene shows that the model did not predict (and the reverse), e.g. "p: hand -> rf"."""
    out = [f"{o}: {predicted.loc.get(o)} -> {observed.loc.get(o)}" for o in sorted(set(predicted.loc) | set(observed.loc))
           if predicted.loc.get(o) != observed.loc.get(o)]
    out += [f"hold({a}): {predicted.hold[a]} -> {observed.hold[a]}" for a in M.arms
            if predicted.hold[a] != observed.hold[a]]
    out += [f"{d}: {predicted.q[d]} -> {observed.q[d]}" for d in M.articulated if predicted.q[d] != observed.q[d]]
    return out


# ------------------------------------------------------------------------------------------------ execute
class SiloExecutor:
    """One joint step of the minimal model -> one skill (both arms' silos side by side)."""

    def __init__(self, g: Grounding, track: bool = False):
        self.g, self.track = g, track

    # ---------------------------------------------------------------- helpers on the model state
    def _held_item(self, M, s, arm):
        h = s.hold[arm]
        return h if h in M.items else None

    def _item_at(self, M, s, node):
        return next((o for o in self.g.items if s.loc.get(o) == node), None)

    def _container_at(self, M, s, node):
        return next((c for c in M.containers if s.loc.get(c) == node), None)

    def supported(self, M: Mo.Model, s: Mo.State, step) -> bool:
        """Can this step be executed in the scene (every node it goes to is on the map)?"""
        for x in step:
            if x.kind in ("move", "handover") and x.target not in self.g.regions:
                return False
            if x.kind == "carry" and x.target != "up" and x.target not in self.g.regions \
                    and s.loc[x.obj] != f"up@{x.target}":
                return False
            if x.kind == "push" and (s.loc.get(x.obj) not in self.g.regions or x.target not in self.g.regions):
                return False
        return True

    # ---------------------------------------------------------------- σ1 targets
    def move_goal(self, M, s, arm: str, node: str):
        """Hover pose for `arm` at `node` (a pose, or a callable evaluated when the move starts)."""
        g, info = self.g, self.g.regions[node]
        kind, held = info["kind"], self._held_item(M, s, arm)
        c = self._container_at(M, s, node)
        if c is not None:
            if held is not None:
                return lambda rb: up(self.drop_pose(arm, held, c), HOVER)
            return lambda rb: up(g.push_start(c, node), HOVER)
        if kind == "home":
            return g.home[arm]
        if held is not None:
            if kind == "air":
                return lambda rb: g.carry(arm, g.site(node))
            return lambda rb: (g.turn_for(arm, node), up(g.carry(arm, g.centre_target(held, node)), HOVER))[1]
        if kind == "handle":
            return lambda rb: g.handle_pre(node)
        if kind == "air":                       # receiver: pre-grasp on a bar whose centre will be at the point
            def pre(rb):
                p, R = g._bar_grasp(g.site(node), np.array([0.0, 1.0, 0.0]), arm)
                return p - 0.10 * R[:, 2], R
            return pre
        item = self._item_at(M, s, node)
        if item is not None and item not in M.items:      # heavy: approached from behind, to push it
            return lambda rb: up(g.push_start(item, node), HOVER)
        if item is not None:
            return lambda rb: up(g.grasp(item, arm), HOVER)
        return lambda rb: (g.site(node) + np.array([0.0, 0.0, HOVER]), top_down([1.0, 0.0, 0.0]))

    def _shared(self, M, s, step, arm: str, node: str) -> bool:
        """An empty hand going to a non-air node the other hand is at and stays at, or also goes to: the model lets
        two hands share a node, so this one waits above the other."""
        if self.g.regions[node]["kind"] == "air" or s.hold[arm] is not None:
            return False
        other = M.other(arm)
        moving = {x.arms[0]: x.target for x in step if x.kind == "move"}
        if other in moving:
            return moving[other] == node
        return s.ee[other] == node

    def _goal(self, M, s, step, arm, node):
        goal = self.move_goal(M, s, arm, node)
        if not self._shared(M, s, step, arm, node):
            return goal
        return lambda rb: up(goal(rb) if callable(goal) else goal, WAIT_ABOVE)

    def drop_pose(self, arm, item, c):
        p, _ = self.g.robot.body_pose(c)
        centre = p + np.array([0.0, 0.0, self.g.items[c]["half"][2] + self.g.rest_z(item) + RIM_CLEAR])
        return self.g.carry(arm, centre)

    # ---------------------------------------------------------------- one Act -> silos
    def act(self, M: Mo.Model, s: Mo.State, step, x: Mo.Act) -> Skill:
        g, a = self.g, x.arms[0]
        if x.kind == "move":
            return MoveTo(a, self._goal(M, s, step, a, x.target), track=self.track)

        if x.kind == "grasp":
            if x.obj in M.items:
                item = x.obj
                return Sequence(MoveTo(a, lambda rb: g.grasp(item, a), lin_vel=SLOW, track=self.track), Close(a),
                                Call(lambda rb: g.record(a, item)), MoveTo(a, lambda rb: up(rb.target[a], HOVER)))
            node = s.ee[a]                                        # a tray / drawer handle at the hand's node
            node = next((art.handle for art in M.articulated.values() if art.open_node == node), node)
            return Sequence(MoveTo(a, lambda rb: g.handle(node), lin_vel=SLOW, track=self.track), Close(a))

        if x.kind == "release":
            item, place = s.hold[a], x.target
            kind = M.places[place].kind
            if kind == "container":
                return Sequence(MoveTo(a, lambda rb: self.drop_pose(a, item, place), lin_vel=SLOW), Open(a),
                                Call(lambda rb: g.held.pop(a, None)), MoveTo(a, lambda rb: up(rb.target[a], HOVER)))
            node = s.ee[a] if kind == "tray" else place           # into a tray: through the opening the hand is at
            if kind == "site":
                above = lambda rb: g.carry(a, g.centre_target(item, node) + np.array([0.0, 0.0, INSERT_ABOVE]))
                return Sequence(MoveTo(a, above, lin_vel=SLOW, track=self.track), Insert(a, INSERT_ABOVE), Open(a),
                                Call(lambda rb: g.held.pop(a, None)), MoveTo(a, lambda rb: up(rb.target[a], HOVER)))
            return Sequence(MoveTo(a, lambda rb: g.carry(a, g.centre_target(item, node)), lin_vel=SLOW,
                                   track=self.track),
                            Open(a), Call(lambda rb: g.held.pop(a, None)), MoveTo(a, lambda rb: up(rb.target[a], HOVER)))

        if x.kind == "letgo":
            if s.hold[a] in M.articulated:                        # off a drawer bar: back out along the approach
                return Sequence(Open(a), TcpMove(a, dp=(0.0, 0.0, -APPROACH)),
                                MoveTo(a, lambda rb: up(rb.target[a], HOVER)))
            return Sequence(Open(a), MoveTo(a, lambda rb: up(rb.target[a], HOVER)))

        if x.kind == "joint":
            body = g.bodies[x.obj]
            d = np.array(body["open_dir"])

            def slide(rb):
                now = abs(rb.qpos(body["joint"]))                 # how far it is open now [m]
                dist = PULL * body["travel"] - now if x.target == "open" else -now
                return TcpMove(a, dp=rb.target[a][1].T @ (dist * d), lin_vel=0.06)
            return Lazy((a,), slide)

        if x.kind == "carry":
            t, cur = x.obj, s.loc[x.obj]
            lift = SpatialSync(delta=([0.0, 0.0, LIFT], [0.0, 0.0, 0.0]))
            if x.target == "up":
                return lift

            def lower(spot):
                def build(rb):
                    if spot not in g.regions:
                        return SpatialSync(delta=([0.0, 0.0, -LIFT], [0.0, 0.0, 0.0]))
                    dz = g.site(spot)[2] + SET_DOWN - rb.body_pose(t)[0][2]
                    return SpatialSync(delta=([0.0, 0.0, dz], [0.0, 0.0, 0.0]))
                return Lazy(M.arms, build)
            if cur == f"up@{x.target}":                           # set down where it was lifted
                return lower(x.target)

            def over(rb):
                p, site = rb.body_pose(t)[0], g.site(x.target)
                goal = np.array([site[0], site[1], max(p[2], site[2] + CARRY_CLEAR)])
                return SpatialSync(delta=(goal - p, [0.0, 0.0, 0.0]))
            parts = [] if cur.startswith("up@") else [lift, Wait(0.3)]
            return Sequence(*parts, Lazy(M.arms, over), Wait(0.3), lower(x.target))

        if x.kind == "handover":
            giver, receiver, item, node = a, M.other(a), s.hold[a], x.target

            def bookkeep(rb):                                     # the receiver holds it now, unless its grasp missed
                if g.touching(receiver, item):
                    g.record(receiver, item)
                    g.held.pop(giver, None)
            return Sequence(Handover(giver, receiver, point=g.carry(giver, g.site(node))[0],
                                     receiver_grasp=lambda rb: g.grasp(item, receiver), obj=item),
                            Call(bookkeep))

        if x.kind == "push":
            o, frm, to = x.obj, s.loc[x.obj], x.target
            d = g.push_dir(frm) if "push_to" in g.regions[frm] else _unit(g.site(to) - g.site(frm))
            target = g.site(to)
            reached = lambda rb: float((rb.body_pose(o)[0] - target)[:2] @ d[:2]) >= -0.005
            dist = float(np.linalg.norm((target - g.site(frm))[:2])) + 0.03
            start = lambda rb: _push_start(g, o, d)
            if o in M.containers:                                 # from behind its wall; back off before lifting
                back = lambda rb: (rb.target[a][0] - RETREAT * d, rb.target[a][1])
                return Sequence(Close(a), MoveTo(a, start, lin_vel=SLOW), Push(a, d, dist, until=reached),
                                MoveTo(a, back, lin_vel=SLOW), MoveTo(a, lambda rb: up(rb.target[a], HOVER)), Open(a))
            return Sequence(Close(a), MoveTo(a, start, lin_vel=SLOW, track=self.track),
                            Push(a, d, dist, until=reached), MoveTo(a, lambda rb: up(rb.target[a], HOVER)), Open(a))

        raise NotImplementedError(f"no silos for {x}")

    def parts(self, M: Mo.Model, s: Mo.State, step) -> list[tuple[list, Skill]]:
        """The joint step as (acts, skill) parts that run side by side: both moves on one σ2 phase, else one part per
        act, plus σ6 Hold (acts []) for an idle arm that grips a body."""
        acts = sorted(step, key=str)
        moves = [x for x in acts if x.kind == "move"]
        if len(moves) == 2:
            goals = {x.arms[0]: self._goal(M, s, step, x.arms[0], x.target) for x in moves}
            out = [(moves, SyncMoveTo(goals["left"], goals["right"], track=self.track))]
        else:
            out = [([x], self.act(M, s, step, x)) for x in acts]
        busy = {a for x in acts for a in x.arms}
        for a in M.arms:
            if a not in busy and s.hold[a] is not None and s.hold[a] not in M.items:
                out.append(([], Hold(a)))
        return out

    def step(self, M: Mo.Model, s: Mo.State, step) -> Skill:
        """The whole joint step as one skill: its parts in parallel."""
        skills = [sk for _, sk in self.parts(M, s, step)]
        return skills[0] if len(skills) == 1 else Parallel(*skills)

    def own(self, M: Mo.Model, s: Mo.State, x: Mo.Act) -> set[str]:
        """Objects x itself moves or opens (an item it takes, puts or pushes, a tray or drawer it holds, the tray or
        container it puts into). Their facts change while x runs, so a monitor must not read them as an event. A move
        has none (an item carried along is still held)."""
        if x.kind == "move":
            return set()
        out = {x.obj} if x.obj else set()
        out |= {s.hold[a] for a in x.arms if s.hold[a]}
        if x.kind == "release" and M.places[x.target].owner:
            out.add(M.places[x.target].owner)
        return {o for o in out if o in self.g.items or o in self.g.bodies}


def node_of(M: Mo.Model, n: str) -> str:
    """The scene node of a model node: a drawer's open position is its handle."""
    return next((art.handle for art in M.articulated.values() if art.open_node == n), n)


def merge(observed: Mo.State, belief: Mo.State, keep: set[str]) -> Mo.State:
    """`observed`, but objects in `keep` (in motion: a running action moves them, or they have not settled) as in
    `belief`: their loc / q, and which hand holds them."""
    s = observed.copy()
    for o in keep:
        if o in belief.loc:
            s.loc[o] = belief.loc[o]
        if o in belief.q:
            s.q[o] = belief.q[o]
    for a in s.hold:
        if s.hold[a] in keep or belief.hold[a] in keep:
            s.hold[a] = belief.hold[a]
    return s


def signature(s: Mo.State, skip: set[str] = frozenset()) -> frozenset:
    """The object part of a state (where things are, what the hands hold, the joints), minus objects in `skip`; the
    hands' nodes are left out. Two looks with the same signature mean nothing happened symbolically."""
    return frozenset([("loc", o, v) for o, v in s.loc.items() if o not in skip]
                     + [("hold", a, h) for a, h in s.hold.items() if h is not None and h not in skip]
                     + [("q", d, v) for d, v in s.q.items() if d not in skip])


def _unit(v):
    v = np.array(v, float)
    v[2] = 0.0
    return v / np.linalg.norm(v)


def _push_start(g: Grounding, item: str, d: np.ndarray):
    """Closed fingers just behind the item (opposite the push direction d), at its centre height."""
    p, R = g.robot.body_pose(item)
    extent = float(np.abs(d) @ (np.abs(R) @ np.array(g.items[item]["half"])))
    return p - (extent + PUSH_GAP) * d, top_down(facing(np.cross([0.0, 0.0, 1.0], d), [0.0, 1.0, 0.0]))
