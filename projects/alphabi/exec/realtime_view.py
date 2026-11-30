#!/usr/bin/env python
"""The BC policy in real time: a fixed-rate monitor, moves that track moving objects, and preemption.

policy_direct.py decides once per joint step and runs each step blind to the end. Here, while a step runs:
    1. Tracking: every move onto an object (hover over it, the grasp approach, a handle, a place) is re-aimed at the
       object's live pose every control tick (SiloExecutor with track=True), so a slid object is followed.
    2. Monitor at --rate Hz: the scene is read back into the model state. If the objects' part of it changed (an
       item is somewhere else, gone, dropped), the policy is queried on the new state. If the running step is no
       longer legal, or another step scores better by more than --margin (hysteresis: no flip-flopping between steps
       that score alike), the running step is stopped and the new one starts from where the arms are.
    3. Stable symbols: an item that is moving (faster than MOVING m/s) keeps its last place until it has been still
       for SETTLE s; only then does it get a place again (an existing node, or a new loose node).
    4. Only moves (sigma1 / sigma2) are stopped. A grasp, release, handover, carry, push or drawer pull runs to its
       end, so no coupled two-arm action is cut off halfway. In a step that pairs one arm's move with the other
       arm's grasp / release, only the move is stopped (that arm holds where it is); the other arm finishes first.
The policy is the same network as policy_direct (one forward pass, 5-30 ms); between symbolic changes its input, and
so its answer, does not change, so it is only re-run when the symbols change.

Default: independent arms (an arm that finishes gets its next action at once). --lockstep: both arms start and end
each joint step together. No PDDL: model actions go straight to the silos (silo_exec), the scene is read straight
into the model state.

Disturbance for testing (--slide, repeatable): "<trigger>|<obj>|<dx>,<dy>|<seconds>" slides an object on the table by
(dx, dy) over <seconds>, starting when <trigger> happens: a substring of the chosen step ("move(left, pick-l)") or
a sim time "t=12.5". The slide stops early if a hand touches the object.

    PY=~/.venvs/armos_ws/bin/python
    $PY projects/alphabi/exec/realtime_view.py env1 --viewer --slide "move(left, pick-l)|p|0,0.08|2"
    $PY projects/alphabi/exec/realtime_view.py env1 --viewer --slide "move(left, pick-l)|p|-0.05,-0.75|4"   # out of
        # the left arm's reach: the right arm takes over
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, replace

from policy_common import crossing, key, load_net, load_task, objects, score    # sets up the import paths

import numpy as np                                 # noqa: E402
import torch                                       # noqa: E402

import graph as GR                                 # noqa: E402  (bc)
import model as Mo                                 # noqa: E402  (cpsat)
from disturb import install, moving_away           # noqa: E402
from run_pddl_plan import Grounding                # noqa: E402  (scene map -> poses, contact checks)
from perturb import apply_sim, due, parse         # noqa: E402
from silo_exec import SiloExecutor, facts, merge, node_of, observe, signature, task_model   # noqa: E402
from sim.skills import BimanualRobot, Wait, run    # noqa: E402
from sim.skills.silos import MoveTo, Open, Sequence   # noqa: E402
from smap import map_for                           # noqa: E402
from state import adopt_loose, rereach             # noqa: E402

MOVING = 0.02            # an item faster than this is moving [m/s]
SETTLE = 0.5             # ... and gets a place again once it has been still this long [s]
URGENT = 8.0             # a moving item that will leave the table or every arm's reach within this time is urgent [s]
REACH = 0.82             # as sim/tools/pddl_map.py [m]
LOOKAHEAD = 2.0          # an arm can catch an urgent item if it reaches it now and where it will be this much later [s]


@dataclass
class Slide:
    trigger: str
    obj: str
    dxy: np.ndarray
    seconds: float
    t0: float | None = None
    p0: np.ndarray | None = None
    done: bool = False

    @staticmethod
    def parse(spec: str) -> "Slide":
        trig, obj, dxy, sec = spec.split("|")
        return Slide(trig, obj, np.array([float(v) for v in dxy.split(",")]), float(sec))

    def check(self, robot, chosen: str | None) -> None:
        if self.t0 is not None or self.done:
            return
        hit = robot.t >= float(self.trigger[2:]) if self.trigger.startswith("t=") else (
            chosen is not None and self.trigger in chosen)
        if hit:
            self.t0, self.p0 = robot.t, robot.body_pose(self.obj)[0].copy()
            print(f"  [slide] {self.obj} starts sliding by {self.dxy.tolist()} m over {self.seconds} s "
                  f"(t = {robot.t:.1f} s)", flush=True)

    def update(self, robot, g) -> None:
        """Kinematically slide the body (position and matching velocity) while active."""
        if self.t0 is None or self.done:
            return
        f = (robot.t - self.t0) / self.seconds
        touched = any(g.touching(a, self.obj) for a in g.map["arms"])
        if f >= 1.0 or touched:
            self.done = True
            j = robot.m.joint(self.obj).id
            robot.d.qvel[robot.m.jnt_dofadr[j]:robot.m.jnt_dofadr[j] + 6] = 0.0
            print(f"  [slide] {self.obj} stops{' (touched)' if touched else ''} at "
                  f"{np.round(robot.body_pose(self.obj)[0], 3).tolist()} (t = {robot.t:.1f} s)", flush=True)
            return
        j = robot.m.joint(self.obj).id
        qa, va = robot.m.jnt_qposadr[j], robot.m.jnt_dofadr[j]
        robot.d.qpos[qa:qa + 2] = self.p0[:2] + f * self.dxy
        robot.d.qvel[va:va + 2] = self.dxy / self.seconds
        robot.d.qvel[va + 3:va + 6] = 0.0


class Symbols:
    """The observed model state, with stable places for moving items (point 3). New nodes (a loose item, an urgent
    item's moving node, a dropped item's landing node) are added to the task, and the model is rebuilt from it."""

    def __init__(self, g, problem):
        self.g, self.problem = g, problem
        self.still_since: dict[str, float] = {}
        self.last: dict[str, tuple[float, np.ndarray]] = {}
        self.vel: dict[str, np.ndarray] = {}
        self.follow: dict[str, str] = {}         # urgent item -> its node, which moves with it
        self.dropped: set[str] = set()           # items that left a hand and got a landing node at once
        self.landing: dict[str, str] = {}        # ... and that node
        self.streak: dict[str, int] = {}         # consecutive looks an item was seen sliding
        tid = g.robot.m.geom("table").id
        self.table_top = float(g.robot.d.geom_xpos[tid][2] + g.robot.m.geom_size[tid][2])
        self._for, self._M, self._st = None, None, None

    def model(self) -> Mo.Model:
        """The minimal model of the task as it is now (rebuilt when a node was added)."""
        if self._for is not self.problem:
            self._M = task_model(self.problem)
            self._st, self._for = GR.Static(self._M), self.problem
        return self._M

    @property
    def static(self):
        self.model()
        return self._st

    def items(self) -> list[str]:
        return objects(self.problem, "item")

    def _add(self, objs, init) -> None:
        if objs != list(self.problem.objects) or init != set(self.problem.init):
            self.problem = replace(self.problem, objects=objs, init=init)

    def unsettled(self) -> set[str]:
        """Items that moved (position change since the last look, faster than MOVING) within the last SETTLE s."""
        rb, out = self.g.robot, set()
        for o in self.items():
            p = rb.body_pose(o)[0].copy()
            t_last, p_last = self.last.get(o, (rb.t - 1.0, p))
            if rb.t - t_last < 0.05:                 # too soon after the last look for a usable velocity
                p, t_now = p_last, t_last
            else:
                t_now = rb.t
                self.last[o] = (rb.t, p)
            if any(self.g.touching(a, o) for a in self.g.map["arms"]):
                self.still_since.pop(o, None)
                continue                         # carried: it is held, whatever its speed
            if t_now > t_last:
                self.vel[o] = (p - p_last) / (t_now - t_last)
            self.vel.setdefault(o, np.zeros(3))
            v = float(np.linalg.norm(self.vel[o]))
            if v > MOVING:
                self.still_since[o] = None
            elif self.still_since.get(o, 0.0) is None:
                self.still_since[o] = rb.t
            t = self.still_since.get(o, 0.0)
            if t is None or rb.t - t < SETTLE:
                out.add(o)
        return out

    def _follow(self, o: str, t_left: float) -> None:
        """Give urgent item o a node that moves with it (created once, moved to the item at every look)."""
        g, rb = self.g, self.g.robot
        base = rb.body_pose(o)[0] - np.array([0.0, 0.0, g.rest_z(o)])
        objs, init = list(self.problem.objects), set(self.problem.init)
        if o not in self.follow:
            k = sum(1 for r, _ in objs if r.startswith(f"{o}-loose"))
            r = self.follow[o] = f"{o}-loose{k}"
            objs.append((r, "region"))
            init.add(("placeable", r))
            print(f"  [urgent] {o} is moving and leaves the table or all reach in {t_left:.1f} s: node {r} "
                  f"follows it", flush=True)
            ahead = base + np.r_[self.vel.get(o, np.zeros(3))[:2], 0.0] * LOOKAHEAD     # where it will be
            for a in g.map["arms"]:                  # who can catch it: reaches it now and where it will be soon
                sh = rb.d.body(f"{a}_link1").xpos
                if np.linalg.norm(base - sh) <= REACH and np.linalg.norm(ahead - sh) <= REACH:
                    init.add(("reachable", a, r))
        r = self.follow[o]
        g.regions[r] = {"kind": "surface", "pos": base.round(4).tolist(), "loose": True}
        for a in g.map["arms"]:                      # later only lose an arm, once the item is out of its reach
            if np.linalg.norm(base - rb.d.body(f"{a}_link1").xpos) > REACH:
                init.discard(("reachable", a, r))
        self._add(objs, init)

    def _landing(self, o: str) -> None:
        """An item that just left a hand (slipped, dropped): a node straight below it on the table, at once.
        Losing the grasp is certain the moment the fingers lose contact; where it rests is not yet, so it gets the
        likely spot now and a better one once it has settled (if it bounced off)."""
        g, rb = self.g, self.g.robot
        p = rb.body_pose(o)[0]
        base = np.array([p[0], p[1], self.table_top])
        objs, init = list(self.problem.objects), set(self.problem.init)
        k = sum(1 for r, _ in objs if r.startswith(f"{o}-loose"))
        r = f"{o}-loose{k}"
        objs.append((r, "region"))
        init.add(("placeable", r))
        g.regions[r] = {"kind": "surface", "pos": base.round(4).tolist(), "loose": True}
        for a in g.map["arms"]:
            if np.linalg.norm(base - rb.d.body(f"{a}_link1").xpos) <= REACH:
                init.add(("reachable", a, r))
        self._add(objs, init)
        self.landing[o] = r
        print(f"  [dropped] {o} left the hand: landing node {r} at {base.round(3).tolist()}", flush=True)

    def observe(self, belief: Mo.State, expect=()) -> tuple[Mo.State, list[str]]:
        """The scene as a model state (hands' nodes from `belief`). Items still moving keep their place in `belief`,
        except urgent ones, which get a node that follows them. Returns the state and the items found nowhere."""
        moving = self.unsettled()
        arms = self.g.map["arms"]
        for o in self.items():
            touched = any(self.g.touching(a, o) for a in arms)
            if touched:
                self.dropped.discard(o)
            elif belief.loc.get(o) == "hand" and o not in self.dropped and o in moving and o not in expect:
                self.dropped.add(o)                  # held a moment ago, now falling: not a release
                self._landing(o)
        for o in list(self.follow):
            if any(self.g.touching(a, o) for a in arms) or o not in moving:
                del self.follow[o]               # caught, or it stopped: its node stays where it is
        for o in self.items():
            v = self.vel.get(o, np.zeros(3))
            base = self.g.robot.body_pose(o)[0][2] - self.g.rest_z(o)
            sliding = (o in moving and np.linalg.norm(v[:2]) > MOVING and abs(v[2]) < 0.05
                       and abs(base - self.table_top) < 0.01)              # on the table top, not falling / carried
            self.streak[o] = self.streak.get(o, 0) + 1 if sliding else 0
            if o in self.follow:
                self._follow(o, URGENT)                  # keep its node on it
            elif self.streak[o] >= 2 and o not in expect:       # not an object a running action moves (a push)
                t_left = moving_away(self.g, o, v, URGENT)
                if t_left is not None:
                    self._follow(o, t_left)
        self.problem = adopt_loose(self.g, self.problem, skip=moving)
        obs, missing = observe(self.g, self.model(), belief)
        for o in [o for o in moving & self.dropped if o in self.landing]:  # falling / settling: at its landing node
            obs.loc[o] = self.landing[o]
        # items still moving (not urgent) keep their place in `belief`; so does any item the scene cannot place
        on_table = lambda o: self.g.robot.body_pose(o)[0][2] - self.g.rest_z(o) > 0.9         # noqa: E731
        keep = (moving - set(self.follow) - self.dropped) | {o for o in self.items()
                                                             if o not in obs.loc and on_table(o)}
        if keep:
            obs = merge(obs, belief, keep)
        return obs, [o for o in missing if o not in obs.loc]


class Perturber:
    """--perturb (perturb.py): fired after <n> finished actions (independent arms) or joint steps (--lockstep), or
    the first time a fact holds in the believed state ("hand-at,right,mid"). The monitor then sees the change like
    any other. A block takes the reach out of the task (the model is rebuilt)."""

    def __init__(self, specs, robot, g, sym, hold: float):
        self.ps = sorted((parse(s) for s in specs), key=lambda p: (p.after is None, p.after or 0))
        self.robot, self.g, self.sym, self.hold, self.gone = robot, g, sym, hold, set()

    def fire(self, n: int, M, s) -> list:
        due_now = [k for k, p in enumerate(self.ps) if k not in self.gone and due(p, n, facts(M, s))]
        for k in due_now:
            self.gone.add(k)
            p = self.ps[k]
            print(f"  [perturb] {p} (t = {self.robot.t:.1f} s)", flush=True)
            b = apply_sim(p, self.robot, self.g, run, Open)
            sym = self.sym
            if b:
                sym.problem = replace(sym.problem, init=set(sym.problem.init) - {("reachable", *b)})
            if p.kind == "shift":
                sym.problem = rereach(self.g, sym.problem, p.obj)
            if self.robot.viewer is not None and self.hold:
                run(self.robot, Wait(self.hold))
        return [self.ps[k] for k in due_now]


def park(g, arm: str, node: str):
    """Pose to park a stopped arm: above the node it left (home: its home pose), keeping its orientation."""
    if g.regions[node]["kind"] == "home":
        return g.home[arm]
    return lambda rb: (g.site(node) + np.array([0.0, 0.0, 0.2]), rb.target[arm][1])


def urgent_only(sym, legal) -> list[bool] | None:
    """Which legal steps go for an urgent item (move to its node or grasp it); None if nothing is urgent or no
    step does."""
    if not sym.follow:
        return None
    regions, items = set(sym.follow.values()), set(sym.follow)
    keep = [any((x.kind == "move" and x.target in regions) or (x.kind == "grasp" and x.obj in items) for x in y)
            for y in legal]
    return keep if any(keep) else None


# ----------------------------------------------------------------------------------------------- independent arms
SETTLE_AFTER = {"release", "push", "letgo", "handover", "carry", "joint"}   # a short pause for the scene to settle


def moving_nodes(M, s, x) -> set[str]:
    """Nodes a body passes through while x runs: a pushed object's start and end, a carried tray's openings and
    handles. No other hand may go there meanwhile."""
    if x.kind == "push":
        return {s.loc[x.obj], x.target}
    if x.kind == "carry":
        return {n for sp in M.bimanual[x.obj].values() for n in (*sp.access, *sp.handles.values())}
    return set()


def touched_nodes(M, s, x) -> set[str]:
    if x.kind == "move":
        return {x.target}
    if x.kind in ("grasp", "release"):
        return {s.ee[x.arms[0]]}
    return set()


@dataclass
class Running:
    x: Mo.Act
    skill: object
    t0: float
    own: set           # objects x moves (their facts are not read from the scene while it runs)
    objs0: frozenset   # the objects' signature when it started (did it change anything?)
    s0: str            # key of the state it started in
    frm: str           # the node its arm left (where a stopped move parks)


def run_async(args, net, robot, g, ex, sym, slides, pert) -> None:
    """Independent arms: an arm that finishes its action is given its next one at once, while the other arm keeps
    going. Candidates are the legal joint steps that keep the actions still running (model.legal requires both
    orders to give the same result, so a new action can neither depend on nor break a half-finished one). The
    scene is read at the monitor rate and whenever an action ends; on a symbolic change the policy decides again
    and may stop running moves (points 2-4 of the module docstring)."""
    every = max(int(round(1.0 / (args.rate * robot.dt))), 1)
    running: dict[Mo.Act, Running] = {}
    aux: dict[str, object] = {}          # arm -> parking move of an arm whose move was stopped
    stray: dict[str, str] = {}           # arm stopped mid-move -> the node it left
    seen: set[str] = set()
    fails: dict[tuple, int] = {}
    ended: list = []                     # non-move actions that just ended: ((state key, act), objects at start)
    pert.fire(0, sym.model(), sym.model().init)
    belief, _ = sym.observe(sym.model().init)
    decisions, preempts, events, started, net_ms, status, finished = 0, 0, 0, 0, [], None, 0
    t_wall, t0, tick, decide = time.time(), robot.t, 0, True
    T = lambda: robot.t - t0             # noqa: E731
    reach_of = lambda: frozenset(f for f in sym.problem.init if f[0] == "reachable")   # noqa: E731
    #  (any reach change is an event: a follow node losing an arm, a perturbation moving or blocking a node)
    reach_seen = reach_of()
    print(f"BC policy {args.run}, independent arms: monitor {args.rate:g} Hz, tracking "
          f"{'off' if args.no_track else 'on'}, switch margin {args.margin:g}")

    def stop(x, why):
        nonlocal preempts
        r = running.pop(x)
        if x.kind == "move":
            stray[x.arms[0]] = r.frm
        preempts += 1
        print(f"{T():6.1f} s  {'+'.join(x.arms):<11} stop   {x}  ({why})", flush=True)

    while True:
        if T() > args.time_budget:
            status = "FAIL (time budget)"
            break
        # 1. advance the running actions; an ended action applies its effects to the belief
        for x in list(running):
            r = running[x]
            done = r.skill.update(robot)
            late = robot.t - r.t0 > r.skill.timeout + 5.0
            if not (done or late):
                continue
            del running[x]
            M = sym.model()
            if done:
                if Mo.check_act(M, belief, x) is None:       # (else the scene already says otherwise: read below)
                    belief = Mo.apply_act(M, belief, x)
                if x.kind != "move":
                    ended.append(((r.s0, x), r.objs0))          # checked against the scene below
            print(f"{T():6.1f} s  {'+'.join(x.arms):<11} {'done ' if done else 'LATE '}  {x.silo(M)} {x}  "
                  f"({robot.t - r.t0:.1f} s)", flush=True)
            finished += 1
            pert.fire(finished, M, belief)
            decide = True
        for a in list(aux):
            if aux[a].update(robot):
                del aux[a]
        for sl in slides:
            sl.update(robot, g)
        robot.step()
        tick += 1
        if not decide and tick % every:
            continue
        for sl in slides:
            sl.check(robot, None)

        # 2. read the scene; objects that running actions are changing stay as believed
        own = set().union(*(r.own for r in running.values())) if running else set()
        now, missing = sym.observe(belief, own)
        reach_now = reach_of()
        changed = signature(now, own) != signature(belief, own) or reach_now != reach_seen
        if not (changed or decide):
            continue
        reach_seen = reach_now
        belief = merge(now, belief, own)
        for fk, objs0 in ended:                                          # it ran, but no object is any different
            if signature(belief) == objs0:
                fails[fk] = fails.get(fk, 0) + 1
        ended.clear()
        event = changed and not decide
        if changed:
            seen.clear()
            if event:
                events += 1
                print(f"{T():6.1f} s  EVENT  the scene changed", flush=True)
        decide = False
        M = sym.model()
        if missing:
            status = f"FAIL ({', '.join(missing)} off every place, e.g. on the floor)"
            break
        if Mo.goal_holds(M, belief):
            if not running:
                status = "SUCCESS"
                break
            continue

        # 3. decide: the legal joint steps that keep the running actions
        s = belief
        for x in [x for x in running if x.kind == "move" and Mo.check_act(M, s, x) is not None]:
            stop(x, "no longer fits the scene")
        run_ = frozenset(x for x in running if Mo.check_act(M, s, x) is None)
        orphan = {a for x in running if x not in run_ for a in x.arms}   # finishing, not in the model any more
        t_net = time.perf_counter()
        legal, sc = score(net, M, s, sym.static)
        net_ms.append(1000 * (time.perf_counter() - t_net))
        if not legal:
            if running or aux:
                continue
            status = "FAIL (no legal step)"
            break
        urgent = urgent_only(sym, legal)

        def ok(y, base, M=M, s=s):
            if not base <= y:
                return False
            new = y - base
            if any(set(x.arms) & orphan for x in new) or not ex.supported(M, s, new):
                return False
            if any(fails.get((key(s), x), 0) >= 2 for x in new) or crossing(g, M, s, y):
                return False
            if len(y) == 2:
                a, b = sorted(y, key=str)
                if touched_nodes(M, s, a) & moving_nodes(M, s, b) or touched_nodes(M, s, b) & moving_nodes(M, s, a):
                    return False
            return True

        def cands(base, M=M, s=s, legal=legal, urgent=urgent):
            idx = [i for i, y in enumerate(legal) if ok(y, base)]
            if urgent is not None and any(urgent[i] for i in idx):
                idx = [i for i in idx if urgent[i]]
            fresh = [i for i in idx if legal[i] == base or key(Mo.apply_step(M, s, legal[i])) not in seen]
            return fresh or idx

        def best(base, sc=sc):
            idx = cands(base)
            return max(idx, key=lambda i: float(sc[i])) if idx else None

        keep = best(run_)
        choice = keep
        if changed:                                  # a symbolic change: running moves may give way (hysteresis)
            moves = frozenset(x for x in run_ if x.kind == "move")
            alt = best(run_ - moves) if moves else None
            if alt is not None and not moves <= legal[alt] and (
                    keep is None or float(sc[alt] - sc[keep]) > args.margin):
                for x in moves - legal[alt]:
                    stop(x, "another step scores higher" if keep is not None else "no step keeps it")
                run_, choice = run_ & legal[alt], alt
        if choice is None:
            if not running and not aux:
                status = "FAIL (no executable step)"
                break
            continue
        y = legal[choice]
        # an arm that would wait: start its part of the predicted next joint step now, if that is legal alongside
        # the running actions (the network learned from lockstep plans, where waiting for the other arm is free)
        free = [a for a in M.arms if a not in {b for x in y for b in x.arms}]
        if free and y:
            s2 = Mo.apply_step(M, s, y)
            legal2, sc2 = score(net, M, s2, sym.static)
            if legal2:
                y2 = legal2[int(sc2.argmax())]
                index = {z: i for i, z in enumerate(legal)}
                for x2 in sorted(y2, key=str):
                    z = index.get(y | {x2})
                    if set(x2.arms) <= set(free) and z is not None and ok(legal[z], run_) and (
                            key(Mo.apply_step(M, s, legal[z])) not in seen):
                        y, choice = legal[z], z
                        free = [a for a in free if a not in x2.arms]
        new = sorted(y - run_, key=str)
        seen.add(key(s))
        decisions += 1
        busy = {a for x in running for a in x.arms}
        moves_now = {r.x for r in running.values() if r.x.kind == "move"} | {z for z in new if z.kind == "move"}
        for x in new:
            for a in x.arms:
                aux.pop(a, None)
                stray.pop(a, None)
            sk = ex.act(M, s, moves_now | {x}, x)      # a move waits above a node the other hand is at / goes to
            if x.kind in SETTLE_AFTER:
                sk = Sequence(sk, Wait(0.3))
            sk.start(robot)
            running[x] = Running(x, sk, robot.t, ex.own(M, s, x), signature(belief), key(s),
                                 node_of(M, s.ee[x.arms[0]]))
            started += 1
            busy |= set(x.arms)
            label = f"{x.silo(M)} {x}"
            for sl in slides:
                sl.check(robot, label)
            print(f"{T():6.1f} s  {'+'.join(x.arms):<11} start  {label}", flush=True)
        for a, node in list(stray.items()):                    # a stopped arm with nothing to do: park
            if a not in busy:
                aux[a] = MoveTo(a, park(g, a, node))
                aux[a].start(robot)
                del stray[a]
        if not running and not aux:
            status = "FAIL (dead end: nothing to run)"
            break

    print(f"\n{status} | {started} actions, {decisions} decisions, {preempts} stopped, {events} scene events | "
          f"policy {np.mean(net_ms) if net_ms else 0:.1f} ms/call | {T():.1f} s sim, {time.time() - t_wall:.1f} s wall")
    if args.viewer:
        run(robot, Wait(args.linger))


# ----------------------------------------------------------------------------------------------- lockstep
def run_lockstep(args, net, robot, g, ex, sym, slides, env, pert) -> None:
    """Both arms start and end each joint step together; while it runs, the monitor may stop its moves."""
    every = max(int(round(1.0 / (args.rate * robot.dt))), 1)
    seen: set[str] = set()
    fails: dict[tuple, int] = {}       # (state, step) -> times it ran without changing the objects
    stray: dict[str, str] = {}         # arm stopped mid-move -> the node it left
    decisions, preempts, queries, net_ms, status, t_wall = 0, 0, 0, [], None, time.time()
    reach_of = lambda: frozenset(f for f in sym.problem.init if f[0] == "reachable")   # noqa: E731
    #  (any reach change is an event: a follow node losing an arm, a perturbation moving or blocking a node)
    print(f"{env}: BC policy {args.run}, real time: monitor {args.rate:g} Hz, tracking "
          f"{'off' if args.no_track else 'on'}, switch margin {args.margin:g}")
    pert.fire(0, sym.model(), sym.model().init)
    belief, missing = sym.observe(sym.model().init)
    while True:
        M = sym.model()
        if missing:
            status = f"FAIL ({', '.join(missing)} off every place, e.g. on the floor)"
            break
        if Mo.goal_holds(M, belief):
            status = "SUCCESS"
            break
        if decisions >= args.max_steps:
            status = "FAIL (step budget)"
            break
        s = belief
        seen.add(key(s))
        t0 = time.perf_counter()
        legal, sc = score(net, M, s, sym.static)
        if not legal:
            status = "FAIL (no legal step)"
            break
        bad = torch.tensor([not ex.supported(M, s, y) or key(Mo.apply_step(M, s, y)) in seen
                            or fails.get((key(s), y), 0) >= 2 or crossing(g, M, s, y) for y in legal])
        keep = urgent_only(sym, legal)
        if keep is not None:                                        # a deadline: secure the urgent item first
            bad |= ~torch.tensor(keep)
        if not bad.all():
            sc = sc.masked_fill(bad, float("-inf"))
        y = legal[int(sc.argmax())]
        net_ms.append(1000 * (time.perf_counter() - t0))
        label = " ‖ ".join(f"{x.silo(M)} {x}" for x in sorted(y, key=str))
        decisions += 1
        for sl in slides:
            sl.check(robot, label)
        objs_start, t_start, why, stopped = signature(belief), robot.t, None, False
        own = set().union(*(ex.own(M, s, x) for x in y))            # what this step itself moves / opens
        sig0, reach0 = signature(belief, own), reach_of()
        parts = ex.parts(M, s, y)
        used = {arm for x in y for arm in x.arms}
        for arm, node in list(stray.items()):
            if arm not in used:                                      # a stopped arm with nothing to do: park
                parts.append(([], MoveTo(arm, park(g, arm, node))))
            del stray[arm]
        for _, sk in parts:
            sk.start(robot)
        active, dropped = set(range(len(parts))), set()
        movable = {k for k, (acts, _) in enumerate(parts) if acts and all(a.kind == "move" for a in acts)}
        limit = robot.t + max(sk.timeout for _, sk in parts) + 5.0
        tick = 0
        while active:
            for sl in slides:
                sl.update(robot, g)
            active -= {k for k in active if parts[k][1].update(robot)}
            if not active:
                break
            if robot.t > limit:
                why = "timeout"
                break
            robot.step()
            tick += 1
            if tick % every:
                continue
            for sl in slides:
                sl.check(robot, None)
            if stopped or not (active & movable):
                continue                                             # point 4: nothing that may be stopped
            now, gone = sym.observe(belief, own)                     # hands: as at the step's start
            reach_now = reach_of()
            if signature(now, own) == sig0 and reach_now == reach0:
                continue                                             # nothing else changed symbolically
            sig0, reach0 = signature(now, own), reach_now
            queries += 1
            t0 = time.perf_counter()
            Mn = sym.model()
            if gone:
                why = "scene off the task model"
            else:
                legal_n, sc_n = score(net, Mn, now, sym.static)
                net_ms.append(1000 * (time.perf_counter() - t0))
                keep = urgent_only(sym, legal_n)
                if keep is not None:
                    sc_n = sc_n.masked_fill(~torch.tensor(keep), float("-inf"))
                cross = torch.tensor([crossing(g, Mn, now, yy) for yy in legal_n])
                if legal_n and not cross.all():
                    sc_n = sc_n.masked_fill(cross, float("-inf"))
                best = int(sc_n.argmax()) if legal_n else None
                cur = legal_n.index(y) if y in legal_n else None
                if best is not None and best != cur and (cur is None or float(sc_n[best] - sc_n[cur]) > args.margin):
                    why = ("running step no longer legal" if cur is None else
                           f"another step scores {float(sc_n[best] - sc_n[cur]):.1f} higher") + \
                          f" ({' ‖ '.join(map(str, sorted(legal_n[best], key=str)))})"
            if why is not None:                                      # stop the moves, let the rest finish
                stopped = True
                dropped = active & movable
                active -= dropped
                # a stopped arm stays where it is; if the next step gives it nothing to do, it parks above the node
                # it left (where the model state still has it)
                for k in dropped:
                    for a in parts[k][0]:
                        stray[a.arms[0]] = node_of(M, s.ee[a.arms[0]])
        predicted = belief
        if why != "timeout":
            run(robot, Wait(0.3))
            predicted = Mo.apply_step(M, belief, [a for k, (acts, _) in enumerate(parts) if k not in dropped
                                                  for a in acts])
        fired = pert.fire(decisions, M, predicted)
        if fired and why is None:
            why = "perturbation " + ", ".join(map(str, fired))
        belief, missing = sym.observe(predicted)
        if not stopped and any(x.kind != "move" for x in y) and signature(belief) == objs_start:
            fails[(key(s), y)] = fails.get((key(s), y), 0) + 1   # it ran, but no object is any different
        if why is not None:
            preempts += stopped
            seen.clear()
        print(f"{decisions - 1:>3}  {label:<58} {robot.t - t_start:5.1f} s"
              f"{('  STOPPED: ' if stopped else '  EVENT: ') + why if why else ''}", flush=True)
    print(f"\n{status} | {decisions} decisions, {preempts} preempted | {queries} re-queries while moving | "
          f"policy {np.mean(net_ms):.1f} ms/call | {robot.t:.1f} s sim, {time.time() - t_wall:.1f} s wall")
    if args.viewer:
        run(robot, Wait(args.linger))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("env", help="env1 .. env3 (a prefix of a task in pddl/tasks)")
    ap.add_argument("--run", default="v1_r3", help="trained model: alphabi/bc/out/<run>/model.pt")
    ap.add_argument("--rate", type=float, default=10.0, help="monitor rate [Hz]")
    ap.add_argument("--margin", type=float, default=1.0, help="switch only if another step scores this much higher")
    ap.add_argument("--slide", action="append", default=[], help="<trigger>|<obj>|<dx>,<dy>|<seconds>")
    ap.add_argument("--no-track", action="store_true", help="moves aim at where the object was (as policy_direct)")
    ap.add_argument("--perturb", action="append", default=[], help="<when>:<move|remove|drop|nudge|block>:<obj>"
                    "[:<where>], see perturb.py; <when> = finished actions (joint steps with --lockstep) or a fact")
    ap.add_argument("--hold", type=float, default=0.0, help="with --viewer: seconds to pause after a perturbation")
    ap.add_argument("--disturb", action="append", default=[], help="disturbance during skills, see disturb.py "
                    "(slip|obj|dist, bounce|obj|v, miss|arm, drift|obj|v|t=..)")
    ap.add_argument("--max-steps", type=int, default=60, help="--lockstep: decision budget")
    ap.add_argument("--lockstep", action="store_true", help="old mode: both arms start and end each joint step "
                    "together (the faster arm waits)")
    ap.add_argument("--time-budget", type=float, default=400.0, help="independent arms: sim seconds before FAIL")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--linger", type=float, default=10.0)
    args = ap.parse_args()
    logging.getLogger().setLevel(logging.WARNING)

    net = load_net(args.run)
    env, problem = load_task(args.env)
    smap = map_for(env)
    robot = BimanualRobot(smap["env"], viewer=args.viewer)
    g = Grounding(robot, smap)
    install(robot, g, args.disturb)
    ex = SiloExecutor(g, track=not args.no_track)
    sym = Symbols(g, problem)
    slides = [Slide.parse(s) for s in args.slide]
    pert = Perturber(args.perturb, robot, g, sym, args.hold)
    try:
        if args.lockstep:
            run_lockstep(args, net, robot, g, ex, sym, slides, env, pert)
        else:
            run_async(args, net, robot, g, ex, sym, slides, pert)
    finally:
        robot.close()


if __name__ == "__main__":
    main()
