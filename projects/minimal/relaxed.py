"""Relaxed plan over the rules of rules.py (delete relaxation, FF-style), used as input features for the GNN.

Relaxation: actions only add facts. Every state variable becomes a set of values it may have:
    at[a] (nodes), hold[a] (objects / grasp points / None), loc[x] (regions / poses / None).
Starting from the current state, all actions whose relaxed preconditions hold are applied layer by layer until
every unmet goal fact is reached. The relaxed plan is then extracted backwards: each needed fact's first achiever,
and recursively the facts that achiever relied on.

Preconditions are the same as rules._pre, evaluated optimistically over the value sets ("there is a value that
makes it true"). Conditions that ask for something to be absent are turned into facts that actions achieve:
    nothing stacked on o   holds once every object that could be on o's top region also has another value
    hand empty             None in hold[a] (achieved by release, letgo, handover)
    region has space       enough of the objects now in r also have another value
so "remove the cup" is found as the achiever of "the item is clear". Checks that only forbid no-ops or depend on
conflicts between arms (already there, the other arm holds a grasp point on it, carried by itself) are dropped.

    relaxed_plan(T, s) -> Relaxed(plan, h, facts, nodes, reached)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import rules as R
from task import ARMS, Act, State, Task

INF = 10 ** 9


@dataclass
class Relaxed:
    plan: set = field(default_factory=set)        # Acts of the relaxed plan
    h: int = 0                                     # its length (number of actions)
    nodes: set = field(default_factory=set)        # nodes named by a needed fact or a plan action
    reached: bool = True                           # all unmet goal facts are reachable in the relaxation


def _memo(false):
    """Cache a derived predicate within one layer (the value sets do not change inside a layer). A call that is
    already in progress (a cycle through nested objects) counts as false."""
    def deco(fn):
        def wrap(self, *args, **kw):
            key = (fn.__name__,) + tuple(a for a in args if not isinstance(a, int)) + \
                tuple(sorted((k, v) for k, v in kw.items() if k != "d"))
            m = self.memo
            if key in m:
                v = m[key]
                return false() if v is _BUSY else v
            m[key] = _BUSY
            v = fn(self, *args, **kw)
            m[key] = v
            return v
        return wrap
    return deco


_BUSY = object()


class _RS:
    """Relaxed state: value sets, the layer each fact was reached at, and its achiever."""

    def __init__(self, T: Task, s: State):
        self.T = T
        self.vals = {}
        self.layer = {}
        for a in ARMS:
            self._add(("at", a, s.at[a]), 0)
            self._add(("hold", a, s.hold[a]), 0)
        for x, v in s.loc.items():
            self._add(("loc", x, v), 0)
        self.init_loc = dict(s.loc)
        self.memo = {}

    def _add(self, f, layer):
        self.vals.setdefault(f[:2], set()).add(f[2])
        self.layer[f] = layer

    def V(self, kind, x) -> set:
        return self.vals.get((kind, x), set())

    def lay(self, f) -> int:
        return self.layer.get(f, INF)

    # ---------------------------------------------------------------- derived predicates: support (list) or None
    def best(self, cands):
        cands = [c for c in cands if c is not None]
        return min(cands, key=lambda sup: max((self.lay(f) for f in sup), default=0)) if cands else None

    def elsewhere(self, y, q):
        """Earliest fact that puts y somewhere other than q (None: y may be in a hand)."""
        fs = [("loc", y, v) for v in self.V("loc", y) if v != q]
        return min(fs, key=self.lay) if fs else None

    @_memo(dict)
    def where(self, n, d=0) -> dict:
        T = self.T
        if n not in T.dynamic:
            return {n: []}
        if d > len(T.objects) + 2:
            return {}
        e, out = T.owner[n], {}

        def keep(w, sup):
            if w not in out or max(map(self.lay, sup), default=0) < max(map(self.lay, out[w]), default=0):
                out[w] = sup
        for r in self.V("loc", e):
            if r is not None:
                for w, sup in self.where(r, d + 1).items():
                    keep(w, sup + [("loc", e, r)])
        for a in ARMS:
            if e in self.V("hold", a):
                for v in self.V("at", a):
                    if v is not None:
                        for w, sup in self.where(v, d + 1).items():
                            keep(w, sup + [("hold", a, e), ("at", a, v)])
        return out

    @_memo(lambda: None)
    def reach(self, a, n):
        T = self.T
        if n not in T.dynamic:
            return [] if n in T.reach[a] else None
        tab = T.reach_on.get(n)
        return self.best(sup for w, sup in self.where(n).items()
                         if (a in tab[w] if tab is not None and w in tab else w in T.reach[a]))

    @_memo(lambda: None)
    def empty(self, r):
        T = self.T
        cap = T.regions[r].capacity
        if cap is None:
            return []
        inside = [y for y in T.movable if r in self.V("loc", y)]
        if sum(self.V("loc", y) == {r} for y in inside) >= cap:
            return None
        need = sum(self.init_loc.get(y) == r for y in T.movable) - cap + 1
        if need <= 0:
            return []
        alts = sorted((f for y in inside if self.init_loc.get(y) == r for f in [self.elsewhere(y, r)] if f),
                      key=self.lay)
        return alts[:need] if len(alts) >= need else None

    def clear(self, regions):
        """Nothing can be forced to stand in any of these regions."""
        sup = []
        for q in regions:
            for y in self.T.movable:
                if q in self.V("loc", y):
                    f = self.elsewhere(y, q)
                    if f is None:
                        return None
                    if self.init_loc.get(y) == q:
                        sup.append(f)
        return sup

    @_memo(lambda: None)
    def steady(self, e, exclude=None, d=0):
        T = self.T
        if T.objects[e].fixed:
            return []
        if d > len(T.objects):
            return None
        cands = []
        for a in ARMS:
            if a == exclude:
                continue
            for v in self.V("hold", a):
                if v == e or v in T.grasps_of[e]:
                    cands.append([("hold", a, v)])
        for r in self.V("loc", e):
            if r is not None and T.owner[r] is not None:
                sup = self.steady(T.owner[r], exclude, d + 1)
                cands.append(None if sup is None else sup + [("loc", e, r)])
        return self.best(cands)

    @_memo(lambda: None)
    def accessible(self, r, d=0):
        T = self.T
        reg, sup = T.regions[r], []
        for g in T.gated_by[r]:
            op = T.grasps[g].poses[1]
            if op not in self.V("loc", g):
                return None
            sup.append(("loc", g, op))
        if reg.role == "slot":
            for q in reg.after:
                fs = [("loc", y, q) for y in T.movable if q in self.V("loc", y)]
                if not fs:
                    return None
                sup.append(min(fs, key=self.lay))
        e = reg.owner
        if e is None or T.objects[e].fixed:
            return sup
        if reg.role == "slot":
            st = self.steady(e)
            if st is None:
                return None
            sup += st
        if d > len(T.objects):
            return None
        cands = []
        for r2 in self.V("loc", e):
            if r2 is None:
                if not T.objects[e].two_arm:
                    cands.append([("loc", e, None)])
            else:
                s2 = self.accessible(r2, d + 1)
                cands.append(None if s2 is None else s2 + [("loc", e, r2)])
        b = self.best(cands)
        return None if b is None else sup + b

    @_memo(lambda: None)
    def not_shut_in(self, e):
        T = self.T
        if T.objects[e].fixed:
            return []
        cands = []
        for r in self.V("loc", e):
            if r is None:
                cands.append([("loc", e, None)])
            else:
                s2 = self.accessible(r)
                cands.append(None if s2 is None else s2 + [("loc", e, r)])
        return self.best(cands)

    def hand_empty(self, a):
        return [("hold", a, None)] if None in self.V("hold", a) else None

    def held_objects(self, a):
        T = self.T
        return [v for v in self.V("hold", a) if v is not None and v in T.objects]

    # ---------------------------------------------------------------- relaxed actions: [(effects, support)]
    def options(self, x: Act) -> list:
        T, k, a = self.T, x.kind, x.arms[0]
        out = []

        def ok(*parts):
            if any(p is None for p in parts):
                return None
            return [f for p in parts for f in p]
        if k == "move":
            free = [("hold", a, v) for v in self.V("hold", a) if v not in T.grasps]
            sup = ok([min(free, key=self.lay)] if free else None, self.reach(a, x.target))
            if sup is not None:
                out.append(([("at", a, x.target)], sup))
        elif k == "grasp":
            he = self.hand_empty(a)
            if he is None:
                return out
            if x.obj in T.grasps:
                g = T.grasps[x.obj]
                at = [("at", a, x.obj)] if x.obj in self.V("at", a) else None
                if at is None and g.poses:
                    both = [p for p in self.V("loc", x.obj) if p in self.V("at", a)]
                    if both:
                        at = [("at", a, both[0]), ("loc", x.obj, both[0])]
                sup = ok(he, at, self.not_shut_in(g.owner))
                if sup is not None:
                    out.append(([("hold", a, x.obj)], sup))
            else:
                for r in self.V("loc", x.obj):
                    if r is None or r not in self.V("at", a):
                        continue
                    tops = [q for q in T.regions_of[x.obj] if T.regions[q].role == "top"] + list(T.dependents[r])
                    sup = ok(he, [("loc", x.obj, r), ("at", a, r)], self.accessible(r), self.clear(tops))
                    if sup is not None:
                        out.append(([("hold", a, x.obj), ("loc", x.obj, None)], sup))
        elif k in ("release", "insert"):
            r = x.target
            if r not in self.V("at", a):
                return out
            acc, emp = self.accessible(r), self.empty(r)
            if acc is None or emp is None:
                return out
            for h in self.held_objects(a):
                if T.fits(h, r):
                    out.append(([("loc", h, r), ("hold", a, None)], [("hold", a, h), ("at", a, r)] + acc + emp))
        elif k == "turn":
            g = T.grasps[x.obj]
            if x.obj not in self.V("hold", a):
                return out
            st = self.steady(g.owner, exclude=a) if g.joint == "screw" else []
            sup = ok([("hold", a, x.obj)], self.not_shut_in(g.owner), st, self.reach(a, x.target))
            if sup is not None:
                out.append(([("loc", x.obj, x.target), ("at", a, x.target)], sup))
        elif k == "letgo":
            for v in self.V("hold", a):
                if v in T.grasps:
                    e = T.grasps[v].owner
                    if not (T.objects[e].two_arm and self.V("loc", e) == {None}):
                        out.append(([("hold", a, None)], [("hold", a, v)]))
        elif k == "carry":
            c, r = x.obj, x.target
            grip = []
            for b in ARMS:
                gs = [("hold", b, v) for v in self.V("hold", b) if v in T.grasps_of[c]]
                if not gs:
                    return out
                grip.append(min(gs, key=self.lay))
            sup = ok(grip, self.reach(ARMS[0], r), self.reach(ARMS[1], r), self.accessible(r), self.empty(r))
            if sup is not None:
                out.append(([("loc", c, r)], sup))
        elif k == "handover":
            b, hpt = x.arms[1], x.target
            he = self.hand_empty(b)
            if he is None:
                return out
            for o in self.held_objects(a):
                out.append(([("hold", b, o), ("hold", a, None), ("at", a, hpt), ("at", b, hpt)],
                            [("hold", a, o)] + he))
        elif k == "push":
            o, r = x.obj, x.target
            he = self.hand_empty(a)
            if he is None:
                return out
            for f in self.V("loc", o):
                if f is None or (f, r) not in T.push_paths or f not in self.V("at", a):
                    continue
                sup = ok(he, [("loc", o, f), ("at", a, f)], self.accessible(f), self.reach(a, r),
                         self.accessible(r), self.empty(r))
                if sup is not None:
                    out.append(([("loc", o, r), ("at", a, r)], sup))
        return out


def relaxed_plan(T: Task, s: State, max_layers: int = 40) -> Relaxed:
    rs = _RS(T, s)
    goals = [("loc", x, r) for x, r in T.goal.items() if s.loc.get(x) != r]
    if not goals:
        return Relaxed(set(), 0, set(), True)
    ach = {}
    acts = R.actions(T)
    for layer in range(1, max_layers + 1):
        if all(f in rs.layer for f in goals):
            break
        new = {}
        rs.memo = {}
        for x in acts:
            for eff, sup in rs.options(x):
                for f in eff:
                    if f not in rs.layer and f not in new:
                        new[f] = (x, sup)
        if not new:
            break
        for f, xs in new.items():
            rs._add(f, layer)
            ach[f] = xs
    reached = all(f in rs.layer for f in goals)
    plan, seen, todo = set(), set(), [f for f in goals if f in rs.layer]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        if f in ach:
            x, sup = ach[f]
            plan.add(x)
            todo.extend(sup)
    nodes = set()
    for f in seen:
        if f in ach or f in goals:                       # facts that had to be achieved, not already true
            nodes.update(v for v in f[1:] if isinstance(v, str))
    for x in plan:
        nodes.update(v for v in (x.obj, x.target) if v is not None)
    nodes -= set(ARMS)
    return Relaxed(plan, len(plan), nodes, reached)
