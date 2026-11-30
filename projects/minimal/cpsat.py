"""CP-SAT teacher for the minimal graph model: the same rules as rules.py, as constraints over a horizon H.

State variables per time t (0..H):
    loc[x,t]     region of movable object x, or "-" (in a hand / lifted)
    open[g,t]    articulated grasp point g is at its open pose
    hold[a,t]    object or grasp point in hand a, or "-"
    at[a,t]      node hand a is at, or "-"
Derived per time (functions of the state, used by preconditions; they mirror the helpers of rules.py):
    W[d,t]       where(d): static node where movable container object d is        RH[d,t]   arm that carries d
    P[a,t]       where(at[a])                                                      depth     rules out "inside itself"
    reach[a,n,t] for nodes n on movable objects; acc[r,t]; empty / filled counts; SF, ST[b] (steady: stands in a
                 fixed object / is held by b, directly or through what it stands in)
Actions: x[k,t] for every grounded action k of rules.actions, t in 0..H-1; z[t]: the goal holds from t on.

Joint steps. rules.legal allows one action per arm if they are valid in both orders with the same result. Here:
every condition an action reads from the rest of the world must hold before the step (t) and after it (t+1); a
hand whose node is carried away may only move or stay (it is then at no node); an object is not moved while another
arm holds a grasp point on it. tests/test_teacher.py checks, state by state, that the joint steps and next states
of this encoding are exactly those of rules.legal.

Objective: fewest joint steps, then fewest arm actions (no durations). plan() returns a plan that is optimal in
both; first_steps() every first joint step of such a plan.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from ortools.sat.python import cp_model

import rules as R
from task import ARMS, Act, State, Task, other

NONE = "-"


def _v(x):
    return NONE if x is None else x


class Var:
    """An integer variable over a value list, with cached equality literals (False if not a value)."""

    def __init__(self, m: cp_model.CpModel, values: list, name: str):
        self.m, self.values = m, [_v(v) for v in values]
        self.idx = {v: i for i, v in enumerate(self.values)}
        self.var = m.NewIntVar(0, len(self.values) - 1, name)
        self.lits: dict = {}

    def eq(self, v):
        v = _v(v)
        if v not in self.idx:
            return False
        if len(self.values) == 1:
            return True
        if v not in self.lits:
            b = self.m.NewBoolVar(f"{self.var.Name()}={v}")
            self.m.Add(self.var == self.idx[v]).OnlyEnforceIf(b)
            self.m.Add(self.var != self.idx[v]).OnlyEnforceIf(b.Not())
            self.lits[v] = b
        return self.lits[v]

    def value(self, solver):
        v = self.values[solver.Value(self.var)]
        return None if v == NONE else v


@dataclass
class Result:
    plan: list[frozenset] | None
    stats: dict


class Encoding:
    def __init__(self, T: Task, H: int, need_goal: bool = True, idle0: str | None = None):
        """idle0: this arm has no action in the first step (it is busy; its running action is already applied)."""
        self.T, self.H, self.idle0 = T, H, idle0
        self.m = m = cp_model.CpModel()
        self.false = m.NewBoolVar("false")
        m.Add(self.false == 0)
        self.acts = R.actions(T)
        self.one_arm = [o for o, v in T.objects.items() if v.one_arm]
        self.dom = {x: T.domain(x) for x in T.movable}
        self.body = {n: T.owner[n] for n in T.dynamic}
        self._variable_regions()
        TT = range(H + 1)
        S = list(T.static) + [NONE]
        nm = lambda s, *k: f"{s}[{','.join(map(str, k))}]"
        self.loc = {x: [Var(m, self.dom[x], nm("loc", x, t)) for t in TT] for x in T.movable}
        self.opn = {g: [m.NewBoolVar(nm("open", g, t)) for t in TT] for g in T.articulated}
        self.hold = {a: [Var(m, [NONE] + self.one_arm + list(T.grasps), nm("hold", a, t)) for t in TT] for a in ARMS}
        self.at = {a: [Var(m, [NONE] + T.nodes, nm("at", a, t)) for t in TT] for a in ARMS}
        self.W = {d: [Var(m, S, nm("W", d, t)) for t in TT] for d in T.carriers}
        self.P = {a: [Var(m, S, nm("P", a, t)) for t in TT] for a in ARMS}
        self.RH = {d: [Var(m, list(ARMS) + [NONE], nm("RH", d, t)) for t in TT] for d in T.carriers}
        self.depth = {d: [m.NewIntVar(0, len(T.carriers), nm("depth", d, t)) for t in TT] for d in T.carriers}
        self.SF = {d: [m.NewBoolVar(nm("SF", d, t)) for t in TT] for d in T.carriers}
        self.ST = {(b, d): [m.NewBoolVar(nm("ST", b, d, t)) for t in TT] for b in ARMS for d in T.carriers}
        self.accv = {r: [m.NewBoolVar(nm("acc", r, t)) for t in TT] for r in self.var_regions}
        self.x = {(k, t): m.NewBoolVar(nm("x", self.acts[k], t)) for k in range(len(self.acts)) for t in range(H)}
        self.z = [m.NewBoolVar(f"z[{t}]") for t in TT]
        self.mv = {d: [m.NewBoolVar(nm("mv", d, t)) for t in range(H)] for d in T.carriers}
        self._cache: dict = {}
        self._init()
        for t in TT:
            self._state(t)
            self._goal(t, need_goal)
        for t in range(H):
            self._step(t)
        self.steps = sum(1 - self.z[t] for t in range(H))
        self.n_actions = sum(len(self.acts[k].arms) * lit for (k, t), lit in self.x.items())

    # ------------------------------------------------------------------------------------ literal helpers
    # A literal is a CP-SAT literal or a Python bool (a constant).
    @staticmethod
    def no(lit):
        return (not lit) if isinstance(lit, bool) else lit.Not()

    def all_of(self, lits):
        lits = [x for x in lits if x is not True]
        if any(x is False for x in lits):
            return False
        if not lits:
            return True
        if len(lits) == 1:
            return lits[0]
        b = self.m.NewBoolVar("")
        self.m.AddBoolAnd(lits).OnlyEnforceIf(b)
        self.m.AddBoolOr([x.Not() for x in lits]).OnlyEnforceIf(b.Not())
        return b

    def any_of(self, lits):
        return self.no(self.all_of([self.no(x) for x in lits]))

    def imply(self, cond: list, lits: list):
        """AND(cond) -> AND(lits)."""
        cond = [c for c in cond if c is not True]
        if any(c is False for c in cond):
            return
        for lit in lits:
            if lit is True:
                continue
            clause = [self.no(c) for c in cond] + ([] if lit is False else [lit])
            self.m.AddBoolOr(clause if clause else [self.false])

    def define(self, b, lit):
        """Boolean variable b <-> lit."""
        if isinstance(lit, bool):
            self.m.Add(b == int(lit))
        else:
            self.m.Add(b == lit)

    def add(self, expr, cond=()):
        """AND(cond) -> the linear constraint expr."""
        cond = [c for c in cond if c is not True]
        if any(c is False for c in cond):
            return
        ct = self.m.Add(expr)
        if cond:
            ct.OnlyEnforceIf(cond)

    def same(self, v1: Var, v2: Var, cond: list):
        """AND(cond) -> v1 and v2 have the same value (their value lists are identical)."""
        self.add(v1.var == v2.var, cond)

    def memo(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    # ------------------------------------------------------------------------------------ derived literals
    def _variable_regions(self):
        """Regions whose `accessible` is not constantly true."""
        T = self.T
        var = set()
        for r, reg in T.regions.items():
            e = reg.owner
            mov = e is not None and not T.objects[e].fixed
            if T.gated_by[r] or (reg.role == "slot" and (reg.after or mov)) \
                    or (mov and T.objects[e].two_arm and None in self.dom[e]):
                var.add(r)
        grew = True
        while grew:
            grew = False
            for r, reg in T.regions.items():
                e = reg.owner
                if r not in var and e is not None and not T.objects[e].fixed and var & set(self.dom[e]):
                    var.add(r)
                    grew = True
        self.var_regions = sorted(var)

    def acc(self, r, t):
        return self.accv[r][t] if r in self.accv else True

    def cnt(self, r, t) -> list:
        return self.memo(("cnt", r, t), lambda: [l for l in (self.loc[x][t].eq(r) for x in self.T.movable
                                                             if r in self.dom[x]) if l is not False])

    def emp(self, r, t):
        def make():
            cap, lits = self.T.regions[r].capacity, self.cnt(r, t)
            if cap is None or len(lits) < cap:
                return True
            if cap == 0:
                return False
            b = self.m.NewBoolVar("")
            self.m.Add(sum(lits) <= cap - 1).OnlyEnforceIf(b)
            self.m.Add(sum(lits) >= cap).OnlyEnforceIf(b.Not())
            return b
        return self.memo(("emp", r, t), make)

    def filled(self, r, t):
        return self.memo(("filled", r, t), lambda: self.any_of(self.cnt(r, t)))

    def clear(self, regs, t):
        """No object in any of these regions."""
        return self.memo(("clear", tuple(regs), t),
                         lambda: self.all_of([self.no(l) for q in regs for l in self.cnt(q, t)]))

    def holds_gp(self, a, t):
        return self.memo(("hgp", a, t), lambda: self.any_of([self.hold[a][t].eq(g) for g in self.T.grasps]))

    def reach(self, a, n, t):
        T = self.T
        if n not in T.dynamic:
            return n in T.reach[a]

        def make():
            e = self.body[n]
            tab = T.reach_on.get(n, {})
            ok = [w for w in T.static if (a in tab[w] if w in tab else w in T.reach[a])]
            b = other(a)
            return self.all_of([self.no(self.RH[e][t].eq(a)), self.no(self.all_of([self.RH[e][t].eq(b), self.on_other(b, t)])),
                                self.any_of([self.W[e][t].eq(w) for w in ok])])
        return self.memo(("reach", a, n, t), make)

    def on_other(self, a, t):
        """Hand a is at a node of an object the other arm carries."""
        return self.memo(("on_other", a, t), lambda: self.any_of(
            [self.all_of([self.at[a][t].eq(n), self.RH[self.body[n]][t].eq(other(a))]) for n in sorted(self.T.dynamic)]))

    def steady(self, e, t, exclude=None):
        """rules.steady: e is fixed, stands in a fixed object, or is held by an arm other than `exclude`."""
        if self.T.objects[e].fixed:
            return True
        return self.memo(("steady", e, t, exclude), lambda: self.any_of(
            [self.SF[e][t]] + [self.ST[b, e][t] for b in ARMS if b != exclude]))

    # ------------------------------------------------------------------------------------ constraints
    def _init(self):
        T, s, m = self.T, self.T.init, self.m
        for x in T.movable:
            m.Add(self.loc[x][0].var == self.loc[x][0].idx[_v(s.loc[x])])
        for g in T.articulated:
            m.Add(self.opn[g][0] == int(s.loc[g] == T.grasps[g].poses[1]))
        for a in ARMS:
            m.Add(self.hold[a][0].var == self.hold[a][0].idx[_v(s.hold[a])])
            m.Add(self.at[a][0].var == self.at[a][0].idx[_v(s.at[a])])

    def _state(self, t):
        """Invariants and the definitions of the derived variables at time t."""
        T, m = self.T, self.m
        loc, hold, at, W, RH = self.loc, self.hold, self.at, self.W, self.RH
        for r, reg in T.regions.items():
            if reg.capacity is not None and len(self.cnt(r, t)) > reg.capacity:
                m.Add(sum(self.cnt(r, t)) <= reg.capacity)
        for x in self.one_arm:                                   # in a hand <-> exactly one hand holds it
            m.Add(sum(hold[a][t].eq(x) for a in ARMS) == loc[x][t].eq(None))
        for g in T.grasps:
            m.Add(sum(hold[a][t].eq(g) for a in ARMS) <= 1)
        for a in ARMS:                                           # P = where(at)
            for n in [None] + T.nodes:
                c = at[a][t].eq(n)
                if n in T.dynamic:
                    self.same(self.P[a][t], W[self.body[n]][t], [c])
                    self.imply([c], [self.no(RH[self.body[n]][t].eq(a))])    # not at a node of what it carries
                else:
                    self.imply([c], [self.P[a][t].eq(n)])
        self.imply([self.on_other(ARMS[0], t)], [self.no(self.on_other(ARMS[1], t))])
        for d in T.carriers:
            one = T.objects[d].one_arm
            sf, st = [], {b: [hold[b][t].eq(d)] + [hold[b][t].eq(g) for g in T.grasps_of[d]] for b in ARMS}
            for r in self.dom[d]:
                c = loc[d][t].eq(r)
                if r is None:
                    if one:
                        for a in ARMS:
                            self.same(W[d][t], self.P[a][t], [hold[a][t].eq(d)])
                            self.imply([hold[a][t].eq(d)], [RH[d][t].eq(a)])
                    else:
                        self.imply([c], [W[d][t].eq(None), RH[d][t].eq(None)])
                    self.add(self.depth[d][t] == 0, [c])
                elif r in T.dynamic:
                    e = self.body[r]
                    self.same(W[d][t], W[e][t], [c])
                    self.same(RH[d][t], RH[e][t], [c])
                    self.add(self.depth[d][t] == self.depth[e][t] + 1, [c])
                    sf.append(self.all_of([c, self.SF[e][t]]))
                    for b in ARMS:
                        st[b].append(self.all_of([c, self.ST[b, e][t]]))
                else:
                    self.imply([c], [W[d][t].eq(r), RH[d][t].eq(None)])
                    self.add(self.depth[d][t] == 0, [c])
                    if T.owner[r] is not None:               # a region of a fixed object
                        sf.append(c)
            self.define(self.SF[d][t], self.any_of(sf))
            for b in ARMS:
                self.define(self.ST[b, d][t], self.any_of(st[b]))
        for r in self.var_regions:                               # rules.accessible
            reg = T.regions[r]
            conds = [self.opn[g][t] for g in T.gated_by[r]]
            if reg.role == "slot":
                conds += [self.filled(q, t) for q in reg.after]
            e = reg.owner
            if e is not None and not T.objects[e].fixed:
                if T.objects[e].two_arm:
                    conds.append(self.no(loc[e][t].eq(None)))
                if reg.role == "slot":
                    conds.append(self.steady(e, t))
                conds += [self.any_of([self.no(loc[e][t].eq(r2)), self.acc(r2, t)])
                          for r2 in self.dom[e] if r2 in self.accv]
            self.define(self.accv[r][t], self.all_of(conds))

    def _goal(self, t, need_goal):
        T = self.T
        lits = []
        for x, r in T.goal.items():
            if x in T.grasps:
                lits.append(self.opn[x][t] if r == T.grasps[x].poses[1] else self.opn[x][t].Not())
            else:
                lits.append(self.loc[x][t].eq(r))
        self.imply([self.z[t]], lits)
        if not need_goal:
            self.m.Add(self.z[t] == 0)
        elif t < self.H:
            self.m.AddImplication(self.z[t], self.z[t + 1])
        else:
            self.m.Add(self.z[t] == 1)

    def _step(self, t):
        T, m, u = self.T, self.m, t + 1
        loc, hold, at, opn = self.loc, self.hold, self.at, self.opn
        X = {k: self.x[k, t] for k in range(len(self.acts))}
        for k in X:
            m.AddImplication(self.z[t], X[k].Not())              # nothing happens once the goal holds
        for d in T.carriers:                                      # mv: where(d) changes in this step
            self.add(self.W[d][t].var == self.W[d][u].var, [self.mv[d][t].Not()])
            self.add(self.W[d][t].var != self.W[d][u].var, [self.mv[d][t]])
        carry = self.any_of([X[k] for k, x in enumerate(self.acts) if x.kind == "carry"])
        # a hand at a node of an object that is carried away (not by a two-arm carry it takes part in)
        stale = {a: self.all_of([self.no(carry), self.any_of(
            [self.all_of([at[a][t].eq(n), self.mv[self.body[n]][t]]) for n in sorted(T.dynamic)])]) for a in ARMS}
        for b in ARMS:                                            # no object moves while b holds a grasp point on it
            for g in T.grasps:
                if g in T.dynamic:
                    self.imply([hold[b][t].eq(g), self.mv[self.body[g]][t]], [carry])

        ch_loc = {x: [] for x in T.movable}
        ch_hold = {a: [] for a in ARMS}
        ch_at = {a: [] for a in ARMS}
        ch_open = {g: [] for g in T.articulated}
        uses = {a: [] for a in ARMS}
        both = lambda f: [f(t), f(u)]                             # a condition that must hold before and after

        for k, x in enumerate(self.acts):
            lit = X[k]
            for a in x.arms:
                uses[a].append(lit)
            a = x.arms[0]
            if x.kind == "move":
                n = x.target
                self.imply([lit], [self.no(self.holds_gp(a, t)), self.no(at[a][t].eq(n)), at[a][u].eq(n)])
                if n in T.dynamic:
                    self.imply([lit], both(lambda q: self.reach(a, n, q)) + [self.mv[self.body[n]][t].Not()])
                ch_at[a].append(lit)
            elif x.kind == "grasp" and x.obj in T.grasps:
                g, gp = x.obj, T.grasps[x.obj]
                here = [at[a][t].eq(g)]
                if gp.poses:
                    here += [self.all_of([at[a][t].eq(gp.poses[0]), opn[g][t].Not()]),
                             self.all_of([at[a][t].eq(gp.poses[1]), opn[g][t]])]
                self.imply([lit], [hold[a][t].eq(None), hold[a][u].eq(g), self.no(hold[other(a)][t].eq(g)),
                                   self.any_of(here), self.no(stale[a])])
                self._not_shut_in(lit, gp.owner, t)
                ch_hold[a].append(lit)
            elif x.kind == "grasp":
                o = x.obj
                tops = [q for q in T.regions_of[o] if T.regions[q].role == "top"]
                self.imply([lit], [hold[a][t].eq(None), hold[a][u].eq(o), self.no(loc[o][t].eq(None)),
                                   loc[o][u].eq(None), self.no(stale[a])] + both(lambda q: self.clear(tops, q)))
                for r in self.dom[o]:
                    if r is not None:
                        self.imply([lit, loc[o][t].eq(r)], [at[a][t].eq(r)] + both(lambda q: self.acc(r, q))
                                   + both(lambda q: self.clear(T.dependents[r], q)))
                ch_hold[a].append(lit)
                ch_loc[o].append(lit)
            elif x.kind in ("release", "insert"):
                r = x.target
                objs = [o for o in self.one_arm if T.fits(o, r)]
                self.imply([lit], [self.any_of([hold[a][t].eq(o) for o in objs]), hold[a][u].eq(None),
                                   at[a][t].eq(r), self.no(stale[a]), self.emp(r, t)] + both(lambda q: self.acc(r, q)))
                for o in objs:
                    g = self.all_of([lit, hold[a][t].eq(o)])
                    self.imply([g], [loc[o][u].eq(r)])
                    ch_loc[o].append(g)
                ch_hold[a].append(lit)
            elif x.kind == "turn":
                g, p, gp = x.obj, x.target, T.grasps[x.obj]
                want = p == gp.poses[1]
                self.imply([lit], [hold[a][t].eq(g), self.no(opn[g][t]) if want else opn[g][t],
                                   opn[g][u] if want else self.no(opn[g][u]), at[a][u].eq(p)]
                           + both(lambda q: self.reach(a, p, q)))
                if gp.joint == "screw":
                    self.imply([lit], both(lambda q: self.steady(gp.owner, q, exclude=a)))
                self._not_shut_in(lit, gp.owner, t)
                ch_at[a].append(lit)
                ch_open[g].append(lit)
            elif x.kind == "letgo":
                self.imply([lit], [self.holds_gp(a, t), hold[a][u].eq(None)])
                for g, gp in T.grasps.items():
                    e = gp.owner
                    if T.objects[e].two_arm and None in self.dom[e]:
                        self.imply([lit, hold[a][t].eq(g)], both(lambda q: self.no(loc[e][q].eq(None))))
                ch_hold[a].append(lit)
            elif x.kind == "carry":
                c, r = x.obj, x.target
                for b in ARMS:
                    self.imply([lit], [self.any_of([hold[b][t].eq(g) for g in T.grasps_of[c]]), self.reach(b, r, t)])
                self.imply([lit], [self.no(loc[c][t].eq(r)), loc[c][u].eq(r), self.acc(r, t), self.emp(r, t)])
                ch_loc[c].append(lit)
            elif x.kind == "handover":
                b, h = x.arms[1], x.target
                self.imply([lit], [self.any_of([hold[a][t].eq(o) for o in self.one_arm]), hold[b][t].eq(None),
                                   hold[a][u].eq(None), at[a][u].eq(h), at[b][u].eq(h)])
                for o in self.one_arm:
                    self.imply([lit, hold[a][t].eq(o)], [hold[b][u].eq(o)])
                for c in (a, b):
                    ch_hold[c].append(lit)
                    ch_at[c].append(lit)
            elif x.kind == "push":
                o, r = x.obj, x.target
                froms = [f for f, to in T.push_paths if to == r and f in self.dom[o]]
                self.imply([lit], [hold[a][t].eq(None), self.any_of([loc[o][t].eq(f) for f in froms]),
                                   loc[o][u].eq(r), at[a][u].eq(r), self.no(stale[a]), self.emp(r, t)]
                           + both(lambda q: self.acc(r, q))
                           + [self.no(hold[b][t].eq(g)) for b in ARMS for g in T.grasps_of[o]])
                for f in froms:
                    self.imply([lit, loc[o][t].eq(f)], [at[a][t].eq(f)] + both(lambda q: self.acc(f, q)))
                if r in T.dynamic:
                    self.imply([lit], both(lambda q: self.reach(a, r, q)) + [self.mv[self.body[r]][t].Not()])
                ch_loc[o].append(lit)
                ch_at[a].append(lit)

        for a in ARMS:
            m.Add(sum(uses[a]) <= (0 if t == 0 and a == self.idle0 else 1))
            self.add(hold[a][u].var == hold[a][t].var, [c.Not() for c in ch_hold[a]])
            own = [c.Not() for c in ch_at[a]]
            self.add(at[a][u].var == at[a][t].var, own + [self.no(stale[a])])
            self.imply([stale[a]] + own, [at[a][u].eq(None)])
        for o, chs in ch_loc.items():
            chs = [c for c in chs if c is not False]
            self.add(loc[o][u].var == loc[o][t].var, [c.Not() for c in chs])
            if len(chs) > 1:
                m.Add(sum(chs) <= 1)
        for g, chs in ch_open.items():
            self.add(opn[g][u] == opn[g][t], [c.Not() for c in chs])

    def _not_shut_in(self, lit, e, t):
        """lit -> movable object e does not stand in an inaccessible region, before and after the step."""
        if not self.T.objects[e].fixed:
            for r2 in self.dom[e]:
                if r2 in self.accv:
                    for q in (t, t + 1):
                        self.imply([lit, self.loc[e][q].eq(r2)], [self.acc(r2, q)])

    # ------------------------------------------------------------------------------------ decode
    def step_acts(self, solver, t: int) -> list[Act]:
        return [self.acts[k] for k in range(len(self.acts)) if solver.Value(self.x[k, t])]

    def state(self, solver, t: int) -> State:
        T = self.T
        loc = {x: self.loc[x][t].value(solver) for x in T.movable}
        loc.update({g: T.grasps[g].poses[int(solver.Value(self.opn[g][t]))] for g in T.articulated})
        return State({a: self.at[a][t].value(solver) for a in ARMS},
                     {a: self.hold[a][t].value(solver) for a in ARMS}, loc)

    def hint(self, solver):
        self.m.ClearHints()
        for v in [*self.x.values(), *self.z]:
            self.m.AddHint(v, solver.Value(v))


def _solver(time_limit: float, workers: int) -> cp_model.CpSolver:
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = max(0.01, time_limit)
    s.parameters.num_workers = workers
    s.parameters.linearization_level = 0          # a pure Boolean model: no LP relaxation (about 2x faster here)
    return s


def replay(T: Task, acts_per_step: list[list[Act]]) -> list[frozenset]:
    """The plan as joint steps of rules.py (hold labels added). Raises if a step is not legal there."""
    s, plan = T.init, []
    for acts in acts_per_step:
        step = R.complete(s, acts)
        real = [x for x in step if x.kind != "hold"]
        for first in (real, real[::-1]):                 # valid in both orders
            q = s
            for x in first:
                why = R.check(T, q, x)
                if why:
                    raise ValueError(f"{T.name}: step {len(plan)} {sorted(map(str, step))}: {x}: {why}")
                q = R.apply(T, q, x)
        plan.append(step)
        s = R.apply_step(T, s, step)
    return plan


def plan(T: Task, budget: float = 120.0, workers: int = 1, H0: int = 12, H_step: int = 8, H_max: int = 68,
         verbose: bool = False, idle0: str | None = None) -> Result:
    """A plan with the fewest joint steps and, among those, the fewest arm actions. idle0: an arm that must do
    nothing in the first step (the first step may then be empty: the other arm waits)."""
    t0 = time.perf_counter()
    left = lambda: budget - (time.perf_counter() - t0)
    stats = {"workers": workers, "horizons": [], "actions": len(R.actions(T))}
    log = (lambda msg: print(f"  {msg}  ({time.perf_counter() - t0:.2f} s)", flush=True)) if verbose else (lambda m: 0)
    bad = R.validate(T, T.init)
    if bad:
        return Result(None, {**stats, "reason": "invalid state: " + "; ".join(bad)})
    if R.goal_holds(T, T.init):
        return Result([], {**stats, "T_star": 0, "T_star_proved": True, "n_actions": 0, "proved": True,
                           "time": time.perf_counter() - t0})
    H, enc, solver = H0, None, None
    while H <= H_max and left() > 0:
        tb = time.perf_counter()
        enc = Encoding(T, H, idle0=idle0)
        build = time.perf_counter() - tb
        solver = _solver(left(), workers)
        enc.m.Minimize(enc.steps)
        st = solver.Solve(enc.m)
        name = solver.StatusName(st)
        stats["horizons"].append({"H": H, "status": name, "build_s": round(build, 3),
                                  "solve_s": round(solver.WallTime(), 3)})
        log(f"H={H}: {name}")
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break
        if st == cp_model.INFEASIBLE:
            H += H_step
            continue
        return Result(None, {**stats, "reason": "time out before a first plan", "time": time.perf_counter() - t0})
    else:
        return Result(None, {**stats, "reason": "no plan within H_max or time out", "time": time.perf_counter() - t0})

    Ts = int(round(solver.ObjectiveValue()))
    stats.update(T_star=Ts, T_star_proved=st == cp_model.OPTIMAL, time_T_star=time.perf_counter() - t0,
                 model_vars=len(enc.m.Proto().variables), model_constraints=len(enc.m.Proto().constraints))
    best = [enc.step_acts(solver, t) for t in range(Ts)]
    proved = stats["T_star_proved"]
    enc.m.Add(enc.steps == Ts)
    if left() > 0:
        enc.hint(solver)
        enc.m.Minimize(enc.n_actions)
        s2 = _solver(left(), workers)
        st2 = s2.Solve(enc.m)
        if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            best = [enc.step_acts(s2, t) for t in range(Ts)]
            proved = proved and st2 == cp_model.OPTIMAL
            log(f"actions {int(round(s2.ObjectiveValue()))} ({s2.StatusName(st2)})")
        else:
            proved = False
    else:
        proved = False
    steps = replay(T, best)
    stats.update(n_actions=plan_cost(steps)["actions"], proved=proved, time=time.perf_counter() - t0)
    return Result(steps, stats)


def plan_cost(plan: list[frozenset]) -> dict:
    return {"steps": len(plan), "actions": sum(len(x.arms) for s in plan for x in s if x.kind != "hold")}


def first_steps(T: Task, steps: int, n_actions: int | None = None, k: int = 8, budget: float = 10.0,
                workers: int = 1, idle0: str | None = None) -> tuple[list[frozenset], bool]:
    """Every first joint step of a plan from T.init with exactly `steps` steps (and `n_actions` arm actions), up to
    k of them. With the optimal values these are all the optimal first steps. Returns (steps, complete)."""
    t0 = time.perf_counter()
    enc = Encoding(T, steps, idle0=idle0)
    enc.m.Add(enc.steps == steps)
    if n_actions is not None:
        enc.m.Add(enc.n_actions == n_actions)
    n = len(enc.acts)
    x0 = [enc.x[j, 0] for j in range(n)]
    found = []
    while len(found) < k:
        left = budget - (time.perf_counter() - t0)
        if left <= 0:
            return found, False
        solver = _solver(left, workers)
        st = solver.Solve(enc.m)
        if st == cp_model.INFEASIBLE:
            return found, True
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return found, False
        on = [j for j in range(n) if solver.Value(x0[j])]
        found.append(R.complete(T.init, [enc.acts[j] for j in on]))
        enc.m.AddBoolOr([x0[j].Not() for j in on] + [x0[j] for j in range(n) if j not in on])
    return found, False


def one_step(T: Task, limit: int = 5000) -> dict:
    """Every joint step this encoding allows in T.init, with the state it leads to (for the agreement test)."""
    enc = Encoding(T, 1, need_goal=False)
    n = len(enc.acts)
    x0 = [enc.x[j, 0] for j in range(n)]
    out = {}
    while len(out) < limit:
        solver = _solver(30, 1)
        st = solver.Solve(enc.m)
        if st == cp_model.INFEASIBLE:
            break
        assert st in (cp_model.OPTIMAL, cp_model.FEASIBLE), solver.StatusName(st)
        on = [j for j in range(n) if solver.Value(x0[j])]
        if on:
            out[R.complete(T.init, [enc.acts[j] for j in on])] = enc.state(solver, 1)
        enc.m.AddBoolOr([x0[j].Not() for j in on] + [x0[j] for j in range(n) if j not in on])
    return out
