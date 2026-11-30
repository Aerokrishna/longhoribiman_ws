"""CP-SAT planner on the minimal silo model (multi-valued state, lifted actions), lockstep joint steps.

Variables for a horizon H (times 0..H, steps 0..H-1):
    loc[o,t], hold[a,t], ee[a,t]   integer variables over their value lists (one per object / arm, not one Boolean
                                   per (predicate, arguments)); q[d,t] a Boolean (open)
    x[k,t]                         one Boolean per lifted action k (model.Act) per step
    z[t]                           the goal holds from time t on
Constraints: the preconditions and effects of model.check_act / apply_act; one frame equality per variable ("keeps
its value unless an action at t changes it"); one action per arm per step (a coupled silo takes both); objects
changed by one action at a time, and no access to a place whose owner moves in the same step; place capacity; an
item is held iff exactly one hand holds it; a two-handed object is in the air only while both hands hold it.

Objectives, lexicographic like smt_planner's "steps": fewest steps T* (= H - sum z), then least lockstep duration
(sum over steps of the longest action), then least energy (sum of action costs). Each is one CP-SAT solve with the
previous optimum fixed and the previous solution as a hint. If no plan fits in H, H grows.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from ortools.sat.python import cp_model

from model import Act, Model, State, actions

NONE = "-"


class Var:
    """An integer variable over a value list, with cached equality literals."""

    def __init__(self, m: cp_model.CpModel, values: list, name: str, false):
        self.m, self.values, self.false = m, list(values), false
        self.idx = {v: i for i, v in enumerate(self.values)}
        self.var = m.NewIntVar(0, len(self.values) - 1, name)
        self.lits: dict = {}

    def eq(self, v):
        """Literal for var == v (constant false if v is not a value)."""
        if v not in self.idx:
            return self.false
        if v not in self.lits:
            b = self.m.NewBoolVar(f"{self.var.Name()}={v}")
            self.m.Add(self.var == self.idx[v]).OnlyEnforceIf(b)
            self.m.Add(self.var != self.idx[v]).OnlyEnforceIf(b.Not())
            self.lits[v] = b
        return self.lits[v]

    def value(self, solver) -> object:
        return self.values[solver.Value(self.var)]


@dataclass
class Result:
    plan: list[list[Act]] | None
    stats: dict


class Encoding:
    def __init__(self, M: Model, H: int):
        self.M, self.H = M, H
        m = self.m = cp_model.CpModel()
        self.false = m.NewBoolVar("false")
        m.Add(self.false == 0)
        F = self.false
        self.acts = actions(M)
        bodies = list(M.bimanual) + list(M.articulated)
        self.bodies = bodies
        T = range(H + 1)
        self.loc = {o: [Var(m, M.loc_domain(o), f"loc[{o},{t}]", F) for t in T] for o in M.movable}
        self.hold = {a: [Var(m, [NONE] + M.items + bodies, f"hold[{a},{t}]", F) for t in T] for a in M.arms}
        self.ee = {a: [Var(m, sorted(M.reach[a] | {M.init.ee[a]}), f"ee[{a},{t}]", F) for t in T] for a in M.arms}
        self.q = {d: [m.NewBoolVar(f"open[{d},{t}]") for t in T] for d in M.articulated}
        self.x = {(k, t): m.NewBoolVar(f"x[{self.acts[k]},{t}]") for k in range(len(self.acts)) for t in range(H)}
        self.z = [m.NewBoolVar(f"z[{t}]") for t in T]
        self._init()
        for t in T:
            self._invariants(t)
            self._goal(t)
        for t in range(H):
            self._step(t)
        self.steps = sum(1 - self.z[t] for t in range(H))
        self.dur = [m.NewIntVar(0, max(a.cost(M) for a in self.acts), f"dur[{t}]") for t in range(H)]
        for (k, t), lit in self.x.items():
            m.Add(self.dur[t] >= self.acts[k].cost(M)).OnlyEnforceIf(lit)
        self.duration = sum(self.dur)
        self.energy = sum(self.acts[k].cost(M) * lit for (k, t), lit in self.x.items())

    # -------------------------------------------------------------------------------------------- helpers
    def held(self, a, t, o):
        return self.hold[a][t].eq(o)

    def implies(self, cond: list, lits: list):
        """AND(cond) -> AND(lits)."""
        for lit in lits:
            self.m.AddImplication(cond[0], lit) if len(cond) == 1 else self.m.AddBoolOr([lit]).OnlyEnforceIf(cond)

    def any_of(self, cond: list, lits: list):
        """AND(cond) -> OR(lits)."""
        self.m.AddBoolOr(lits if lits else [self.false]).OnlyEnforceIf(cond)

    def access(self, a, t, p, cond):
        """AND(cond) -> arm a can reach into place p at time t (model.accessible)."""
        M, pl = self.M, self.M.places[p]
        if pl.kind == "container":
            c = pl.owner
            for r in M.loc_domain(c):
                if r in M.reach[a]:
                    self.implies(cond + [self.loc[c][t].eq(r)], [self.ee[a][t].eq(r)])
                else:
                    self.implies(cond, [self.loc[c][t].eq(r).Not()])
            return
        if pl.kind == "tray":                     # at the openings of the spot the tray stands at, not lifted
            lo = self.loc[pl.owner][t]
            spots = M.bimanual[pl.owner]
            self.any_of(cond, [lo.eq(x) for x in spots])
            for x, sp in spots.items():
                self.any_of(cond + [lo.eq(x)], [self.ee[a][t].eq(n) for n in sp.access if n in M.reach[a]])
            return
        self.any_of(cond, [self.ee[a][t].eq(n) for n in pl.access if n in M.reach[a]])
        if pl.kind == "drawer":
            self.implies(cond, [self.q[pl.owner][t]])

    # -------------------------------------------------------------------------------------------- constraints
    def _init(self):
        M, s = self.M, self.M.init
        m = self.m
        for o in M.movable:
            m.Add(self.loc[o][0].var == self.loc[o][0].idx[s.loc[o]])
        for a in M.arms:
            m.Add(self.hold[a][0].var == self.hold[a][0].idx[s.hold[a] or NONE])
            m.Add(self.ee[a][0].var == self.ee[a][0].idx[s.ee[a]])
        for d in M.articulated:
            m.Add(self.q[d][0] == (s.q[d] == "open"))

    def _invariants(self, t):
        M, m = self.M, self.m
        for p, pl in M.places.items():
            if pl.capacity is not None:
                m.Add(sum(self.loc[o][t].eq(p) for o in M.movable if p in M.loc_domain(o)) <= pl.capacity)
        for o in M.items:
            m.Add(self.loc[o][t].eq("hand") == sum(self.held(a, t, o) for a in M.arms))
        for d in M.articulated:
            m.Add(sum(self.held(a, t, d) for a in M.arms) <= 1)
        for b, spots in M.bimanual.items():       # in the air only while both hands hold it
            for x in spots:
                self.implies([self.loc[b][t].eq(f"up@{x}")], [self.held(a, t, b) for a in M.arms])

    def _goal(self, t):
        M = self.M
        lits = [self.loc[o][t].eq(v) for o, v in M.goal_loc.items()]
        lits += [self.q[d][t] if v == "open" else self.q[d][t].Not() for d, v in M.goal_q.items()]
        self.implies([self.z[t]], lits)
        if t < self.H:
            self.m.AddImplication(self.z[t], self.z[t + 1])
        else:
            self.m.Add(self.z[t] == 1)

    def _step(self, t):
        M, m = self.M, self.m
        X = {k: self.x[k, t] for k in range(len(self.acts))}
        for k in X:
            m.AddImplication(self.z[t], X[k].Not())       # nothing happens once the goal holds
        u = t + 1
        ch_loc = {o: [] for o in M.movable}
        ch_hold = {a: [] for a in M.arms}
        ch_ee = {a: [] for a in M.arms}
        ch_q = {d: [] for d in M.articulated}
        uses = {a: [] for a in M.arms}
        accessors = {}                                    # owner -> literals of actions reaching into its place
        rel_any = {a: [] for a in M.arms}

        for k, x in enumerate(self.acts):
            lit = X[k]
            for a in x.arms:
                uses[a].append(lit)
            a = x.arms[0]
            hold, ee = self.hold[a], self.ee[a]
            if x.kind == "move":
                self.implies([lit], [hold[t].eq(b).Not() for b in self.bodies])
                self.implies([lit], [ee[t].eq(x.target).Not(), ee[u].eq(x.target)])
                ch_ee[a].append(lit)
            elif x.kind == "joint":
                art = M.articulated[x.obj]
                want = x.target == "open"
                q = self.q[x.obj]
                self.implies([lit], [hold[t].eq(x.obj), q[t] if not want else q[t].Not(),
                                     q[u] if want else q[u].Not(),
                                     ee[u].eq(art.open_node if want else art.handle)])
                ch_q[x.obj].append(lit)
                ch_ee[a].append(lit)
            elif x.kind == "grasp":
                o = x.obj
                self.implies([lit], [hold[t].eq(NONE), hold[u].eq(o)])
                ch_hold[a].append(lit)
                if o in M.items:
                    self.implies([lit], [self.loc[o][t].eq("hand").Not(), self.loc[o][u].eq("hand")])
                    ch_loc[o].append(lit)
                    for p in M.loc_domain(o):
                        if p == "hand":
                            continue
                        at_p = self.loc[o][t].eq(p)
                        if not M.places[p].retrievable:
                            m.AddImplication(lit, at_p.Not())
                            continue
                        self.access(a, t, p, [lit, at_p])
                        owner = M.places[p].owner
                        if owner is not None:
                            g = m.NewBoolVar("")
                            m.AddBoolAnd([lit, at_p]).OnlyEnforceIf(g)
                            m.AddBoolOr([lit.Not(), at_p.Not()]).OnlyEnforceIf(g.Not())
                            accessors.setdefault(owner, []).append(g)
                elif o in M.bimanual:                 # at this arm's handle of the spot it stands at
                    lo = self.loc[o][t]
                    self.any_of([lit], [lo.eq(x) for x in M.bimanual[o]])
                    for x, sp in M.bimanual[o].items():
                        n = sp.handles.get(a)
                        self.implies([lit, lo.eq(x)], [ee[t].eq(n) if n in M.reach[a] else self.false])
                else:
                    self.implies([lit], [ee[t].eq(M.articulated[o].handle)])
            elif x.kind == "release":
                p, pl = x.target, M.places[x.target]
                self.any_of([lit], [hold[t].eq(o) for o in M.items if p in M.loc_domain(o)])
                self.implies([lit], [hold[u].eq(NONE)])
                self.access(a, t, p, [lit])
                if pl.capacity is not None:
                    m.Add(sum(self.loc[o][t].eq(p) for o in M.movable if p in M.loc_domain(o))
                          <= pl.capacity - 1).OnlyEnforceIf(lit)
                for o in M.items:
                    if p in M.loc_domain(o):
                        self.implies([lit, hold[t].eq(o)], [self.loc[o][u].eq(p)])
                ch_hold[a].append(lit)
                rel_any[a].append(lit)
                if pl.owner is not None:
                    accessors.setdefault(pl.owner, []).append(lit)
            elif x.kind == "letgo":
                self.any_of([lit], [hold[t].eq(b) for b in self.bodies])
                self.implies([lit], [hold[u].eq(NONE)])
                ch_hold[a].append(lit)
                for d, art in M.articulated.items():
                    if art.spring:
                        g = m.NewBoolVar("")
                        m.AddBoolAnd([lit, hold[t].eq(d)]).OnlyEnforceIf(g)
                        m.AddBoolOr([lit.Not(), hold[t].eq(d).Not()]).OnlyEnforceIf(g.Not())
                        m.AddImplication(g, self.q[d][u].Not())
                        ch_q[d].append(g)
            elif x.kind == "carry":
                lo = self.loc[x.obj]
                spots = M.bimanual[x.obj]
                self.implies([lit], [self.held(b, t, x.obj) for b in M.arms])
                if x.target == "up":                  # lift where it stands
                    self.any_of([lit], [lo[t].eq(y) for y in spots])
                    for y in spots:
                        self.implies([lit, lo[t].eq(y)], [lo[u].eq(f"up@{y}")])
                else:                                 # carry to a spot (or lower onto it): the hands come along
                    self.implies([lit], [lo[t].eq(x.target).Not(), lo[u].eq(x.target)])
                    for b, n in spots[x.target].handles.items():
                        self.implies([lit], [self.ee[b][u].eq(n)])
                        ch_ee[b].append(lit)
                ch_loc[x.obj].append(lit)
            elif x.kind == "handover":
                r = M.other(a)
                self.any_of([lit], [hold[t].eq(o) for o in M.items])
                self.implies([lit], [self.hold[r][t].eq(NONE), ee[t].eq(x.target), self.ee[r][t].eq(x.target),
                                     hold[u].eq(NONE)])
                for o in M.items:
                    self.implies([lit, hold[t].eq(o)], [self.hold[r][u].eq(o)])
                ch_hold[a].append(lit)
                ch_hold[r].append(lit)
            elif x.kind == "push":
                o, to = x.obj, x.target
                froms = [f for f, g in M.push_paths if g == to and f in M.loc_domain(o) and f in M.reach[a]]
                self.implies([lit], [hold[t].eq(NONE), self.loc[o][u].eq(to), ee[u].eq(to)])
                self.any_of([lit], [self.loc[o][t].eq(f) for f in froms])
                for f in froms:
                    self.implies([lit, self.loc[o][t].eq(f)], [ee[t].eq(f)])
                m.Add(sum(self.loc[y][t].eq(to) for y in M.movable if to in M.loc_domain(y)) == 0).OnlyEnforceIf(lit)
                ch_loc[o].append(lit)
                ch_ee[a].append(lit)

        # objects changed by an item release: release by a  AND  a holds o
        for a in M.arms:
            if not rel_any[a]:
                continue
            ra = m.NewBoolVar("")
            m.Add(sum(rel_any[a]) == ra)
            for o in M.items:
                g = m.NewBoolVar("")
                m.AddBoolAnd([ra, self.held(a, t, o)]).OnlyEnforceIf(g)
                m.AddBoolOr([ra.Not(), self.held(a, t, o).Not()]).OnlyEnforceIf(g.Not())
                ch_loc[o].append(g)

        for a in M.arms:
            m.Add(sum(uses[a]) <= 1)
        # frame: a variable keeps its value unless one of its changers runs
        for o, chs in ch_loc.items():
            m.Add(self.loc[o][u].var == self.loc[o][t].var).OnlyEnforceIf([c.Not() for c in chs])
            m.Add(sum(chs) <= 1)
        for a in M.arms:
            m.Add(self.hold[a][u].var == self.hold[a][t].var).OnlyEnforceIf([c.Not() for c in ch_hold[a]])
            m.Add(self.ee[a][u].var == self.ee[a][t].var).OnlyEnforceIf([c.Not() for c in ch_ee[a]])
        for d, chs in ch_q.items():
            m.Add(self.q[d][u] == self.q[d][t]).OnlyEnforceIf([c.Not() for c in chs])
            m.Add(sum(chs) <= 1)
        # no access to a place whose owner moves (tray carried, container pushed) or changes (drawer) in this step
        for owner, accs in accessors.items():
            movers = ch_loc.get(owner, []) + ch_q.get(owner, [])
            for acc in accs:
                for mv in movers:
                    m.AddBoolOr([acc.Not(), mv.Not()])

    # -------------------------------------------------------------------------------------------- decode
    def decode(self, solver, T: int) -> list[list[Act]]:
        return [[self.acts[k] for k in range(len(self.acts)) if solver.Value(self.x[k, t])] for t in range(T)]

    def hint(self, solver):
        self.m.ClearHints()
        for v in [*self.x.values(), *self.z]:
            self.m.AddHint(v, solver.Value(v))


def _solver(time_limit: float, workers: int) -> cp_model.CpSolver:
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = max(0.01, time_limit)
    s.parameters.num_workers = workers
    return s


def plan(M: Model, budget: float = 120.0, workers: int = 1, H0: int = 24, H_step: int = 16, H_max: int = 72,
         verbose: bool = False) -> Result:
    t0 = time.perf_counter()
    deadline = t0 + budget
    left = lambda: deadline - time.perf_counter()
    stats = {"workers": workers, "horizons": [], "lifted_actions": len(actions(M)), **M.size()}
    log = (lambda msg: print(f"  {msg}  ({time.perf_counter() - t0:.2f} s)", flush=True)) if verbose else (lambda m: 0)

    H, enc, solver = H0, None, None
    while H <= H_max and left() > 0:
        tb = time.perf_counter()
        enc = Encoding(M, H)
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
        stats["time"] = time.perf_counter() - t0
        return Result(None, {**stats, "reason": "time out before a first plan"})
    else:
        stats["time"] = time.perf_counter() - t0
        return Result(None, {**stats, "reason": "no plan within H_max or time out"})

    T = int(solver.ObjectiveValue())
    stats["T_star"] = T
    stats["T_star_proved"] = st == cp_model.OPTIMAL
    stats["time_T_star"] = time.perf_counter() - t0
    stats["model_vars"] = len(enc.m.Proto().variables)
    stats["model_constraints"] = len(enc.m.Proto().constraints)
    best = enc.decode(solver, T)
    proved = {"steps": stats["T_star_proved"]}
    enc.m.Add(enc.steps == T)
    for name, expr in (("duration", enc.duration), ("energy", enc.energy)):
        if left() <= 0:
            proved[name] = False
            break
        enc.hint(solver)
        enc.m.Minimize(expr)
        s2 = _solver(left(), workers)
        st2 = s2.Solve(enc.m)
        if st2 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            proved[name] = False
            break
        solver = s2
        best = enc.decode(solver, T)
        val = int(round(solver.ObjectiveValue()))
        proved[name] = st2 == cp_model.OPTIMAL
        log(f"{name} {val} ({s2.StatusName(st2)})")
        enc.m.Add(expr == val)
    stats["proved"] = proved
    stats["time"] = time.perf_counter() - t0
    return Result(best, stats)


def plan_cost(M: Model, plan: list[list[Act]]) -> dict:
    return {"steps": len(plan), "duration": sum(max(x.cost(M) for x in s) for s in plan if s),
            "energy": sum(x.cost(M) for s in plan for x in s)}


def first_steps(M: Model, T: int, duration: int | None = None, energy: int | None = None, k: int = 8,
                budget: float = 10.0, workers: int = 1) -> tuple[list[frozenset], bool]:
    """Every first joint step of a plan from M.init with exactly T steps (and, if given, this duration and energy),
    up to k of them. With the optimal (T, duration, energy) these are all the lexicographically optimal first steps
    (a suffix of an optimal plan is optimal, so its costs give the bounds). Each found first step is excluded by a
    clause before the next solve. Returns (steps, complete): complete is False if k or the budget stopped it."""
    t0 = time.perf_counter()
    enc = Encoding(M, T)
    enc.m.Add(enc.steps == T)
    if duration is not None:
        enc.m.Add(enc.duration == duration)
    if energy is not None:
        enc.m.Add(enc.energy == energy)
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
        found.append(frozenset(enc.acts[j] for j in on))
        enc.m.AddBoolOr([x0[j].Not() for j in on] + [x0[j] for j in range(n) if j not in on])
    return found, False
