"""Stress set: rearrangement and precedence structures the training generator never produces, aimed at the planning
failures seen in the YCB runs (2026-11-17: env5 with one transfer spot deadlocked, a compartment filled before it
was emptied, one board gating two compartments, handle and compartments reached by one arm each).

    transfer   k items cross the table (both directions), through t shared spots (0: handover only), with or
               without a handover point; busy: the first shared spot is taken by an object with no goal
    swap       n items whose goals are a cyclic shift of their places (each goal is taken), b free buffer spots
    chain      make-room chain of length n: o1's goal is where o2 stands, ..., on's goal is free (or taken by a
               blocker with no goal); the first move is the last link
    capacity   c-place containers, full at the start: the items in them must leave before the others can go in;
               with two containers the items are exchanged between them
    multigate  one joint gating m compartments (the sliding board), or two joints gating one interior (both open)
    sided      the env5 cupboard generalised: compartments reached by one arm each, the handle by one arm, t shared
               spots, with or without a handover point, items in across the table and one out
    ycb        the symbolic YCB tasks (env1-env5), env5 with one shared spot / with a handover point, and perturbed
               starts: a state of the CP-SAT plan with a drop / move / block, or an object moved to a new place on
               the other arm's side (as run_sim.py adds one after a disturbance)

Each task is solved by CP-SAT (fewest joint steps, then fewest arm actions); tasks without a proved optimum are kept
with proved = false (their T is an upper bound).

    python tests/stress_set.py -j 16 [--per 10] [--families transfer swap ...]      -> data/stress.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE), str(HERE.parent / "exec")]

import cpsat  # noqa: E402
import perturb as P  # noqa: E402
import rules as R  # noqa: E402
from builder import BOTH, Builder  # noqa: E402
from task import ARMS, Region, step_to_json, task_to_json  # noqa: E402

L, R_ = ("left",), ("right",)
ZONES = {"L": L, "R": R_, "M": BOTH}


def _zone(rng, choices="LRM"):
    return ZONES[str(rng.choice(list(choices)))]


class Table:
    """Table regions by zone, handed out one by one."""

    def __init__(self, b: Builder, nl: int, nm: int, nr: int, air: bool):
        self.free = {"L": [b.region(f"l{i + 1}", L) for i in range(nl)],
                     "M": [b.region(f"m{i + 1}", BOTH) for i in range(nm)],
                     "R": [b.region(f"r{i + 1}", R_) for i in range(nr)]}
        if air:
            b.region("mid", BOTH, role="air", cap=None)

    def take(self, zone: str) -> str:
        return self.free[zone].pop(0)


# ------------------------------------------------------------------------------------------------ families
def transfer(b, rng, k: int, t: int, air: bool, busy: bool):
    tab = Table(b, k + 1, t, k + 1, air)
    sides = ["L", "R"] + [str(rng.choice(["L", "R"])) for _ in range(k - 2)]
    for i, side in enumerate(sides[:k]):
        o = b.obj(f"o{i + 1}", "1", at=tab.take(side))
        b.goal[o] = tab.take("R" if side == "L" else "L")
    if busy:
        b.obj("blocker", "1", at=tab.take("M"))                 # no goal: it is only in the way


def swap(b, rng, n: int, buf: int):
    tab = Table(b, n, n + buf, n, air=True)
    zones = ["L", "R"] + [str(rng.choice(["L", "R", "M"])) for _ in range(n - 2)]
    rng.shuffle(zones)
    places = [tab.take(z) for z in zones[:n]]
    for i in range(n):
        b.obj(f"o{i + 1}", "1", at=places[i])
        b.goal[f"o{i + 1}"] = places[(i + 1) % n]


def chain(b, rng, n: int, blocked: bool):
    tab = Table(b, n + 2, 1, n + 2, air=True)
    zones = [str(rng.choice(["L", "R"])) for _ in range(n + 1)]
    places = [tab.take(z) for z in zones]
    for i in range(n):
        b.obj(f"o{i + 1}", "1", at=places[i])
        b.goal[f"o{i + 1}"] = places[i + 1]
    if blocked:
        b.obj("blocker", "1", at=places[n])


def _container(b, rng, name: str, cap: int, gated: bool):
    b.obj(name)
    cin = b.region(f"{name}-in", _zone(rng), owner=name, role="interior", cap=cap)
    if gated:
        g = b.grasp(f"{name}-h", name, str(rng.choice(["prismatic", "revolute"])), arms=_zone(rng), gates=(cin,))
        if rng.random() < 0.6:
            b.goal[g] = f"{g}:closed"
    return cin


def capacity(b, rng, c: int, n_cont: int):
    tab = Table(b, 3, 2, 3, air=True)
    conts = [_container(b, rng, f"c{i + 1}", c, gated=rng.random() < 0.5) for i in range(n_cont)]
    k = 0
    if n_cont == 1:                            # full: these leave, as many others come in
        for _ in range(c):
            k += 1
            b.obj(f"out{k}", "1", at=conts[0])
            b.goal[f"out{k}"] = tab.take(str(rng.choice(["L", "R", "M"])))
            b.obj(f"in{k}", "1", at=tab.take(str(rng.choice(["L", "R"]))))
            b.goal[f"in{k}"] = conts[0]
    else:                                      # both full: their contents are exchanged
        for i in range(c):
            for a, z in ((0, 1), (1, 0)):
                k += 1
                b.obj(f"o{k}", "1", at=conts[a])
                b.goal[f"o{k}"] = conts[z]


def multigate(b, rng, m: int):
    tab = Table(b, 3, 1, 3, air=True)
    b.obj("cab")
    if m >= 2:                                 # one joint gating m compartments
        ins = [b.region(f"cab-in{i + 1}", _zone(rng), owner="cab", role="interior", cap=1) for i in range(m)]
        g = b.grasp("cab-h", "cab", str(rng.choice(["prismatic", "revolute"])), arms=_zone(rng), gates=tuple(ins))
        b.goal[g] = f"{g}:closed"
        for i, r in enumerate(ins):
            o = b.obj(f"o{i + 1}", "1", at=tab.take(str(rng.choice(["L", "R"]))))
            b.goal[o] = r
    else:                                      # two joints gating one interior: both must be open
        cin = b.region("cab-in", _zone(rng), owner="cab", role="interior", cap=2)
        for d in ("d1", "d2"):
            g = b.grasp(d, "cab", "revolute", arms=_zone(rng), gates=(cin,))
            b.goal[g] = f"{g}:closed"
        for i in range(int(rng.integers(1, 3))):
            o = b.obj(f"o{i + 1}", "1", at=tab.take(str(rng.choice(["L", "R"]))))
            b.goal[o] = cin


def sided(b, rng, n: int, t: int, air: bool):
    tab = Table(b, n + 1, t, n + 1, air)
    b.obj("shelf")
    sl = b.region("shelf-l", L, owner="shelf", role="interior", cap=2)
    sr = b.region("shelf-r", R_, owner="shelf", role="interior", cap=2)
    b.grasp("shelf-h", "shelf", "prismatic", arms=_zone(rng, "LR"), gates=(sl, sr))
    b.goal["shelf-h"] = "shelf-h:closed"
    side = str(rng.choice(["L", "R"]))
    out = b.obj("out", "1", at=sl if side == "L" else sr)       # starts in one compartment, leaves to the other side
    b.goal[out] = tab.take("R" if side == "L" else "L")
    for i in range(n - 1):
        start = str(rng.choice(["L", "R"]))
        o = b.obj(f"o{i + 1}", "1", at=tab.take(start))
        b.goal[o] = sr if (rng.random() < 0.6) == (start == "L") else sl   # mostly across


VARIANTS = {
    "transfer": [dict(k=k, t=t, air=a, busy=bz) for k in (2, 3, 4)
                 for t, a, bz in ((0, True, False), (1, False, False), (1, True, False), (2, False, False),
                                  (2, True, False), (1, False, True), (2, False, True))],
    "swap": [dict(n=n, buf=bf) for n in (2, 3, 4) for bf in (0, 1)],
    "chain": [dict(n=n, blocked=bl) for n in (2, 3, 4, 5) for bl in (False, True)],
    "capacity": [dict(c=c, n_cont=nc) for c in (1, 2) for nc in (1, 2)],
    "multigate": [dict(m=m) for m in (1, 2, 3)],
    "sided": [dict(n=n, t=t, air=a) for n in (3, 4) for t in (1, 2) for a in (False, True)],
}
BUILD = {"transfer": transfer, "swap": swap, "chain": chain, "capacity": capacity, "multigate": multigate,
         "sided": sided}


def vname(kw: dict) -> str:
    return ",".join(f"{k}={int(v) if isinstance(v, bool) else v}" for k, v in kw.items())


# ------------------------------------------------------------------------------------------------ ycb
YCB_VARIANTS = ["env1", "env2", "env3", "env4", "env5", "env5-one-spot", "env5-air"]


def ycb_task(name: str):
    import envs as E
    if name in E.ENVS:
        return E.ENVS[name]()
    T = E.env5()
    regions, reach = dict(T.regions), {a: set(v) for a, v in T.reach.items()}
    if name == "env5-one-spot":                # the deadlock of 2026-11-17: m1 is the only shared spot
        regions.pop("m2")
        for a in reach:
            reach[a].discard("m2")
    elif name == "env5-air":
        regions["mid"] = Region("mid", role="air", capacity=None)
        for a in reach:
            reach[a].add("mid")
    from dataclasses import replace
    return replace(T, name=name, regions=regions, reach={a: frozenset(v) for a, v in reach.items()})


def ycb_perturbed(name: str, seed: int, budget: float):
    """A state along the CP-SAT plan of a YCB task with one disturbance; None if none applies."""
    rng = np.random.default_rng(seed)
    T = ycb_task(name)
    res = cpsat.plan(T, budget=budget)
    if not res.plan:
        return None
    s = T.init
    for y in res.plan[:int(rng.integers(0, len(res.plan)))]:
        s = R.apply_step(T, s, y)
    kind = str(rng.choice(["drop", "move", "block", "displace"]))
    if kind == "displace":                     # an object standing on a one-arm region moves to a new place on
        objs = [o for o in T.movable if T.objects[o].one_arm and s.loc.get(o) in T.regions  # the other arm's side
                and T.regions[s.loc[o]].owner is None and len([a for a in ARMS if s.loc[o] in T.reach[a]]) == 1]
        if not objs:
            return None
        o = str(rng.choice(sorted(objs)))
        side = next(a for a in ARMS if s.loc[o] in T.reach[a])
        far = "right" if side == "left" else "left"
        regions, reach = dict(T.regions), {a: set(v) for a, v in T.reach.items()}
        regions["p1"] = Region("p1")
        reach[far].add("p1")
        from dataclasses import replace
        T = replace(T, regions=regions, reach={a: frozenset(v) for a, v in reach.items()})
        s = s.copy()
        s.loc[o] = "p1"
        for a in ARMS:                         # a hand at its old place is at no node
            if s.at[a] is not None and s.at[a] not in T.regions and s.at[a] not in T.grasps:
                s.at[a] = None
        if R.validate(T, s):
            return None
    else:
        s = P.perturb(T, s, rng, kind)
        if s is None:
            return None
    return T.with_init(s), kind


# ------------------------------------------------------------------------------------------------ solve
def solve(job):
    family, kw, seed, budget = job
    rng = np.random.default_rng(seed)
    extra = {}
    if family == "ycb":
        if kw["start"] == "init":
            T = ycb_task(kw["env"])
        else:
            got = ycb_perturbed(kw["env"], seed, budget)
            if got is None:
                return None
            T, extra["perturb"] = got
    else:
        b = Builder(f"{family}-{vname(kw)}-{seed}")
        BUILD[family](b, rng, **kw)
        T = b.task()
    if R.validate(T, T.init) or R.goal_holds(T, T.init):
        return None
    t0 = time.perf_counter()
    res = cpsat.plan(T, budget=budget)
    if not res.plan:
        return None
    return {"family": family, "variant": vname(kw), "seed": seed, "categories": ["stress"], **extra,
            "T": res.stats["T_star"], "proved": bool(res.stats.get("proved")),
            "teacher_actions": cpsat.plan_cost(res.plan)["actions"], "solve_s": round(time.perf_counter() - t0, 2),
            "plan": [step_to_json(y) for y in res.plan], "task_json": task_to_json(T)}


def jobs_for(families, per: int, budget: float) -> list:
    jobs = []
    for fi, f in enumerate(families):
        if f == "ycb":
            for e in YCB_VARIANTS:
                jobs.append((f, {"env": e, "start": "init"}, 0, budget))
            for e in ("env1", "env2", "env5"):
                jobs += [(f, {"env": e, "start": "perturbed"}, 100 * (1 + i), budget) for i in range(per)]
            continue
        for vi, kw in enumerate(VARIANTS[f]):
            jobs += [(f, kw, 100000 * fi + 1000 * vi + i, budget) for i in range(per)]
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", default=[*VARIANTS, "ycb"], choices=[*VARIANTS, "ycb"])
    ap.add_argument("--per", type=int, default=10, help="tasks per family variant (ycb: perturbed starts per env)")
    ap.add_argument("--budget", type=float, default=60.0, help="CP-SAT seconds per task")
    ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--out", default=str(HERE.parent / "data" / "stress.jsonl"))
    args = ap.parse_args()
    jobs = jobs_for(args.families, args.per, args.budget)
    t0 = time.time()
    with Pool(args.j) as pool:
        recs, done = [], 0
        for r in pool.imap_unordered(solve, jobs, chunksize=1):
            done += 1
            if r:
                recs.append(r)
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} jobs, {len(recs)} tasks, {time.time() - t0:.0f} s", flush=True)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"{len(recs)}/{len(jobs)} tasks -> {args.out} ({time.time() - t0:.0f} s)")
    for f in args.families:
        for v in dict.fromkeys(r["variant"] for r in recs if r["family"] == f):
            rs = [r for r in recs if r["family"] == f and r["variant"] == v]
            print(f"  {f:<10} {v:<34} {len(rs):>3} tasks  T {min(r['T'] for r in rs)}-{max(r['T'] for r in rs)}  "
                  f"proved {sum(r['proved'] for r in rs)}/{len(rs)}  solve {np.mean([r['solve_s'] for r in rs]):.1f} s")


if __name__ == "__main__":
    main()
