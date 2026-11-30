"""Real-robot demo task (2026-11-30): basket push + fill + two-arm carry, abstract smoke test of m3d4.

Scene (top-down grasps only, poses taught, no camera):
    apple on the left (l1); two fruits on the right (r1, r2); a basket at bk-home on the left, which only the left arm
    reaches. The left arm must push it to bk-mid (both reach it); both arms put their fruit in; both lift it and carry
    it to bk-right (right-hand side, still inside the left arm's reach: a carry needs both arms at the target).
    There is no push path bk-mid -> bk-right (else pushing would beat the carry): physically, bk-right is e.g. a
    raised stand.

Checks: CP-SAT optimum (fewest joint steps, then arm actions) vs m3d4 rolled out on the rules
    lockstep   greedy / mask / search (as tests/eval_large.py)
    async      as exec/run_sim.run_realtime: a joint step when both arms are free, rules.legal_one for a free arm
               while the other is busy, run_sim.conflict makes it wait. Completion order is randomised (each action
               lasts U(0.5, 1.5) abstract units; NOT a timing model, only to see every order the robot may produce).
The union of actions used over all runs = the poses that must be taught.

    MINIMAL_BLOCKED=1 ~/.venvs/armos_ws/bin/python projects/minimal/tests/demo_basket.py [--run m3d4] [--seeds 200]
"""
from __future__ import annotations

import argparse
import collections
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE), str(HERE.parent / "exec")]
assert os.environ.get("MINIMAL_BLOCKED") == "1", "m3d4 was trained with the blocked relation: MINIMAL_BLOCKED=1"

import numpy as np  # noqa: E402

import cpsat  # noqa: E402
import graph as GR  # noqa: E402
import prior_search as PS  # noqa: E402
import rules as R  # noqa: E402
from builder import BOTH, Builder  # noqa: E402
from task import ARMS, Act, other  # noqa: E402

L, RT = ("left",), ("right",)


def basket_task(mid_air=False, spares=False, cap=3, name="basket_demo"):
    b = Builder(name)
    b.region("l1", L), b.region("r1", RT), b.region("r2", RT)
    if spares:                                    # free table spots, as in the training scenes
        b.region("l2", L), b.region("r3", RT), b.region("m1", BOTH)
    if mid_air:
        b.region("mid", BOTH, role="air", cap=None)        # handover point
    b.region("bk-home", L, accepts=("basket",))
    b.region("bk-mid", BOTH, accepts=("basket",))
    b.region("bk-right", BOTH, accepts=("basket",))
    b.obj("basket", "2p", at="bk-home")
    b.region("bk-in", owner="basket", role="interior", cap=cap)
    b.grasp("bk-gl", "basket"), b.grasp("bk-gr", "basket")
    b.on("bk-gl", "bk-home", L), b.on("bk-gr", "bk-home", ())     # the right arm reaches nothing of it at home
    b.on("bk-in", "bk-home", L)
    for s in ("bk-mid", "bk-right"):
        b.on("bk-gl", s, L), b.on("bk-gr", s, RT), b.on("bk-in", s, BOTH)
    b.path("bk-home", "bk-mid")
    b.obj("apple", "1", at="l1"), b.obj("orange", "1", at="r1"), b.obj("lemon", "1", at="r2")
    b.goal.update({"apple": "bk-in", "orange": "bk-in", "lemon": "bk-in", "basket": "bk-right"})
    return b.task()


VARIANTS = {
    "base": dict(),
    "+mid": dict(mid_air=True),
    "+spares": dict(spares=True),
    "+mid+spares": dict(mid_air=True, spares=True),
    "cap=None": dict(cap=None),
}


def fmt(step):
    acts = sorted((x for x in step if x.kind != "hold"), key=str)
    return " || ".join(str(x) for x in acts) or "(wait)"


def ranked(st, T, s, cands, seen):
    lp = PS.log_priors(st, [s], [cands])[0]
    order = list(np.argsort(-lp))
    fresh = [i for i in order if R.apply_step(T, s, cands[i]).key() not in seen]
    return [cands[i] for i in order], [cands[i] for i in fresh + [i for i in order if i not in fresh]]


def lockstep(T, mode, limit=40):
    st, s, seen, plan = GR.Static(T), T.init, set(), []
    while not R.goal_holds(T, s) and len(plan) < limit:
        seen.add(s.key())
        if mode == "search":
            step = PS.decide(T, st, s, seen)
        else:
            c = R.legal(T, s)
            greedy, masked = ranked(st, T, s, c, seen)
            step = greedy[0] if mode == "greedy" else masked[0]
        if step is None:
            break
        plan.append(step)
        s = R.apply_step(T, s, step)
    return R.goal_holds(T, s), plan


def asynchronous(T, rng, mode="mask", limit=80):
    """Event-driven abstract run of run_realtime's decision logic. Returns (ok, log, n_decisions, makespan units)."""
    from run_sim import conflict
    st, s, seen = GR.Static(T), T.init, set()
    running, waiting, log, t, n = {}, set(), [], 0.0, 0     # running: arm -> dict(x, before, end)
    pick = (lambda c, s_: ranked(st, T, s_, c, seen)[0 if mode == "greedy" else 1][0])
    while n < limit:
        free = [a for a in ARMS if a not in running]
        if R.goal_holds(T, s) and not running:
            return True, log, n, t
        if len(free) == 2:
            waiting.clear()
            c = R.legal(T, s)
            if not c:
                return False, log + [f"{t:5.2f} no legal step"], n, t
            seen.add(s.key())
            y = PS.decide(T, st, s, seen) if mode == "search" else pick(c, s)
            n += 1
            acts = [x for x in y if x.kind != "hold"]
            log.append(f"{t:5.2f} both   {fmt(y)}")
            for x in acts:
                rec = {"x": x, "before": s, "end": t + rng.uniform(0.5, 1.5) * (1.5 if len(x.arms) == 2 else 1)}
                for a in x.arms:
                    running[a] = rec
            free = [a for a in ARMS if a not in running]
        for a in free:
            if a in waiting or a in running or not running:
                continue
            rec_b = running[other(a)]
            s1 = R.apply(T, s, rec_b["x"])
            c = R.legal_one(T, s1, a)
            seen.add(s.key())
            y = pick(c, s1)
            n += 1
            acts = [x for x in y if x.kind != "hold"]
            clash = conflict(T, s1, acts[0], rec_b["before"], rec_b["x"]) if acts else set()
            if not acts or clash:
                log.append(f"{t:5.2f} {a:<6} waits" + (f" ({acts[0]} clashes on {sorted(clash)})" if clash else ""))
                waiting.add(a)
                continue
            log.append(f"{t:5.2f} {a:<6} {acts[0]}")
            running[a] = {"x": acts[0], "before": s1, "end": t + rng.uniform(0.5, 1.5)}
        if not running:
            if not free or all(a in waiting for a in free):
                waiting.clear()
            continue
        rec = min({id(v): v for v in running.values()}.values(), key=lambda r: r["end"])
        t = rec["end"]
        why = R.check(T, s, rec["x"])
        if why:
            return False, log + [f"{t:5.2f} {rec['x']} invalid at its end: {why}"], n, t
        s = R.apply(T, s, rec["x"])
        for a in rec["x"].arms:
            running.pop(a)
        waiting.clear()
    return False, log + ["decision budget"], n, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="m3d4")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--show", type=int, default=2, help="async logs to print per variant")
    args = ap.parse_args()
    PS._init(args.run, 3, 3, "prior")
    for v in args.variants:
        T = basket_task(**VARIANTS[v])
        assert not R.validate(T, T.init)
        res = cpsat.plan(T, budget=60)
        cost = cpsat.plan_cost(res.plan)
        print(f"\n===== {v}: CP-SAT T*={cost['steps']} actions={cost['actions']} proved={res.stats['proved']}")
        for i, step in enumerate(res.plan):
            print(f"   {i + 1:2d}. {fmt(step)}")
        for mode in ("greedy", "mask", "search"):
            ok, plan = lockstep(T, mode)
            c = cpsat.plan_cost(plan)
            tag = "OPTIMAL" if ok and (c["steps"], c["actions"]) == (cost["steps"], cost["actions"]) else \
                ("optimal steps" if ok and c["steps"] == cost["steps"] else "")
            print(f"-- m3d4 lockstep {mode}: ok={ok} steps={c['steps']} actions={c['actions']} {tag}")
            if mode == "greedy" or (plan and [fmt(x) for x in plan] != [fmt(x) for x in lockstep(T, 'greedy')[1]]):
                for i, step in enumerate(plan):
                    print(f"   {i + 1:2d}. {fmt(step)}")
        for mode in ("greedy", "mask"):
            rng = random.Random(0)
            oks, used, makespans, decs, shown, fails = 0, collections.Counter(), [], [], 0, collections.Counter()
            seqs = collections.Counter()
            for _ in range(args.seeds):
                ok, log, n, t = asynchronous(T, rng, mode)
                oks += ok
                if ok:
                    makespans.append(t)
                    decs.append(n)
                else:
                    fails[log[-1].split(maxsplit=1)[1]] += 1
                acts = [ln.split(maxsplit=2)[2] for ln in log if "waits" not in ln and "both" not in ln.split()[1:2]]
                acts += [p for ln in log if ln.split()[1] == "both" for p in ln.split(maxsplit=2)[2].split(" || ")]
                used.update(set(a for a in acts if "(" in a))
                seqs[tuple(ln.split(maxsplit=1)[1] for ln in log)] += 1
                if shown < args.show and mode == "mask":
                    shown += 1
                    print(f"   async {mode} run (ok={ok}):")
                    print("     " + "\n     ".join(log))
            print(f"-- m3d4 async {mode}: success {oks}/{args.seeds}, decisions {np.mean(decs):.1f}, "
                  f"makespan (units) {np.mean(makespans):.2f} [{min(makespans):.2f}, {max(makespans):.2f}], "
                  f"{len(seqs)} distinct decision sequences" if makespans else
                  f"-- m3d4 async {mode}: success {oks}/{args.seeds}")
            if fails:
                print("   failures:", dict(fails.most_common(5)))
            print("   actions used (runs):", ", ".join(f"{k} [{n}]" for k, n in sorted(used.items())))


if __name__ == "__main__":
    main()
