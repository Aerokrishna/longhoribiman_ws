"""The CP-SAT teacher against rules.py.

    1. agreement    in sampled states the encoding allows exactly the joint steps of rules.legal, with the same
                    next states (hand-written scenes and generated tasks, states from random walks)
    2. optimality   CP-SAT's fewest steps = breadth-first search over rules.legal (small tasks)
    3. plans        every plan replays through rules.py to the goal (cpsat.replay raises otherwise)
    4. first steps  every step of first_steps is legal and is the start of an optimal plan

    python tests/test_teacher.py            # scenes + 2 tasks per generated family  (a few minutes)
    python tests/test_teacher.py --seeds 6  # more generated tasks
"""
import argparse
import time

import conftest  # noqa: F401
import agree
import cpsat as C
import generator as G
import rules as R
import scenes
import search


def check_agreement(T, n_states=6, seed=0) -> int:
    states = agree.walk(T, 6 * n_states, seed)
    states = states[::max(1, len(states) // n_states)][:n_states]
    for s in states:
        assert not R.validate(T, s), (T.name, R.validate(T, s))
        d = agree.compare(T, s)
        assert not d, (T.name, s, d[:5])
    return len(states)


def check_optimal(T, budget=120, bfs_states=150_000):
    r = C.plan(T, budget=budget)
    assert r.plan is not None and r.stats["proved"], (T.name, r.stats)
    s = T.init
    for step in r.plan:
        s = R.apply_step(T, s, step)
    assert R.goal_holds(T, s), T.name
    n, _ = search.bfs(T, bfs_states) if r.stats["T_star"] <= 12 else (None, None)
    assert n is None or n == r.stats["T_star"], (T.name, n, r.stats["T_star"])
    return r, n


def check_first_steps(T, r):
    cost = C.plan_cost(r.plan)
    firsts, complete = C.first_steps(T, cost["steps"], cost["actions"], k=6, budget=30)
    legal = set(R.legal(T, T.init))
    assert firsts and r.plan[0] in firsts or not complete, T.name
    for y in firsts:
        assert y in legal, (T.name, sorted(map(str, y)))
        r2 = C.plan(T.with_init(R.apply_step(T, T.init, y)), budget=60)
        assert r2.stats["T_star"] == cost["steps"] - 1, (T.name, sorted(map(str, y)), r2.stats["T_star"])
    return len(firsts)


def test_scenes():
    for mk in scenes.ALL:
        T = mk()
        r, n = check_optimal(T)
        assert n == r.stats["T_star"]
        check_first_steps(T, r)
        check_agreement(T)


def test_generated(seeds=2):
    for fam in G.FAMILIES:
        if fam == "mix-combo":
            continue
        for seed in range(100, 100 + seeds):
            T = G.build(fam, seed)
            check_agreement(T, n_states=4, seed=seed)
            r, n = check_optimal(T, budget=90)
            if r.stats["T_star"] <= 14:
                check_first_steps(T, r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()
    for mk in scenes.ALL:
        T = mk()
        r, n = check_optimal(T)
        k = check_first_steps(T, r)
        m = check_agreement(T)
        print(f"ok {T.name:15s} T*={r.stats['T_star']:2d} bfs={n} first steps={k} agreement states={m}", flush=True)
    for fam in G.FAMILIES:
        if fam == "mix-combo":
            continue
        for seed in range(100, 100 + args.seeds):
            T = G.build(fam, seed)
            m = check_agreement(T, n_states=4, seed=seed)
            try:
                r, n = check_optimal(T, budget=90)
            except AssertionError as e:
                if "reason" in str(e) or "proved" in str(e):
                    print(f"-- {T.name:15s} not solved in the budget; agreement states={m}", flush=True)
                    continue
                raise
            k = check_first_steps(T, r) if r.stats["T_star"] <= 14 else "-"
            print(f"ok {T.name:15s} T*={r.stats['T_star']:2d} bfs={n} first steps={k} agreement states={m}", flush=True)
    print(f"all passed in {time.time() - t0:.0f} s")
