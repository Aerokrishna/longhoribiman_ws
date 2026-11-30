"""Evaluate one model (prior-guided search, as run_sim.py --decide search) on the stress set against the CP-SAT
teacher, and find where it goes wrong.

Per episode: success, joint steps vs the teacher's T, arm actions vs the teacher's, idle arm-steps (an arm with no
action in a joint step: hold / wait) vs the teacher's, extra pick-ups (grasps of objects beyond the teacher's) and
undo pairs (an object put back where the same arm just took it from).

First mistake (--mistakes; episodes that fail or take more than T steps): CP-SAT's optimal steps-to-go T*(s) along
the policy's trajectory; the first decision after which T* does not drop by one is the first mistake. Recorded: the
step, tags describing it (put on a shared spot, fills a region, put on another object's goal, takes an object off
its goal, wait, ...), T* before it (> search depth: the search could not see the goal, the prior decided), the extra
steps it costs, and the prior rank of the best optimal step there (cpsat.first_steps).

    MINIMAL_RELAX=0 python tests/stress_eval.py --run m2 -j 16 --mistakes
    MINIMAL_RELAX=0 MINIMAL_BLOCKED=1 python tests/stress_eval.py --run m3d3 -j 16 --mistakes
    python tests/stress_eval.py --report out/m2/stress_d3.jsonl          # print the tables of a finished run again

Writes out/<run>/stress_d<depth>.jsonl (one line per episode, with the trajectory) and prints per family / variant.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import rules as R  # noqa: E402
from task import ARMS, step_from_json, task_from_json  # noqa: E402

ARGS = None


def _init(run, k, depth, mistakes, budget):
    import prior_search as PS
    PS._init(run, k, depth, "prior")
    global ARGS
    ARGS = {"depth": depth, "mistakes": mistakes, "budget": budget}


# ------------------------------------------------------------------------------------------------ metrics
def plan_stats(T, s, plan) -> dict:
    """Arm actions, idle arm-steps, pick-ups and undo pairs of a list of joint steps from s."""
    acts = idle = picks = undo = 0
    last = {}                                   # arm -> (object, region it was taken from)
    for y in plan:
        busy = {a for x in y if x.kind != "hold" for a in x.arms}
        idle += len(ARMS) - len(busy)
        for x in y:
            if x.kind == "hold":
                continue
            acts += len(x.arms)
            a = x.arms[0]
            if x.kind == "grasp" and x.obj in T.objects:
                picks += 1
                last[a] = (x.obj, s.loc.get(x.obj))
            elif x.kind in ("release", "insert") and a in last and last[a] == (s.hold[a], x.target):
                undo += 1
        s = R.apply_step(T, s, y)
    return {"actions": acts, "idle": idle, "picks": picks, "undo": undo}


def tags(T, s, y) -> list:
    """Words for what joint step y does in state s (for the first-mistake tables)."""
    out = []
    s2 = R.apply_step(T, s, y)
    acts = [x for x in y if x.kind != "hold"]
    if not acts:
        out.append("wait")
    if len(acts) == 1 and len(acts[0].arms) == 1:
        out.append("one-arm-idle")
    for x in acts:
        a = x.arms[0]
        if x.kind in ("release", "insert"):
            o, r = s.hold[a], x.target
            out.append("put-on-goal" if T.goal.get(o) == r else "put-not-goal")
            if T.owner.get(r) is None and all(r in T.reach[b] for b in ARMS):
                out.append("put-on-shared")
            if any(T.goal.get(z) == r and s.loc.get(z) != r for z in T.movable if z != o):
                out.append("put-on-others-goal")
            if not R.empty(T, s2, r):
                out.append("fills-region")
        elif x.kind == "grasp" and x.obj in T.objects:
            out.append("takes-off-goal" if s.loc.get(x.obj) == T.goal.get(x.obj) else "grasp")
        elif x.kind == "turn":
            out.append("turn-open" if x.target == T.grasps[x.obj].poses[1] else "turn-close")
        elif x.kind == "move" and s.hold[a] is not None and x.target in T.regions and not R.empty(T, s, x.target):
            out.append("move-to-full")
        else:
            out.append(x.kind)
    return sorted(set(out))


def t_star(T, s, budget):
    import cpsat
    res = cpsat.plan(T.with_init(s), budget=budget)
    return (res.stats["T_star"], bool(res.stats.get("proved"))) if res.plan is not None else (None, False)


def first_mistake(T, traj, steps, T0, depth, budget) -> dict:
    import cpsat
    import graph as GR
    import prior_search as PS
    prev = T0
    for t, (s, y) in enumerate(zip(traj, steps)):
        nxt, proved = t_star(T, traj[t + 1], budget)
        if nxt is None:
            return {"t": t, "unknown": True}
        if nxt > prev - 1:
            out = {"t": t, "step": [str(x) for x in sorted(y, key=str) if x.kind != "hold"] or ["wait"],
                   "tags": tags(T, s, y), "togo": prev, "visible": prev <= depth, "cost": nxt - (prev - 1),
                   "proved": proved}
            best, _ = cpsat.first_steps(T.with_init(s), prev, k=8, budget=budget)
            cands = R.legal(T, s)
            if best and cands:
                lp = PS.log_priors(GR.Static(T), [s], [cands])[0]
                order = [cands[i] for i in np.argsort(-lp)]
                ranks = [order.index(b) for b in best if b in order]
                out["opt_rank"] = min(ranks) + 1 if ranks else None
                out["policy_rank"] = order.index(y) + 1 if y in order else None
                out["opt_steps"] = [[str(x) for x in sorted(b, key=str) if x.kind != "hold"] for b in best[:3]]
            return out
        prev = nxt
    return {"t": None}


# ------------------------------------------------------------------------------------------------ episode
def episode(rec):
    import graph as GR
    import prior_search as PS
    T = task_from_json(rec["task_json"])
    st, s, seen = GR.Static(T), T.init, set()
    traj, steps = [s], []
    limit = 2 * rec["T"] + 10
    t0 = time.perf_counter()
    while not R.goal_holds(T, s) and len(steps) < limit:
        seen.add(s.key())
        y = PS.decide(T, st, s, seen)
        if y is None:
            break
        s = R.apply_step(T, s, y)
        traj.append(s)
        steps.append(y)
    ms = 1000 * (time.perf_counter() - t0) / max(len(steps), 1)
    ok = R.goal_holds(T, s)
    teacher = [step_from_json(v) for v in rec["plan"]]
    out = {"family": rec["family"], "variant": rec["variant"], "seed": rec["seed"], "T": rec["T"],
           "proved": rec["proved"], "ok": ok, "steps": len(steps), "ms": round(ms, 1),
           "policy": plan_stats(T, T.init, steps), "teacher": plan_stats(T, T.init, teacher),
           "perturb": rec.get("perturb"),
           "trajectory": [[str(x) for x in sorted(y, key=str) if x.kind != "hold"] or ["wait"] for y in steps],
           "stop": None if ok else ("no step" if len(steps) < limit else "step limit")}
    if ARGS["mistakes"] and (not ok or len(steps) > rec["T"]):
        out["mistake"] = first_mistake(T, traj, steps, rec["T"], ARGS["depth"], ARGS["budget"])
    return out


# ------------------------------------------------------------------------------------------------ report
def _r(xs):
    return f"{np.mean(xs):.2f}" if xs else "-"


def report(rows: list, depth: int):
    print(f"{'family':<10} {'variant':<34} {'n':>3}  {'succ':>7}  {'steps/T':>7}  {'=T':>5}  {'act/T':>6}  "
          f"{'idle/T':>6}  {'+picks':>6}  {'undo':>5}  {'ms':>5}")
    keys = list(dict.fromkeys((r["family"], r["variant"]) for r in rows))
    for f in dict.fromkeys(k[0] for k in keys):
        for k in [k for k in keys if k[0] == f] + [(f, "all")]:
            rs = [r for r in rows if r["family"] == f and (k[1] == "all" or r["variant"] == k[1])]
            ok = [r for r in rs if r["ok"]]
            print(f"{k[0]:<10} {k[1]:<34} {len(rs):>3}  {len(ok):>3}/{len(rs):<3}  "
                  f"{_r([r['steps'] / r['T'] for r in ok]):>7}  {sum(r['steps'] <= r['T'] for r in ok):>5}  "
                  f"{_r([r['policy']['actions'] / max(r['teacher']['actions'], 1) for r in ok]):>6}  "
                  f"{_r([r['policy']['idle'] / max(r['teacher']['idle'], 1) for r in ok]):>6}  "
                  f"{_r([r['policy']['picks'] - r['teacher']['picks'] for r in ok]):>6}  "
                  f"{_r([r['policy']['undo'] for r in rs]):>5}  {_r([r['ms'] for r in rs]):>5}")
    ok = [r for r in rows if r["ok"]]
    print(f"{'ALL':<10} {'':<34} {len(rows):>3}  {len(ok):>3}/{len(rows):<3}  {_r([r['steps'] / r['T'] for r in ok]):>7}  "
          f"{sum(r['steps'] <= r['T'] for r in ok):>5}")
    ms = [r for r in rows if r.get("mistake") and r["mistake"].get("t") is not None and not r["mistake"].get("unknown")]
    if not ms:
        return
    print(f"\nFirst mistakes ({len(ms)} episodes; T* = optimal steps to go before it; visible = T* <= depth {depth})")
    print(f"{'family':<10} {'n':>3}  {'failed':>6}  {'T* mean':>7}  {'visible':>7}  {'cost':>5}  {'opt rank':>8}  "
          f"{'pol rank':>8}  top tags")
    for f in dict.fromkeys(r["family"] for r in ms):
        rs = [r["mistake"] for r in ms if r["family"] == f]
        tg = Counter(t for m in rs for t in m["tags"]).most_common(4)
        print(f"{f:<10} {len(rs):>3}  {sum(not r['ok'] for r in ms if r['family'] == f):>6}  "
              f"{_r([m['togo'] for m in rs]):>7}  {sum(m['visible'] for m in rs):>3}/{len(rs):<3}  "
              f"{_r([m['cost'] for m in rs]):>5}  {_r([m['opt_rank'] for m in rs if m.get('opt_rank')]):>8}  "
              f"{_r([m['policy_rank'] for m in rs if m.get('policy_rank')]):>8}  "
              f"{', '.join(f'{t} {c}' for t, c in tg)}")
    print("\nExamples (first mistake: policy step -> an optimal step):")
    for f in dict.fromkeys(r["family"] for r in ms):
        for r in [r for r in ms if r["family"] == f][:2]:
            m = r["mistake"]
            print(f"  {f}/{r['variant']}/{r['seed']} t={m['t']} T*={m['togo']}: {' | '.join(m['step'])}  ->  "
                  f"{' | '.join((m.get('opt_steps') or [['?']])[0])}   [{', '.join(m['tags'])}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="model in out/<run>/model.pt")
    ap.add_argument("--data", default=str(HERE.parent / "data" / "stress.jsonl"))
    ap.add_argument("--families", nargs="*", help="only these families")
    ap.add_argument("--depth", type=int, default=3, help="search depth (run_sim.py uses 3)")
    ap.add_argument("--k", type=int, default=3, help="steps expanded per node")
    ap.add_argument("--mistakes", action="store_true", help="first-mistake analysis with CP-SAT (needs ortools)")
    ap.add_argument("--budget", type=float, default=20.0, help="CP-SAT seconds per state in the mistake analysis")
    ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--report", help="print the tables of a finished run (its stress_d*.jsonl) and exit")
    args = ap.parse_args()
    if args.report:
        report([json.loads(x) for x in Path(args.report).read_text().splitlines()], args.depth)
        return
    from train import OUT
    recs = [json.loads(x) for x in Path(args.data).read_text().splitlines()]
    if args.families:
        recs = [r for r in recs if r["family"] in args.families]
    t0 = time.time()
    with Pool(args.j, initializer=_init, initargs=(args.run, args.k, args.depth, args.mistakes, args.budget)) as pool:
        rows = []
        for r in pool.imap_unordered(episode, recs, chunksize=1):
            rows.append(r)
            if len(rows) % 25 == 0 or len(rows) == len(recs):
                print(f"  {len(rows)}/{len(recs)} tasks, {sum(x['ok'] for x in rows)} solved, "
                      f"{time.time() - t0:.0f} s", flush=True)
    out = OUT / args.run / f"stress_d{args.depth}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"run {args.run}, search depth {args.depth} top {args.k}: {len(rows)} tasks, {time.time() - t0:.0f} s -> {out}\n")
    report(rows, args.depth)


if __name__ == "__main__":
    main()
