#!/usr/bin/env python
"""Run a trained policy (or the teacher's plan) on a YCB benchmark scene in MuJoCo.

    policy (default)   closed loop, real time: each arm runs its own silo. When an arm finishes, the scene is read
                       into a minimal-model state and the network is asked again for that arm alone (rules.legal_one,
                       with the other arm's running action applied as done: the async training examples), so it
                       starts its next action at once, or waits for the other arm. When both arms are free, it
                       picks a joint step (rules.legal). A two-arm action (carry, handover) starts only then.
                       The model treats the running action as done, but physically it is not: an action that would
                       move something the running action still uses (e.g. carry away the socket the other arm is
                       inserting into) waits until it ends. Three failed tries of the same action in a row end the run.
    --lockstep         both arms start and end every joint step together
    --decide           how the network's scores pick a step: greedy (top prior step, default), mask (top prior step
                       whose successor state was not visited in this episode), search (prior-guided search of
                       tests/prior_search.py: depth 3, top 3 steps per node, exact goal check, masking fallback; the
                       best runtime variant on the unlock / held-out sets). In real-time mode a single free arm's
                       step uses masking under search (the search is over joint steps).
    --plan             the CP-SAT plan stored in exec/plans/<env>.json (exec/plans.py), open loop: every step is run
                       as planned and the scene is compared with the plan's state after it. This checks the scene,
                       the grasps and the executor without the network.

Run in the armos venv (MuJoCo + armos + torch):

    ~/.venvs/armos_ws/bin/python projects/minimal/exec/run_sim.py env1 --plan
    ~/.venvs/armos_ws/bin/python projects/minimal/exec/run_sim.py env1 --run m2 --viewer
    ~/.venvs/armos_ws/bin/python projects/minimal/exec/run_sim.py env1 --run m2 --lockstep
    ~/.venvs/armos_ws/bin/python projects/minimal/exec/run_sim.py env1 --run m2 --decide search --lockstep --viewer
    ~/.venvs/armos_ws/bin/python projects/minimal/exec/run_sim.py all --run m2           # all four, headless

Exit status 0 if every scene reached its goal.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import logging
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import envs as E                                       # noqa: E402  (also puts projects/minimal on sys.path)
import sim_exec as X                                   # noqa: E402  (puts the workspace root on sys.path)

import rules as R                                      # noqa: E402
from sim.skills import BimanualRobot, Sequence, Wait, run   # noqa: E402
from task import ARMS, other, step_from_json           # noqa: E402

PLANS = HERE / "plans"
PREEMPT_LOST = 0.15      # real time: a carried object out of the hand this long [s] -> the move is preempted
PREEMPT_MOVED = 0.04     # the object an arm goes to take moved this far [m] -> its move / grasp is preempted
TICK = None              # real time: optional hook TICK(robot, sc, running), called every control tick (exec/mcts_rt.py)


def load_net(name: str):
    import torch
    import graph as GR
    import train as TR
    from net import Net
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    net = Net()
    net.load_state_dict(torch.load(TR.OUT / name / "model.pt", map_location="cpu"))
    net.eval()
    return net, GR, TR


def run_env(env: str, args, net=None) -> bool:
    T = E.ENVS[env]()
    scene = E.SCENE[env]
    bind = X.load_bind(scene)
    robot = BimanualRobot(bind["env"], viewer=args.viewer)
    sc = X.Scene(robot, bind, T)
    ex = X.Executor(sc)
    plan = None
    if args.plan:
        plan = [step_from_json(v) for v in json.loads((PLANS / f"{env}.json").read_text())["plan"]]
        mode = f"CP-SAT plan ({len(plan)} steps), open loop"
    else:
        net, GR, TR = net
        st = GR.Static(T)
        mode = f"policy {args.run} ({args.decide}), closed loop"
    print(f"== {env} ({scene}): {mode}", flush=True)
    status, events, t_wall, k = None, 0, time.time(), 0
    seen: set = set()
    try:
        run(robot, Wait(0.5))
        s, missing = X.observe(sc, T.init)
        while True:
            if missing:
                status = f"FAIL ({', '.join(missing)} at no place)"
                break
            if R.goal_holds(T, s):
                status = "SUCCESS"
                break
            if plan is not None and k >= len(plan):
                status = "FAIL (plan done, goal not reached)"
                break
            if k >= args.max_steps:
                status = "FAIL (step budget)"
                break
            if plan is not None:
                y = plan[k]
                s_from = s_plan if k else T.init
            else:
                cands = R.legal(T, s)
                if not cands:
                    status = "FAIL (no legal step)"
                    break
                seen.add(s.key())
                y = choose(args, (net, GR, TR), st, T, s, cands, seen)
                s_from = s
            skill = ex.step(s_from, y)
            t0 = robot.t
            done = run(robot, skill, timeout=skill.timeout + 5.0) if skill else True
            run(robot, Wait(0.3))
            predicted = R.apply_step(T, s_from, y)
            observed, missing = X.observe(sc, predicted)
            d = X.diff(T, observed, predicted)
            why = "timeout" if not done else ("observed != predicted: " + "; ".join(d) if d else None)
            acts = " ‖ ".join(str(x) for x in sorted(y, key=str) if x.kind != "hold") or "wait"
            print(f"{k:>3}  {acts:<62} {robot.t - t0:5.1f} s{'  EVENT ' + why if why else ''}", flush=True)
            events += why is not None
            k += 1
            if plan is not None:
                s_plan = predicted
            s = observed
        print(f"{status} | {k} joint steps | {events} event(s) | {robot.t:.1f} s sim, {time.time() - t_wall:.1f} s wall\n",
              flush=True)
        if args.viewer:
            run(robot, Wait(args.linger))
    finally:
        robot.close()
    return status == "SUCCESS"


def choose(args, net, st, T, s, cands, seen, joint=True):
    """One decision in state s among cands (see --decide); seen: keys of the states met so far in the episode."""
    model, GR, TR = net
    if args.decide == "search" and joint:
        import prior_search as PS
        return PS.decide(T, st, s, seen)
    if args.decide == "greedy":
        return TR.act(model, st, s, cands)
    return ranked(net, st, T, s, cands, seen)[0]


def ranked(net, st, T, s, cands, seen) -> list:
    """cands by prior score, those whose successor was not visited in the episode first (masking)."""
    import numpy as np
    import torch
    model, GR, TR = net
    with torch.no_grad():
        b = TR.collate([{**GR.featurize(st, s, cands), "label": np.zeros(len(cands), bool), "ctg": 0}])
        scores = model(b)[0].numpy()
    order = list(np.argsort(-scores))
    fresh = [i for i in order if R.apply_step(T, s, cands[i]).key() not in seen]
    return [cands[i] for i in fresh + [i for i in order if i not in fresh]]


def _own(T, s, x) -> set:
    """Objects and grasp points that action x changes or relies on while it runs (the joint of a drawer it reaches
    into, too)."""
    out = {x.obj} if x.obj else set()
    out |= {s.hold[a] for a in x.arms if s.hold[a]}
    if x.kind in ("release", "insert", "move") and T.owner.get(x.target) and not T.objects[T.owner[x.target]].fixed:
        out.add(T.owner[x.target])        # a container it puts into or goes over (a move aims at where it stands now)
    out |= {T.grasps[g].owner for g in list(out) if g in T.grasps and not T.objects[T.grasps[g].owner].fixed}
    places = [x.target] if x.target in T.regions else []                 # a region it reaches into ...
    if x.kind == "move" and places and not R.accessible(T, s, places[0]):
        places = []                                   # a move to a shut drawer only goes above it (the release goes in)
    if x.kind == "grasp" and x.obj in T.objects and s.loc.get(x.obj):
        places.append(s.loc[x.obj])                                       # ... or takes something from
    for r in places:
        out |= set(T.gated_by.get(r, []))                                 # uses the joint that gates it (a drawer)
    return out


def _moves(T, s, x) -> set:
    """What action x moves: objects and articulated grasp points whose place or pose it changes, what its hands carry
    along, and the contents of a container it moves."""
    s2 = R.apply(T, s, x)
    out = {k for k in set(s.loc) | set(s2.loc) if s.loc.get(k) != s2.loc.get(k)}
    for a in x.arms:
        h = s.hold[a]
        if h in T.objects:
            out.add(h)
        elif h in T.grasps and not T.objects[T.grasps[h].owner].fixed:
            out.add(T.grasps[h].owner)
    out |= {o for o, r in s.loc.items() if r and T.owner.get(r) in out}
    return out


def _pinch_shift(T, xa, xb) -> set:
    """Grasping one handle of a two-arm object shifts it a little (the pinch): it waits while the other arm still
    moves to a handle of the same object, whose target it would move."""
    out = set()
    for x, y in ((xa, xb), (xb, xa)):
        if x.kind == "grasp" and x.obj in T.grasps and y.kind == "move" and y.target in T.grasps:
            c = T.grasps[x.obj].owner
            if c in T.objects and T.objects[c].two_arm and T.grasps[y.target].owner == c:
                out.add(c)
    return out


def conflict(T, sa, xa, sb, xb, strict: bool = False) -> set:
    """What makes actions xa (from state sa) and xb (from sb) unable to run at the same time: one moves what the other
    moves or uses, or grasps a handle of the two-arm object the other is still moving to (_pinch_shift). strict: any
    shared object (the old rule; e.g. two grasps of the two handles of a standing tray)."""
    ua, ub = _own(T, sa, xa), _own(T, sb, xb)
    if strict:
        return ua & ub
    ma, mb = _moves(T, sa, xa), _moves(T, sb, xb)
    return (ma & (ub | mb)) | (mb & (ua | ma)) | _pinch_shift(T, xa, xb)


def run_realtime(env: str, args, net) -> bool:
    T = E.ENVS[env]()
    scene = E.SCENE[env]
    bind = X.load_bind(scene)
    robot = BimanualRobot(bind["env"], viewer=args.viewer)
    sc = X.Scene(robot, bind, T)
    ex = X.Executor(sc)
    full = net
    net, GR, TR = net
    st = GR.Static(T)
    seen: set = set()
    print(f"== {env} ({scene}): policy {args.run} ({args.decide}), closed loop, real time (an arm that is free asks the network)"
          + (f", disturbances: {', '.join(args.perturb)}" if args.perturb else ""), flush=True)
    dist = None
    if args.perturb:
        import disturb as D
        dist = D.Disturber(env, args.perturb, sc, T)
    settling = False
    added = 0
    running: dict = {}            # arm -> {"x": act, "skill": skill, "before": state when it started, "t": start}
    waiting: set = set()
    fails: dict = {}              # arm -> (act, failed tries in a row)
    decisions, events, status, t_wall = 0, 0, None, time.time()

    def look(belief):
        """The scene now; objects the running actions move are taken from the belief (they are in motion)."""
        obs, missing = X.observe(sc, belief)
        moving = set()
        for r in {id(v): v for v in running.values()}.values():
            moving |= _own(T, r["before"], r["x"])
            for o in moving & set(obs.loc):
                obs.loc[o] = belief.loc.get(o)
            for a in r["x"].arms:
                obs.hold[a] = belief.hold[a]
        return obs, [o for o in missing if o not in moving]

    def start(x, s_plan, step):
        way = [b for b in ex.in_the_way(s_plan, x) if b not in running]     # an idle hand at what x moves backs
        sk = Sequence(*[ex.backout(b) for b in way], ex.act(s_plan, step, x), Wait(0.3))   # out first (and is
        if way:                                                                           # busy meanwhile)
            print(f"{robot.t:7.1f} s  {', '.join(way):<6} backs out first (in the way of {x})", flush=True)
        sk.start(robot)
        rec = {"x": x, "skill": sk, "before": s_plan, "t": robot.t, "watch": watches(x, s_plan), "lost": None}
        for a in (*x.arms, *way):
            running[a] = rec

    def watches(x, s_plan) -> list:
        """What must stay true while x runs, else it is preempted: a carrying move keeps its object in the hand; a
        move to an object (to take it) or a grasp of it finds the object where it was when x started."""
        out = []
        if x.kind == "move":
            for a in x.arms:
                if s_plan.hold[a] in T.objects:
                    out.append(("held", a, s_plan.hold[a]))
        o = None
        if x.kind == "move" and len(x.arms) == 1 and s_plan.hold[x.arms[0]] is None and x.target in T.regions:
            o = next((o for o in T.movable if s_plan.loc.get(o) == x.target and T.objects[o].one_arm), None)
        if x.kind == "grasp" and x.obj in T.objects:
            o = x.obj
        if o is not None:
            out.append(("still", o, sc.pose(sc.objects[o]["body"])[0].copy()))
        return out

    def broken(rec) -> str | None:
        for w in rec["watch"]:
            if w[0] == "held":
                _, a, o = w
                if sc.touching(a, sc.objects[o]["body"]):
                    rec["lost"] = None
                elif rec["lost"] is None:
                    rec["lost"] = robot.t
                elif robot.t - rec["lost"] > PREEMPT_LOST:
                    return f"{o} is no longer in the {a} hand"
            else:
                _, o, p0 = w
                d = float(np.linalg.norm(sc.pose(sc.objects[o]["body"])[0] - p0))
                if d > PREEMPT_MOVED:
                    return f"{o} moved {100 * d:.0f} cm from where it was"
        return None

    def show(who, y, t):
        acts = " ‖ ".join(str(x) for x in sorted(y, key=str) if x.kind != "hold") or "wait"
        print(f"{t:7.1f} s  {who:<6} {acts}", flush=True)

    def adopt(missing, belief) -> str | None:
        """Objects resting where the task has no region (after a disturbance): a new table region there, reached by
        the arm(s) on that side (left y > 0.15, right y < -0.15, both between). Returns "settling" while one still
        moves, a failure, or None."""
        nonlocal T, st, added
        import dataclasses
        import numpy as np
        import disturb as D
        from task import Region
        if any(D.speed(sc, o) > 0.02 for o in missing):
            return "settling"
        regions, reach = dict(T.regions), {a: set(v) for a, v in T.reach.items()}
        for o in missing:
            p = sc.pose(sc.objects[o]["body"])[0]
            z = p[2] - sc.rest(o)
            if not T.objects[o].one_arm or z < D.TABLE - 0.03 or not 0.25 < p[0] < 0.85 or abs(p[1]) > 0.7:
                return f"FAIL ({o} at no place: {np.round(p, 3).tolist()})"
            added += 1
            r = f"p{added}"
            regions[r] = Region(r)
            for a in [a for a, ok in (("left", p[1] > -0.15), ("right", p[1] < 0.15)) if ok]:
                reach[a].add(r)
            sc.virtual[r] = np.array([p[0], p[1], z])
            sc.regions[r] = {"kind": "surface", "site": r, "radius": 0.06}
            belief.loc[o] = r
            print(f"{robot.t:7.1f} s  new region {r} at {np.round(p[:2], 2).tolist()} ({o}; reached by "
                  f"{', '.join(a for a in ARMS if r in reach[a])})", flush=True)
        T = dataclasses.replace(T, regions=regions, reach={a: frozenset(v) for a, v in reach.items()})
        sc.T = ex.T = T
        if dist is not None:
            dist.T = T
        st = GR.Static(T)
        return None

    def decide(belief) -> str | None:
        """Give every free, non-waiting arm something to do. Returns a final status or None."""
        nonlocal decisions, settling
        free = [a for a in ARMS if a not in running]
        if not free:
            return None
        obs, missing = look(belief)
        if missing:
            why = adopt(missing, belief)
            if why == "settling":
                settling = True
                return None
            if why:
                return why
            obs, missing = look(belief)
        if missing:
            return f"FAIL ({', '.join(missing)} at no place)"
        if R.goal_holds(T, obs) and not running:
            return "SUCCESS"
        if decisions >= args.max_steps:
            return "FAIL (decision budget)"
        if len(free) == 2:                                          # both free: a joint step
            waiting.clear()
            cands = R.legal(T, obs)
            if not cands:
                return "FAIL (no legal step)"
            seen.add(obs.key())
            y = choose(args, full, st, T, obs, cands, seen)
            decisions += 1
            show("both", y, robot.t)
            for x in sorted((x for x in y if x.kind != "hold"), key=str):
                start(x, obs, y)
            free = [a for a in ARMS if a not in running]
        for a in free:                                              # one arm free, the other busy
            if a in waiting or a in running:
                continue
            b = running[other(a)]
            s1 = R.apply(T, obs, b["x"])                            # the other arm's action as already done
            cands = R.legal_one(T, s1, a)
            seen.add(obs.key())
            y = choose(args, full, st, T, s1, cands, seen, joint=False)
            decisions += 1
            acts = [x for x in y if x.kind != "hold"]
            if not acts and args.early:                             # start your part of the next joint step early
                joint = R.legal(T, s1)
                yj = choose(args, full, st, T, s1, joint, seen) if joint else None
                part = [x for x in (yj or ()) if x.kind != "hold" and x.arms == (a,)]
                if part and any(part[0] in c for c in cands):
                    acts = part
                    y = next(c for c in cands if part[0] in c)
                    print(f"{robot.t:7.1f} s  {a:<6} early: its part of {' ‖ '.join(str(x) for x in yj if x.kind != 'hold')}",
                          flush=True)
            clash = conflict(T, s1, acts[0], b["before"], b["x"], strict=args.conflict == "strict") if acts else set()
            if clash:                                               # it would move what the running action uses, or v.v.
                print(f"{robot.t:7.1f} s  {a:<6} {acts[0]}: waits for {b['x']} (both need {', '.join(sorted(clash))})",
                      flush=True)
                waiting.add(a)
                continue
            show(a, y, robot.t)
            if acts:
                start(acts[0], s1, y)
            else:
                waiting.add(a)
        return None

    try:
        run(robot, Wait(0.5))
        belief, _ = X.observe(sc, T.init)
        if TICK is not None:
            TICK(robot, sc, running)
        status = decide(belief)
        while status is None and robot.t < args.time_budget:
            if not args.no_preempt and int(robot.t / robot.dt) % 25 == 0:     # every 0.05 s: a running action
                for rec in list({id(v): v for v in running.values()}.values()):   # whose assumption broke stops now
                    why = broken(rec)
                    if why is None:
                        continue
                    x = rec["x"]
                    events += 1
                    print(f"{robot.t:7.1f} s  PREEMPT {x}: {why}", flush=True)
                    arms = [b for b, r in running.items() if r is rec]
                    for a in arms:
                        running.pop(a, None)
                        robot.command(a, *robot.tcp(a))                       # the hand stops where it is
                        for d_ in (ex.approach, ex.left_at):
                            d_.pop(a, None)
                        o = sc.held_obj.get(a)
                        if o is not None and not sc.touching(a, sc.objects[o]["body"]):
                            sc.held.pop(a, None)
                            sc.held_obj.pop(a, None)
                    obs, _ = look(belief)
                    for a in x.arms:
                        obs.at[a] = None                                      # at no node
                    belief = obs
                    waiting.difference_update(arms)
                    if not running:
                        waiting.clear()
                    status = decide(belief)
                    if status is not None:
                        break
                if status is not None:
                    break
            done = []
            for rec in {id(v): v for v in running.values()}.values():
                over = robot.t - rec["t"] > rec["skill"].timeout + 5.0
                if rec["skill"].update(robot) or over:
                    done.append((rec, over))
            for rec, over in done:
                x = rec["x"]
                for a in [b for b, r in running.items() if r is rec]:
                    running.pop(a, None)
                predicted = R.apply(T, belief, x)
                obs, _ = look(predicted)
                d = [e for e in X.diff(T, obs, predicted)
                     if not any(e.startswith(f"{o}:") or e.startswith(f"hold({o})") for o in running)]
                if over or d:
                    events += 1
                    print(f"{robot.t:7.1f} s  EVENT after {x}: {'timeout' if over else '; '.join(d)}", flush=True)
                    if args.debug:
                        for a in x.arms:
                            n = x.obj if x.kind in ("grasp", "turn") else x.target
                            site = (sc.pose(sc.objects[n]["body"])[0] if n in T.objects else
                                    sc.site(sc.grasps[n]["site"]) if n in T.grasps else
                                    sc.region_site(n) if n in T.regions else None)
                            print(f"           {a}: tcp {np.round(robot.tcp(a)[0], 3).tolist()} target "
                                  f"{np.round(robot.target[a][0], 3).tolist()} node {n} at "
                                  f"{None if site is None else np.round(site, 3).tolist()} other tcp "
                                  f"{np.round(robot.tcp(other(a))[0], 3).tolist()}; hand x/y/z axes measured "
                                  f"{np.round(robot.tcp(a)[1].T, 2).tolist()} commanded {np.round(robot.target[a][1].T, 2).tolist()}",
                                  flush=True)
                    a0 = x.arms[0]
                    k = fails[a0][1] + 1 if fails.get(a0, (None,))[0] == x else 1
                    fails[a0] = (x, k)
                    if k >= 3:
                        status = f"FAIL ({x} failed {k} times in a row)"
                else:
                    fails.pop(x.arms[0], None)
                belief = obs
            if done:
                waiting.difference_update(a for rec, _ in done for a in rec["x"].arms)
                if not running:
                    waiting.clear()
                if status is not None:
                    break
                status = decide(belief)
                if status is not None:
                    break
            elif settling and int(robot.t / robot.dt) % 50 == 0:
                settling = False
                status = decide(belief)
                if status is not None:
                    break
            if dist is not None and int(robot.t / robot.dt) % 5 == 0:
                msg = dist.tick(running)
                if msg:
                    events += 1
                    print(f"{robot.t:7.1f} s  {msg}", flush=True)
            if TICK is not None:
                TICK(robot, sc, running)
            robot.step()
        status = status or "FAIL (time budget)"
        print(f"{status} | {decisions} decisions | {events} event(s) | {robot.t:.1f} s sim, "
              f"{time.time() - t_wall:.1f} s wall\n", flush=True)
        if args.viewer:
            run(robot, Wait(args.linger))
    finally:
        robot.close()
    return status == "SUCCESS"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("env", help="env1 .. env4, or all")
    ap.add_argument("--plan", action="store_true", help="run the stored CP-SAT plan instead of a policy")
    ap.add_argument("--run", default="m2", help="trained model: projects/minimal/out/<run>/model.pt")
    ap.add_argument("--lockstep", action="store_true", help="both arms start and end every joint step together")
    ap.add_argument("--conflict", choices=("moves", "strict"), default="moves",
                    help="real time: two actions wait for each other if one moves what the other uses (moves), or if "
                         "they share any object (strict, the old rule)")
    ap.add_argument("--early", action="store_true",
                    help="real time: a free arm the network keeps waiting starts its part of the next joint step (off: "
                         "on env2 it starts an arm that is not on the critical path and the run gets 2.5 s slower)")
    ap.add_argument("--decide", choices=("greedy", "mask", "search"), default="greedy",
                    help="greedy prior, prior + visited-state masking, or prior-guided search (depth 3, top 3)")
    ap.add_argument("--perturb", nargs="*", choices=("drop-move", "drop-place", "displace", "all"),
                    help="real time: scripted disturbances (exec/disturb.py: env1, env2, env5): drop the carried object "
                         "on the way, drop it just before its place, a person moves the object an arm reaches for to the "
                         "other arm's side; all: the three in one run")
    ap.add_argument("--max-steps", type=int, default=80, help="decision budget")
    ap.add_argument("--time-budget", type=float, default=600.0, help="real-time mode: sim seconds")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--no-preempt", action="store_true",
                    help="real time: do not stop a running action when its object is lost from the hand or the object "
                         "it goes to take is moved (it is then noticed only when the action ends)")
    ap.add_argument("--debug", action="store_true", help="real time: print hand and node positions at every event")
    ap.add_argument("--linger", type=float, default=5.0, help="seconds to keep the viewer open at the end")
    args = ap.parse_args()
    if args.perturb is not None:
        if args.plan or args.lockstep:
            ap.error("--perturb needs the real-time policy run (no --plan / --lockstep)")
        args.perturb = ["drop-move", "drop-place", "displace"] if "all" in args.perturb or not args.perturb else args.perturb
    logging.getLogger().setLevel(logging.WARNING)
    names = list(E.ENVS) if args.env == "all" else [args.env]
    net = None if args.plan else load_net(args.run)
    if net is not None and args.decide == "search":
        sys.path.insert(0, str(HERE.parent / "tests"))
        import prior_search as PS
        PS.NET = net[0]
        PS.CFG.update(k=3, depth=3, leaf="prior")              # as tests/eval_large.py (mode "search")
    ok = [run_env(e, args, net) if args.plan or args.lockstep else run_realtime(e, args, net) for e in names]
    if len(names) > 1:
        print("  ".join(f"{e} {'SUCCESS' if o else 'FAIL'}" for e, o in zip(names, ok)))
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
