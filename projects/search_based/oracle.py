"""Reference planner: explicit search over joint states, the enumeration the SMT planner replaces.

From a state, every joint action A = (a_left, a_right) whose actions are applicable and do not interfere is a
branch; the successor is the union of their effects. Dijkstra with a visited set takes the arg min over all branches
without growing each one to the goal. Used to cross-check the SMT optimum on small problems.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))  # joint, pddl_ground

import heapq
import itertools
import time
from collections import defaultdict

from joint import Plan, interference, step_cost
from pddl_ground import Task

# the order the plan cost (steps T, duration D, energy E) is compared in, per objective
ORDER = {"steps": (0, 1, 2), "duration": (1, 0, 2), "energy": (2, 0, 1)}


def plan(task: Task, objective: str = "steps", sequential: bool = False, max_states: int = 5_000_000,
         verbose: bool = False) -> tuple[Plan | None, dict]:
    t0 = time.perf_counter()
    acts = task.actions
    clash = defaultdict(set)
    for i, j in interference(task):
        clash[i].add(j)
        clash[j].add(i)
    by_atom = defaultdict(list)  # index each action under one of its positive preconditions
    always = []
    for k, a in enumerate(acts):
        (by_atom[min(a.pre)] if a.pre else always).append(k)

    def joint_actions(state):
        app = [k for atom in state for k in by_atom.get(atom, ())] + always
        app = sorted(k for k in app if acts[k].pre <= state and not acts[k].pre_neg & state)
        if sequential:
            yield from ([k] for k in app)
            return

        def rec(i, used, chosen):
            for n in range(i, len(app)):
                k = app[n]
                if used.isdisjoint(acts[k].arms) and not clash[k] & set(chosen):
                    yield chosen + [k]
                    yield from rec(n + 1, used | set(acts[k].arms), chosen + [k])
        yield from rec(0, frozenset(), [])

    order = ORDER[objective]
    start = task.init
    best = {start: (0, 0, 0)}
    parent = {start: None}
    tie = itertools.count()
    queue = [((0, 0, 0), next(tie), start)]
    expanded = 0
    while queue:
        key, _, state = heapq.heappop(queue)
        if best[state] != key:
            continue
        if task.goal <= state and not task.goal_neg & state:
            steps = []
            while parent[state] is not None:
                state, step = parent[state]
                steps.append([acts[k] for k in step])
            return steps[::-1], {"expanded": expanded, "seen": len(best), "time": time.perf_counter() - t0}
        expanded += 1
        if len(best) > max_states:
            break
        cost = [key[order.index(c)] for c in range(3)]  # back to (T, D, E)
        for step in joint_actions(state):
            nxt = set(state)
            for k in step:
                nxt -= acts[k].dele
            for k in step:
                nxt |= acts[k].add
            nxt = frozenset(nxt)
            d, e = step_cost([acts[k] for k in step])
            new = (cost[0] + 1, cost[1] + d, cost[2] + e)
            new = tuple(new[c] for c in order)
            if nxt not in best or new < best[nxt]:
                best[nxt] = new
                parent[nxt] = (state, step)
                heapq.heappush(queue, (new, next(tie), nxt))
        if verbose and expanded % 50_000 == 0:
            print(f"  oracle: expanded {expanded}, seen {len(best)}, frontier key {key}")
    return None, {"expanded": expanded, "seen": len(best), "time": time.perf_counter() - t0}
