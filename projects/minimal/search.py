"""Breadth-first search over rules.legal: the exact fewest joint steps, for checking the CP-SAT teacher."""
from __future__ import annotations

from collections import deque

import rules as R
from task import Task


def bfs(T: Task, max_states: int = 200_000):
    """(fewest steps, plan) or (None, None) if the goal is unreachable or the state limit is hit."""
    s0 = T.init
    if R.goal_holds(T, s0):
        return 0, []
    seen = {s0.key(): None}
    todo = deque([s0])
    while todo and len(seen) < max_states:
        s = todo.popleft()
        for step in R.legal(T, s):
            s2 = R.apply_step(T, s, step)
            k = s2.key()
            if k in seen:
                continue
            seen[k] = (s.key(), step)
            if R.goal_holds(T, s2):
                plan = []
                while seen[k] is not None:
                    k, st = seen[k]
                    plan.append(st)
                return len(plan), plan[::-1]
            todo.append(s2)
    return None, None
