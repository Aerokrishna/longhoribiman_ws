"""Agreement of the CP-SAT encoding with rules.py, state by state: the same joint steps, the same next states."""
import random

import cpsat as C
import rules as R


def compare(T, s) -> list[str]:
    """Differences between rules.legal and the encoding's one-step solutions in state s (empty: they agree)."""
    Ts = T.with_init(s)
    py = {step: R.apply_step(Ts, s, step) for step in R.legal(Ts, s)}
    cp = C.one_step(Ts)
    out = []
    for step in py.keys() - cp.keys():
        out.append(f"only rules: {sorted(map(str, step))}")
    for step in cp.keys() - py.keys():
        out.append(f"only cpsat: {sorted(map(str, step))}")
    for step in py.keys() & cp.keys():
        if py[step] != cp[step]:
            out.append(f"next state differs after {sorted(map(str, step))}: {py[step]} vs {cp[step]}")
    return out


def walk(T, n: int, seed: int) -> list:
    """States of a random walk of n legal joint steps from T.init."""
    rng = random.Random(seed)
    s, out = T.init, [T.init]
    for _ in range(n):
        steps = R.legal(T, s)
        if not steps:
            break
        s = R.apply_step(T, s, rng.choice(sorted(steps, key=lambda y: sorted(map(str, y)))))
        out.append(s)
    return out
