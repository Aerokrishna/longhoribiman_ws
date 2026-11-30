# search_based: Dijkstra over joint states (exact oracle)

Explicit uniform-cost search over the joint states of the grounded Boolean PDDL task, i.e. exact dynamic programming
with a visited set. It is the ground-truth baseline for small tasks and cross-checks the Z3 optimum. Step-by-step
description: [METHOD.md](METHOD.md).

```bash
source ~/.venvs/armos_ws/bin/activate
python projects/search_based/run.py env2                     # fewest joint steps, then duration, then energy
python projects/search_based/run.py env3 --objective duration
python projects/search_based/run.py all --planner both -v    # vs Z3: MATCH / MISMATCH (env1/env3 take minutes)
```

| File | What |
|---|---|
| `oracle.py` | `plan(task, objective, sequential, max_states)`: joint-step enumeration and Dijkstra on lexicographic cost tuples |
| `run.py` | Command line (default `--planner oracle`); the code is [../common/plan_cli.py](../common/plan_cli.py) |
| `out/` | Oracle plans of env1–env3 (`.plan` for VAL, `.json` with silo labels and stats) |
