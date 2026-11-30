# projects

Symbolic planners and a learned policy for long-horizon bimanual tasks over skill silos: given a world state, reach the
goal in as few joint steps (a_left, a_right) as possible.

| Folder | What | Method note |
|---|---|---|
| [alphabi/](alphabi) | **Main project.** Behaviour cloning of CP-SAT with a GNN (stage 3, done), MuJoCo execution, stage 4 parts, benchmark | [METHOD.md](alphabi/METHOD.md) |
| [cpsat/](cpsat) | Classical baseline 1: CP-SAT on the minimal multi-valued silo model; the BC teacher | [METHOD.md](cpsat/METHOD.md) |
| [z3_smt/](z3_smt) | Classical baseline 2: bounded SAT planning on Z3 over the Boolean PDDL model, optimal step count proved | [METHOD.md](z3_smt/METHOD.md) |
| [search_based/](search_based) | Classical baseline 3: Dijkstra over joint states, an exact oracle for small tasks | [METHOD.md](search_based/METHOD.md) |
| [common/](common) | Shared: PDDL grounder, joint-step semantics and validator, alphabi domain, problem utilities, task generator, planner CLI | [README.md](common/README.md) |
| [maple/](maple) | MAPLE-style RL over the silos (separate baseline, not maintained with the rest) | [maple.md](maple/maple.md) |

Dependencies point one way: `common` ← `z3_smt`, `search_based`, `cpsat` ← `alphabi`. The planners do not import
each other. `common/problem.py` imports Z3 only inside `solve()`, and `common/plan_cli.py` loads a planner only when
it is selected.

Environments: `~/.venvs/armos_ws` (MuJoCo, z3, torch), `~/.venvs/cpsat` (OR-Tools ≥ 9.15 + NumPy 2, z3), conda `dqn`
(BC training: torch, OR-Tools, z3).
