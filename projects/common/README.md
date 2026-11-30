# common: shared symbolic core

Used by every planner and by alphabi. No solver is imported at module level: `problem.solve()` imports the Z3 planner
only when called.

| File | What | Used by |
|---|---|---|
| `pddl_ground.py` | Parser for the PDDL subset (STRIPS, typing, negative preconditions, `=`, action costs) and grounder: compiles statics away, keeps actions reachable in the delete relaxation, merges duplicates | everything |
| `joint.py` | Joint steps A_t = (a_left, a_right): arm slots, interference table, silo labels (σ2, σ6), step / plan cost, lifted validator (both orders per step), plan printing and `.plan` output | z3_smt, search_based, cpsat/check.py, alphabi |
| `plan_cli.py` | Command line of the two Boolean-PDDL planners (`z3_smt/run.py`, `search_based/run.py`): plans, validates, writes `<planner>/out/*.{plan,json}`, `--planner both` cross-checks | z3_smt, search_based |
| `domain.pddl` | The alphabi silo domain: `pddl/domains/bimanual_silos.pddl` plus containers (`release-into-container`, no grasp on a container) | problem.py, cpsat/check.py |
| `problem.py` | Grounded tasks from any symbolic state (state + the problem's statics, minus blocked reachability); derived fluents (handempty, free, clear, sealed); `solve()` (Z3) | cpsat, alphabi, maple |
| `generator.py` | Composite abstract tasks from modules (rearrange, tray, drawer, basket, heavy) → `tasks/gen/` | alphabi/bc/tasks.py, alphabi/benchmark |
| `tasks/gen/` | 18 generated tasks + `index.jsonl`; generation logs in `tasks/logs/` | alphabi/benchmark (`gen` set) |

```bash
~/.venvs/cpsat/bin/python projects/common/generator.py --per-family 3     # tasks/gen (T* by Z3)
```
