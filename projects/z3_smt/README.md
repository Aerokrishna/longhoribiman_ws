# z3_smt: joint-action task planner on Z3 (Boolean PDDL model)

Plans over the skill-silo domain [../../pddl/domains/bimanual_silos.pddl](../../pddl/domains/bimanual_silos.pddl).
Each step is a joint action A_t = (a_left, a_right): one silo per arm, an idle arm, or one bimanual silo that takes
both arms. The planner returns the plan with the fewest joint steps and proves that no shorter plan exists; ties are
broken by lockstep duration, then energy. Step-by-step description of the method: [METHOD.md](METHOD.md).

One of the three classical baselines of the alphabi planner, with [../cpsat](../cpsat) and
[../search_based](../search_based). The grounder, joint-step semantics, validator and CLI it uses are shared and live
in [../common](../common).

```bash
source ~/.venvs/armos_ws/bin/activate                   # z3-solver is installed here
python projects/z3_smt/run.py env2                      # fewest joint steps
python projects/z3_smt/run.py env2 --planner both       # Z3 vs the Dijkstra oracle: MATCH / MISMATCH
python projects/z3_smt/run.py env3 --objective duration # minimise the sum over steps of the longest action
python projects/z3_smt/run.py env2 --sequential         # baseline: one action per step
python projects/z3_smt/run.py all --planner both -v
```

Output: a per-step table (left ‖ right, silo labels) on stdout, and `out/<task>__smt__<objective>.{plan,json}`.
The `.plan` file is a sequential PDDL plan that VAL can read. The `.json` file holds the joint plan: labels in
`steps`, ground action names in `actions`. To run a plan in MuJoCo: `python sim/scripts/run_pddl_plan.py env2
--viewer` from the workspace root (it reads `out/` here by default).

| File | What |
|---|---|
| `smt_planner.py` | Invariants, the Boolean encoding (`Encoding`), incremental horizon search and lexicographic cost bounds (`plan`) |
| `run.py` | Command line (default `--planner smt`); the code is [../common/plan_cli.py](../common/plan_cli.py) |
| `out/` | Plans of env1–env3 for each objective, and the sequential baselines |

Used elsewhere: `common/problem.py` `solve()` (replanning in alphabi/exec, the stage 4 search), `alphabi/stage4/inc_planner.py`
(one encoding, many start states), `alphabi/benchmark/bench.py` (solver `z3`), `sim/scripts/run_pddl_plan.py --replan`.
