# alphabi: learned bimanual coordination on the minimal silo model

The main project. Stage 3 (behaviour cloning of the CP-SAT teacher with a GNN) is done. Stage 4 (expert iteration
with search on a stochastic simulator) is next. The three classical planners ([../z3_smt](../z3_smt),
[../search_based](../search_based), [../cpsat](../cpsat)) are its benchmarks. Plan:
[plan_alphabi.md](../../literature/ideas/plan_alphabi.md). Full description of the pipeline (tasks, teacher, data
format, scene graph, network, training, DAgger, execution, results): **[METHOD.md](METHOD.md)**.

| Folder | What |
|---|---|
| [bc/](bc) | Stage 3: task families and splits, CP-SAT labels, scene graph, GNN, training, DAgger, showcase ([bc/README.md](bc/README.md)) |
| [exec/](exec) | MuJoCo side: executor and Z3 + event replanning (`replan.py`), state read-back (`state.py`), scene maps (`smap.py`), perturbations (`perturb.py`), model steps straight to the skill silos and the scene straight to the model state (`silo_exec.py`, shared helpers in `policy_common.py`), the BC policy closed loop (`policy_direct.py`), the BC policy in real time with a 10 Hz monitor, tracking and preemption (`realtime_view.py`), a CP-SAT plan open loop (`view_cpsat.py`) |
| [stage4/](stage4) | Stochastic abstract simulator (`abstract.py`), Z3Replan and MCTS policies on it (`search.py`), Z3 from many start states (`inc_planner.py`), durations from MuJoCo (`calibrate.py` → `out/durations.json`, `out/costs.json`) |
| [benchmark/](benchmark) | `bench.py`: Z3 vs CP-SAT on env1–5, generated, new-seed and scaling tasks (`tasks/`, `out/bench/`, `out/summary.md`) |

Shared code in [../common](../common): `domain.pddl` (silo domain with containers), `problem.py` (grounded tasks from
any symbolic state), `generator.py` (composite tasks → `tasks/gen`), `pddl_ground.py`, `joint.py`.

Environments: BC in conda `dqn` (`~/miniconda3/envs/dqn/bin/python`: torch, NumPy 2, OR-Tools, z3); MuJoCo scripts in
`~/.venvs/armos_ws` (torch works there too); the benchmark in `~/.venvs/cpsat`.

```bash
# BC (from projects/alphabi/bc)
~/miniconda3/envs/dqn/bin/python train.py --run v1_r3 --eval-only --eval-splits val1 combo1 more1
# MuJoCo (from the workspace root)
~/.venvs/armos_ws/bin/python projects/alphabi/exec/policy_direct.py env2 --viewer                  # BC policy, closed loop
~/.venvs/armos_ws/bin/python projects/alphabi/exec/policy_direct.py env1 --viewer --perturb hand-at,right,mid:drop:h
~/.venvs/armos_ws/bin/python projects/alphabi/exec/realtime_view.py env1 --viewer --disturb "slip|h|0.30"   # real time
~/.venvs/armos_ws/bin/python projects/alphabi/exec/replan.py env4 --perturb 2:move:basket:b-l      # Z3 + replanning
~/.venvs/armos_ws/bin/python projects/alphabi/exec/view_cpsat.py env1 --viewer                     # CP-SAT plan
~/.venvs/armos_ws/bin/python projects/alphabi/stage4/calibrate.py                                  # durations from exec/out runs
# Benchmark
~/.venvs/cpsat/bin/python projects/alphabi/benchmark/bench.py run --budget 180 -j 4 && ~/.venvs/cpsat/bin/python projects/alphabi/benchmark/bench.py report
```

Scene and problem added for this project: `sim/envs/optimality_benchmark/env4_basket_push.{xml,yaml,map.json}`,
`pddl/tasks/env4_basket_push.pddl` (bar x, basket at b-r / bm / b-l, handover point mid, shared region md).

## Limits

- Perturbed objects land on existing regions only (no regions made on the fly).
- Static facts come from the problem file (minus blocked reachability). They are not recomputed from geometry when a
  body that carries regions (a tray) moves.
- Lockstep execution. Failure rates in the abstract simulator are assumptions; only the durations are measured.
