# bc: behaviour cloning of the CP-SAT teacher (stage 3)

Stage 3 of [plan_alphabi.md](../../../literature/ideas/plan_alphabi.md) on the minimal model of
[../../cpsat/METHOD.md](../../cpsat/METHOD.md). The full description (tasks, labels, data format, graph, network,
training, DAgger, results) is in [../METHOD.md](../METHOD.md). Environment: conda `dqn` (torch 2.14 on CPU, NumPy 2,
OR-Tools 9.12, z3-solver 5.3.2). The current model is `out/v1_r3/model.pt`; `out/v0/model.pt` is kept as the v0
baseline.

```bash
cd projects/alphabi/bc
PY=~/miniconda3/envs/dqn/bin/python
bash run_v1.sh                                             # v1: mix data, v1_r0, 3 DAgger rounds (run_v1c.sh: the resumed run)
$PY data.py --split train1 --per-family 2500 -j 10         # labels from CP-SAT → data/train1.jsonl
$PY data.py --split combo1 --per-family 40 --no-labels     # test splits: tasks + optimal costs only
$PY train.py --run overfit --overfit 64 --epochs 120 --batch 16 --lr 2e-3   # sanity: 100 % on 64 states
$PY train.py --run v1_r3 --eval-only --eval-splits val1 combo1 more1 val combo module more   # → out/v1_r3/eval.json
$PY dagger.py --model v1_r3 --round 4 --splits train1 train --tasks 600 -j 10
$PY showcase.py --run v1_r3                                # → SHOWCASE_v1_r3.md
```

| File | What |
|---|---|
| `tasks.py` | v0 task families (combinations of `common/generator.py` modules), v1 random "mix" compositions, and the splits |
| `data.py` | Teacher: CP-SAT optimal plan per task; at every state on it, every lexicographically optimal first joint step (steps → duration → energy, up to k) and the remaining optimal cost → `data/<split>.jsonl` |
| `graph.py` | Scene graph of a state (arms, regions, objects; 29 node features; 8 relations × 2 directions) and the (2, 4) slot encoding of a candidate joint step |
| `net.py` | Relational message passing + a scorer over the state's legal joint steps + a value head (1.70 M parameters) |
| `train.py` | Dataset cache (`data/cache_<split>.pkl`, rebuilt automatically), set-valued loss, training, validation, greedy rollouts in the minimal-model simulator |
| `dagger.py` | One DAgger round: the policy's visited states, labelled by CP-SAT → `data/dagger<round>.jsonl` |
| `showcase.py` | Per-family success, silo usage, example sequences → `SHOWCASE_<run>.md` |
| `run_v1.sh`, `run_v1c.sh`, `run_v1b.sh` | The v1 training schedules (run_v1c.sh produced v1_r3) |
| `bc_next_step.md` | Next step: decide whenever an arm is free, optimise online (start of stage 4) |
| `out/<run>/` | `log.jsonl` per run; `model.pt` for v0 and v1_r3; `showcase.json`; console logs in `out/logs/` |

The BC policy in MuJoCo: [../exec/policy_direct.py](../exec/policy_direct.py) (also [realtime_view.py](../exec/realtime_view.py), real time).

## What the policy sees and outputs

- **Input:** the scene graph of the current state and the goal (goal edges and "goal met" flags). No names, no poses.
  Reachability enters as `reach` edges from arm to region.
- **Output:** a probability over the state's **legal joint steps** (`model.legal`: one coupled silo, one action, or
  a non-conflicting pair on the two arms), plus the predicted remaining optimal steps. A step is scored from its two
  slots (left, right), each (kind, arm, object, target) embedded through the node embeddings, so the action space
  follows the graph. Greedy rollout = argmax, closed loop, one call per joint step.
- **Labels:** the set of all optimal first steps (often 1, up to 16 when choices are equivalent). Loss:
  −log Σ p(optimal steps).
