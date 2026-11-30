# alphabi: a learned bimanual coordination policy (behaviour cloning of CP-SAT, toward expert iteration)

This note describes the alphabi pipeline as it stands after stage 3 of
[plan_alphabi.md](../../literature/ideas/plan_alphabi.md). It covers how training tasks are generated, how the CP-SAT
teacher labels them, the data format, the scene graph the network reads, the network, training and DAgger, greedy
rollouts, and closed-loop execution in MuJoCo. It ends with the stage 4 parts already in place and how the three
classical planners serve as benchmarks.

| Stage | Where | Status |
|---|---|---|
| 1. Minimal silo model (state `loc / hold / ee / q`, 8 operators) | [../cpsat/model.py](../cpsat/model.py) | done |
| 2. Optimal planner on it (CP-SAT) | [../cpsat](../cpsat/METHOD.md) | done; the BC teacher |
| 3. Behaviour cloning with a GNN | [bc/](bc) | done: v1_r3 |
| 4. Expert iteration with search, on a stochastic simulator | [stage4/](stage4) | parts exist (abstract simulator, MCTS, durations) |
| Benchmarks: Z3, Dijkstra, CP-SAT | [benchmark/](benchmark), [../z3_smt](../z3_smt/METHOD.md), [../search_based](../search_based/METHOD.md) | Z3 vs CP-SAT done |

## Summary

- **Task:** reach a symbolic goal (items at places, trays lifted or carried, drawers closed, heavy items pushed) with
  two arms, in the fewest joint steps. A joint step is one action per arm, or one coupled action on both.
- **Teacher:** CP-SAT on the minimal model gives the optimal plan of each generated task. At every state on that plan,
  it also lists **every** lexicographically optimal first joint step (steps → duration → energy, up to 16).
- **Policy:** a relational GNN over a **scene graph** of the state (arms, regions, objects; 29 node features; 8
  relations × 2 directions). It scores **every legal joint step** of the state from node embeddings, so the action
  space follows the graph, and it has a value head that predicts the remaining optimal steps. 1.70 M parameters.
- **Training:** set-valued cross-entropy, −log Σ_{y optimal} p(y), on 35k teacher states (v0 + v1 tasks), then 3
  DAgger rounds that add 18.7k states visited by the policy itself.
- **Result (v1_r3, greedy, mask on revisited states):** 382/382 tasks solved across all test splits, 2.8–11.9 % more
  steps than optimal, ~5 ms per decision (CP-SAT: 0.3–20 s per task). Closed loop in MuJoCo: env1, env2, env4 and env5
  succeed, and it recovers when an item is taken from a hand. env3 fails because the arms cross, a constraint the model
  does not have.

## Layout

```
alphabi/
  bc/          stage 3: tasks.py, data.py, graph.py, net.py, train.py, dagger.py, showcase.py, data/, out/
  exec/        MuJoCo side: replan.py (executor + Z3 replanning), state.py, smap.py, perturb.py,
               silo_exec.py (model step -> silos, scene -> model state), policy_common.py,
               policy_direct.py (BC policy closed loop), realtime_view.py (real time),
               view_cpsat.py (CP-SAT plan open loop)
  stage4/      abstract.py (stochastic simulator), search.py (Z3Replan, MCTS), inc_planner.py, calibrate.py
  benchmark/   bench.py: Z3 vs CP-SAT on env1-5, generated and scaling tasks
../common/     shared: domain.pddl, problem.py, generator.py (+ tasks/gen), pddl_ground.py, joint.py
../cpsat/      the minimal model and CP-SAT planner used as teacher
```

## Pipeline

```
common/generator.py modules ──► bc/tasks.py families / random "mix" compositions        ① tasks
        │  PDDL problem text
        ▼
cpsat/model.py convert() ──► Model (loc, hold, ee, q + static data)                      ② state
        │
        ▼
cpsat/planner.py plan() + first_steps() ──► data/<split>.jsonl                          ③ labels
        │
        ▼
bc/graph.py encode() + slots() ──► node features, typed edges, (2,4) slots per legal step  ④ graph
        │
        ▼
bc/net.py Net ──► score per legal joint step + value                                    ⑤ network
        │  bc/train.py (set-valued NLL + value MSE)                                     ⑥ training
        │  bc/dagger.py (label the policy's own states, retrain) ×3                     ⑦ DAgger
        ▼
greedy rollout in the minimal model (train.act / rollout)                               ⑧ inference
        │
        ▼
exec/policy_direct.py: MuJoCo observe → model state → act → skill silos                ⑨ execution
```

---

## ① Tasks: `common/generator.py`, `bc/tasks.py`

Tasks are composed from **modules**. Each module adds objects, regions, reachability facts and goal atoms to a shared
table with a left side (L), a right side (R) and a middle (M).

| Module | Adds | Goal |
|---|---|---|
| rearrange k | k items, each on one side | each item at a surface the other arm reaches, or a shared one (crossing needs a handover or a shared surface) |
| tray k | a two-handed tray with openings and two handles; k items | items in the tray, then the tray lifted (or carried to another spot, v1) |
| drawer k | a self-closing drawer (handle, open position, inside) | an item inside and the drawer closed; one arm holds it open (σ6) while the other places |
| basket k | a pushable container on one side, k items | items in the basket, which may first have to be pushed into reach |
| heavy | an item too heavy to grasp, with a push path | the item at the end of the path (σ9) |
| box (v1) | a two-handed box, 2–3 spots | carried with both hands to another spot |

**v0 families** (fixed compositions, base table from `common/generator.py`):

| Split | Families | Seeds | Tests |
|---|---|---|---|
| train / val | r2 r3 r4, rb (rearrange 2 + basket), rh (+ heavy), bt (basket + tray), t2, bh (basket 2 + heavy) | 0… / 50 000… | in distribution |
| more | r6, r8, rb4 (rearrange 4 + basket 2), t3 | 60 000… | more items |
| combo | rbht (rearrange + basket + heavy + tray) | 70 000… | an unseen combination of known modules |
| module | rd (rearrange + drawer), td (tray + drawer) | 80 000… | a module never seen in v0 training |

**v1 "mix" tasks** (`tasks.build_mix`): a varied table (1–4 surfaces per side, 0–3 shared ones, a handover point with
p = 0.85) and a random composition of 1–3 of the six modules with at most 5 items. Trays and boxes stand at **spots**:
lift in place, or carry with both hands to another spot, with any contents riding along.

| Split | Content | Seeds |
|---|---|---|
| train1 / val1 | mix: 1–3 modules, ≤ 5 items | 100 000… / 150 000… |
| combo1 | mix5: all six modules in one task (never in training) | 170 000… |
| more1 | mixbig: 6–7 items | 160 000… |

v1 training includes drawers, so `module` is no longer held out for v1. `combo1` and `more1` are the
out-of-distribution tests for v1. No task appears twice across splits: `data.py` deduplicates by `generator.key`, a
hash of init and goal.

## ② State and legal joint steps: `cpsat/model.py`

The policy acts in the **minimal model** of stage 1, the same model CP-SAT plans in
([cpsat/METHOD.md ①](../cpsat/METHOD.md)):

| Variable | Meaning | Values |
|---|---|---|
| `loc[o]` | where object o is | a region, a container/tray, `hand`, `up@<spot>` (a tray in the air) |
| `hold[a]` | what arm a grips | none, an item, a tray, a drawer |
| `ee[a]` | where arm a's hand is | a region it reaches |
| `q[d]` | drawer joint | `open`, `closed` |

Operators: `move`, `joint` (open/close a drawer), `grasp`, `release`, `letgo`, `carry` (both arms, up or to a spot),
`handover`, `push`. **`model.legal(M, s)`** lists every legal joint step in s: each coupled action, each single-arm
action alone, and each left/right pair that is valid in both orders with the same result (the planner's lockstep
semantics). The policy chooses only among these, so preconditions are never learned. They act as a mask.

## ③ Teacher labels: `bc/data.py` (and `cpsat/planner.py`)

For each task:

1. `model.convert(parse_problem(pddl), keep_retrievable=True)`, then `planner.plan(M)`: the optimal plan. Tasks whose
   step count, duration and energy are not all **proved** optimal are skipped.
2. Walk the plan. At each state s_t, the remaining plan is optimal, so its costs (T_t, D_t, E_t) bound the rest.
   `planner.first_steps(M with init s_t, T_t, D_t, E_t, k=16)` asks CP-SAT for a plan with exactly those costs,
   records its first joint step, adds a clause excluding it, and repeats until infeasible (`complete = true`) or until
   k or the budget is reached. The plan's own step is always added.
3. Write one JSON line per task.

**Record format** (`data/<split>.jsonl`, one task per line):

```json
{"task": "mix-150005", "family": "h1+r1", "seed": 150005, "key": "76cef85cb361",
 "T": 6, "D": 13, "E": 18, "items": 2, "time": 0.52,
 "pddl": ";; generated by ...\n(define (problem mix-150005) ... (:goal (and (at o1 l1) (at heavy1 heavy1-to1))))",
 "states": [
   {"t": 0,
    "state": {"loc": {"o1": "r2", "heavy1": "heavy1-from1"},
              "hold": {"left": null, "right": null},
              "ee": {"left": "home-l", "right": "home-r"}, "q": {}},
    "labels": [[["move", ["left"], null, "heavy1-from1"], ["move", ["right"], null, "r2"]]],
    "complete": true,
    "ctg": [6, 13, 18]},
   ...]}
```

- `labels`: the set of optimal first joint steps. A step is a list of actions `[kind, arms, obj, target]`.
- `ctg`: the remaining optimal (steps, duration, energy) from that state, the value target.
- Test splits are written with `--no-labels`: task, T\*, D\*, E\* and the PDDL only, for rollouts.

| File | Tasks | Labelled states | Mean T (max) | Items | Labels per state (mean / max) |
|---|---|---|---|---|---|
| train (v0) | 826 | 9,700 | 11.7 (18) | 2–4 | 1.64 / 12 |
| val (v0) | 71 | 876 | 12.3 (18) | 2–4 | 1.68 / 12 |
| train1 (v1) | 2,061 | 25,382 | 12.3 (27) | 1–5 | 1.57 / 16 |
| val1 (v1) | 125 | 1,517 | 12.1 (22) | 1–5 | 1.53 / 14 |
| dagger1 / 2 / 3 | 981 / 648 / 490 | 9,069 / 5,591 / 4,008 | 13 (26) | 1–5 | 1.45 / 16 |
| more / combo / module (v0 tests) | 71 / 27 / 46 | — | 18.8 / 18.3 / 12.7 | 3–8 | — |
| more1 / combo1 (v1 tests) | 23 / 19 | — | 20.0 / 23.7 | 5–7 | — |

Checks: every teacher label is in `model.legal` (0 mismatches over all splits), and the plan's own step is always
among the labels.

## ④ Scene graph: `bc/graph.py`

**Nodes:** the two arms, every region a hand can be at (including a drawer's open position and the spots of
two-handed objects), and every object. Node **names never enter the features**, so the network sees structure, not
identities, and the same weights apply to any scene. The val1 example above has 13 nodes (2 arms, 9 regions, 2 objects) and 24 legal joint
steps at the start.

**Node features (F = 29):**

| Group | Size | Values |
|---|---|---|
| Type | 7 | arm, item, heavy, container, tray (any two-handed object), drawer, region |
| Region kind | 9 | home, surface, drawer inside, tray opening, drawer handle, tray handle, handover point (air), open position, spot |
| Arm side | 2 | left, right |
| Dynamic | 11 | arm holds an item · arm holds a body · object in hand · object in the air · has a goal · goal met · drawer open · drawer must end closed · place occupied · place reachable now (drawer open / tray down) · goal is "in the air" |

**Edges:** 8 relations, each also added reversed as its own relation (R = 16):

| Relation | From → to | Static / dynamic |
|---|---|---|
| `loc` | object → place it is in/on | dynamic |
| `hold` | arm → object it grips | dynamic |
| `ee` | arm → region the hand is at | dynamic |
| `reach` | arm → region it can reach | static (from `reachable`) |
| `goal` | object → goal place | static |
| `part` | region → object/spot it belongs to (opening, handle, inside, open position) | static |
| `push` | region → region along a push path | static |
| `access` | region → container reached there (where the container stands now) | dynamic |

**Candidate joint step → slots** (`slots()`): a (2, 4) integer array, one row per arm (left, right), each
`(kind, arm node, object node, target node)` with −1 for none. The 12 slot kinds are idle, move, joint-open,
joint-closed, grasp, release, letgo, push, give, receive, carry-up and carry-to. A handover fills both rows (give /
receive, the item, the point), and so does a carry (both arms, the object, up or the target spot). A move records the
carried item as its object.

## ⑤ Network: `bc/net.py`

```
h⁰ = Linear(29 → 128)(x)
for ℓ = 1..5:                                        relational message passing
    m_r(v) = mean_{u →_r v} W_r^ℓ h(u)               one weight matrix per relation (16), no bias
    h ← LayerNorm(h + MLP([h, Σ_r m_r]))             MLP: 256 → 128 → 128
g = mean_v h(v)                                       graph embedding

policy, for each legal step y with slots (left, right):
    e_slot = E_kind[kind] + A·h(arm) + O·h(object) + T·h(target)      absent node → zero vector
    score(y) = MLP([e_left, e_right, g])                                384 → 128 → 128 → 1
    p(y | s) = softmax over the legal steps of s only
value:  V(s) = MLP(g)   → remaining optimal steps / 20
```

- Pointer-style slot embeddings: actions are expressed through node embeddings, so the same weights work for any
  number of objects and regions, and illegal steps never get probability mass.
- Parameters: 1,696,130 (hidden 128, 5 layers). One forward pass on one state takes 3–6 ms on one CPU thread.

## ⑥ Training: `bc/train.py`

- **Samples** (`samples(split)`): for each labelled state, the graph, the slots of **all** legal steps, a boolean mask
  of which are optimal, and `ctg[0]`. They are cached in `data/cache_<split>.pkl`, which is rebuilt automatically when
  the `.jsonl` is newer or the cache is missing.
- **Batching** (`collate`): graphs are concatenated with node-index offsets, and candidates carry their graph id.
- **Loss per state:** `−log Σ_{y ∈ optimal} p(y) + 0.5 · (V(s) − ctg/20)²`. The policy term is a segment
  log-sum-exp over each state's candidates. It rewards putting mass on any optimal step, since equivalent choices are
  common.
- **Optimiser:** AdamW (weight decay 1e-4), OneCycle LR, gradient clip 1.0, batch 64, `torch.set_flush_denormal`
  (without it, CPU epochs slow down 5× over time).
- **Metrics per epoch:** train/val NLL, top-1 accuracy (the argmax is an optimal step), value MAE in steps, and every
  `--eval-every` epochs greedy rollouts on the eval splits (⑧).
- **Sanity check:** overfitting 64 states reaches 100 % top-1 by epoch 80.

**Schedule that produced v1_r3** (`bc/run_v1.sh`, then `bc/run_v1c.sh`):

| Run | Init | Data | Epochs, LR |
|---|---|---|---|
| v0 | scratch | train | 30, 1e-3 |
| v1_r0 | scratch | train + train1 | 19 of 30 (stopped: CPU slowdown), 1e-3 |
| v1_r0c | v1_r0 | train + train1 | +11, 5e-4 (val split val1) |
| v1_r1 / r2 / r3 | previous | + dagger1 / + dagger2 / + dagger3 | 12 each, 5e-4 |

Only `out/v0/model.pt` and `out/v1_r3/model.pt` are kept. Every run's `log.jsonl` stays in `bc/out/<run>/`, and the
console logs are in `bc/out/logs/`.

## ⑦ DAgger: `bc/dagger.py`

1. Roll out the current policy greedily on 600 random tasks each of train1 and train.
2. Collect the distinct non-goal states it visits that are not already in any data file.
3. Label each with the teacher from that state: CP-SAT plan, then `first_steps` with its costs (same as ③).
4. Write `data/dagger<round>.jsonl` (same format, one record per task with its new states) and fine-tune on all data
   so far.

Rounds 1–3 added 9,069 / 5,591 / 4,008 states. The number shrinks as the policy leaves the teacher's distribution
less often.

## ⑧ Inference: greedy rollout, `train.act`, `train.rollout`

```
s = M.init
while goal not met and steps < 2·T* + 10:
    legal = model.legal(M, s);  if empty → dead end
    y = argmax_y score(y)       (optionally: mask steps whose successor is a state already visited, unless all are)
    s = apply_step(M, s, y)
```

Reported per split: success rate, fraction with T\* steps (optimal), extra steps over T\*, dead ends, and ms per
decision. The visited-state mask (`avoid=` in `act`) removes the remaining failures, which are all 2-cycles (grasp ↔
release, grasp ↔ letgo of a tray). `rollout()` in train.py does not use it yet. `policy_direct.py` does.

## ⑨ Closed loop in MuJoCo: `exec/policy_direct.py`

The script runs in the `armos_ws` venv (NumPy 1.x for ROS pinocchio; torch works there). No plan is made, and no PDDL
action is used: the minimal model is built once from the task file (objects, static facts, goal; `silo_exec.task_model`)
and rebuilt only when a node is added (a loose item) or a reach is blocked. At each decision:

1. **Observe.** `exec/silo_exec.observe` reads the model state straight from the scene: `hold` from finger contacts,
   `loc` from container bounding boxes, region sites and spots (`up@spot` when lifted), `q` from the drawer joint. The
   hands' nodes `ee` come from the last prediction (arms are not perturbed); a hand on an open drawer's handle is at
   the drawer's open node.
2. **Act.** One forward pass over the legal steps (5–30 ms). Steps that return to a visited state, end with the arms
   crossed, or go to a node the scene map does not have are masked. The visited set is cleared on events.
3. **Execute.** `silo_exec.SiloExecutor` turns each model action into skill silos (move σ1 / two moves σ2, grasp and
   release σ3, insert σ7, joint σ8, carry σ4 as lift, carry over, set down, handover σ5, push σ9, Hold σ6 for an idle
   arm on a body), with poses from the live scene through the `exec/smap.py` map. Closing a drawer by hand, which
   has no PDDL action, runs too.
4. **Compare.** The scene is read again and compared with `model.apply_step`'s prediction; a difference, a timeout
   or a perturbation is an event. Then go back to 2.

A perturbation (`--perturb hand-at,right,mid:drop:h`, `exec/perturb.py`) or a failed skill needs no replanning,
because the next decision starts from what the scene shows. `realtime_view.py` (independent arms, 10 Hz monitor,
tracking, preemption) uses the same executor and observer.

---

## Results

**Symbolic rollouts** (first 60 tasks per split, success / optimal):

| Run | val1 | combo1 | more1 | val | combo | module | more |
|---|---|---|---|---|---|---|---|
| v0 | — | — | — | 1.00 / .98 | .41 / .33 | 0 / 0 | .75 / .57 |
| v1_r0 (ep 20) | .95 / .82 | .79 / .32 | .83 / .65 | 1.00 / .93 | 1.00 / .78 | 1.00 / .93 | 1.00 / .85 |
| v1_r0c | .95 / .88 | 1.00 / .42 | .96 / .52 | 1.00 / .97 | 1.00 / .85 | 1.00 / .89 | .98 / .78 |
| v1_r1 | .98 / .90 | 1.00 / .47 | 1.00 / .61 | 1.00 / .97 | 1.00 / .85 | 1.00 / .89 | 1.00 / .82 |
| v1_r2 | 1.00 / .93 | .95 / .63 | .96 / .61 | 1.00 / .97 | 1.00 / .81 | 1.00 / .96 | 1.00 / .78 |
| v1_r3 | .97 / .92 | 1.00 / .68 | .87 / .52 | 1.00 / .98 | 1.00 / .81 | 1.00 / .91 | .98 / .78 |

- **v0 → v1:** v0 (fixed families) failed the unseen combination and the drawer module. Random compositions and a
  varied table (v1) fixed both.
- **v1_r3 on all tasks with the visited-state mask: 382/382.** val1 125/125 (+2.8 % steps), combo1 19/19 (+2.8 %),
  more1 23/23 (+11.9 %), val 71/71, combo 27/27, module 46/46, more 71/71.
- **Silos used:** σ1–σ6 and σ9 all appear in policy rollouts (σ4 lift/carry, σ5 handover, σ6 hold a drawer, σ9 push).
  The generator has no σ7 insert. Per-family tables and ten example sequences: [bc/SHOWCASE_v1_r3.md](bc/SHOWCASE_v1_r3.md).
- **Speed:** ~5 ms per decision, against 0.3–20 s per task for CP-SAT and up to 180 s for Z3.

**MuJoCo, closed loop:**

| Env | Policy | CP-SAT T\* | MuJoCo |
|---|---|---|---|
| env1 long horizon | 18 steps | 18 | success |
| env2 tray lift | 7 | 7 | success; also with the item taken from the hand after step 3 (re-grasps, 10 steps) |
| env4 basket push | 6 | 4 | success; with the basket moved after step 2 it reacts correctly, but the push fails physically |
| env5 basket relay | 6 | 4 | success |
| env3 optimality | 19 (wanders) | 12 | fails: the arms end up crossed (left m3, right m2) and both grasps fail. The model has no arm-crossing rule |

## Stage 4 parts already in place

- **`stage4/abstract.py` — stochastic abstract simulator.** Symbolic successors over a PDDL grounding, with
  per-schema durations ~ N(mean, sd) measured in MuJoCo (`stage4/out/durations.json`) and failure probabilities set
  per experiment (retry, or a handover drop).
- **`stage4/calibrate.py`.** Builds `durations.json` and `costs.json` (0.5 s ticks) from the `exec/replan.py` run logs
  in `exec/out/`.
- **`stage4/search.py`.** Two policies: `Z3Replan` (follow the plan, replan when the observation differs) and `MCTS`
  (PUCT over joint steps, with the Z3 cost-to-go as leaf value and the Z3 next step as prior), on the abstract
  simulator.
- **`stage4/inc_planner.py`.** Z3 queried from many start states on one encoding, plus top-k alternative first steps.
- **`exec/replan.py`.** Z3 planning with event-triggered replanning in MuJoCo, the "planner + replanning" baseline of
  stage 4.

Still to do for stage 4 ([plan_alphabi.md](../../literature/ideas/plan_alphabi.md#stage-4-expert-iteration-with-mcts),
[bc/bc_next_step.md](bc/bc_next_step.md)): port the abstract simulator to the minimal model, decide whenever an arm
becomes free (asynchronous), use the BC network as prior and value in search (Gumbel AlphaZero), and train on the
search targets.

## Benchmarks: validating the alphabi planner against the three classical planners

| Planner | Model | Guarantee | Scale (this repo) | Role |
|---|---|---|---|---|
| [search_based](../search_based/METHOD.md) Dijkstra | Boolean PDDL, explicit states | exact optimum (lexicographic) | ≤ 3 items (env3: 2M states, 582 s) | ground truth on small tasks |
| [z3_smt](../z3_smt/METHOD.md) | Boolean PDDL, SAT | optimal T\*, proved by UNSAT | 59/71 benchmark tasks, fails from 6–7 items | proved-optimal reference |
| [cpsat](../cpsat/METHOD.md) | minimal model, CP-SAT | optimal, proved | 71/71, up to 10 items | the BC teacher; strongest baseline |
| alphabi BC policy | minimal model, GNN | none (greedy) | 382/382 test tasks, ~5 ms/decision | the planner under test |

`benchmark/bench.py` runs Z3 and CP-SAT (cp1, cp1k, cp8) on env1–5, the 18 generated tasks in `common/tasks/gen`, 30
new seeds and the rearrange scaling set (`benchmark/tasks/`). Results are in `benchmark/out/bench/`, with the table in
[benchmark/out/summary.md](benchmark/out/summary.md). Adding the oracle and the BC policy as further solvers on the
same task sets is the next step for a single comparison table.

## Which script does what

| Step | What | Where |
|---|---|---|
| ① | Modules, base table, PDDL output | [../common/generator.py](../common/generator.py) |
| ① | v0 families, v1 mix tasks, splits | [bc/tasks.py](bc/tasks.py) |
| ② | Minimal model, `legal`, `apply_step`, JSON (de)serialisation | [../cpsat/model.py](../cpsat/model.py) |
| ③ | Teacher: optimal plan, all optimal first steps, `.jsonl` | [bc/data.py](bc/data.py), [../cpsat/planner.py](../cpsat/planner.py) `first_steps` |
| ④ | Scene graph features, edges, step slots | [bc/graph.py](bc/graph.py) |
| ⑤ | GNN encoder, step scorer, value head | [bc/net.py](bc/net.py) |
| ⑥, ⑧ | Cache, loss, training, greedy rollouts, evaluation | [bc/train.py](bc/train.py) |
| ⑦ | DAgger round | [bc/dagger.py](bc/dagger.py) |
| — | Per-family report and example sequences | [bc/showcase.py](bc/showcase.py) → `bc/SHOWCASE_<run>.md` |
| ⑨ | BC policy in MuJoCo | [exec/policy_direct.py](exec/policy_direct.py), [exec/silo_exec.py](exec/silo_exec.py), [exec/policy_common.py](exec/policy_common.py), [exec/state.py](exec/state.py), [exec/smap.py](exec/smap.py), [exec/perturb.py](exec/perturb.py) |
| — | CP-SAT plan in MuJoCo | [exec/view_cpsat.py](exec/view_cpsat.py) |
| — | Benchmark Z3 vs CP-SAT | [benchmark/bench.py](benchmark/bench.py) |

## Limitations

- **Lockstep and step count.** The policy imitates a steps-first objective and ignores durations. It is not optimised
  for makespan (see [bc/bc_next_step.md](bc/bc_next_step.md)).
- **Feasibility by hand.** `reach`, push paths and handover points are still problem facts, not computed from geometry.
  No arm-crossing or collision rule exists, which is why env3 fails.
- **Greedy decoding.** Without the visited-state mask, 7 tasks loop in 2-cycles. There is no lookahead.
- **Executor geometry from the PDDL runner.** The policy runners no longer use PDDL actions, but `silo_exec` still
  imports `Grounding` (scene map → poses, contact checks) and its motion constants from `sim/scripts/run_pddl_plan.py`.

## Reproduce

```bash
PY=~/miniconda3/envs/dqn/bin/python            # torch, NumPy 2, OR-Tools, z3-solver
cd projects/alphabi/bc
$PY data.py --split train1 --per-family 2500 -j 10          # teacher labels (see run_v1.sh for all splits)
$PY train.py --run v1_r0 --train-splits train train1 --val-split val1 --epochs 30
$PY dagger.py --model v1_r0 --round 1 --splits train1 train --tasks 600 -j 10
bash run_v1c.sh                                               # the exact v1_r0c → v1_r3 schedule
$PY train.py --run v1_r3 --eval-only --eval-splits val1 combo1 more1 val combo module more

cd ../../..                                                    # workspace root, simulator venv
~/.venvs/armos_ws/bin/python projects/alphabi/exec/policy_direct.py env2 --viewer
~/.venvs/armos_ws/bin/python projects/alphabi/exec/policy_direct.py env1 --viewer --perturb hand-at,right,mid:drop:h
~/.venvs/cpsat/bin/python projects/alphabi/benchmark/bench.py report
```
