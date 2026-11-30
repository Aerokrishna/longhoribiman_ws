# MAPLE on the bimanual skill silos

**Question.** Does a MAPLE-style hierarchical RL policy over the skill silos (a task head picks the primitive, a
parameter head instantiates it, trained with SAC and an affordance reward) beat the existing **Z3 planner with
event-triggered replanning** ([../alphabi/exec/replan.py](../alphabi/exec/replan.py)), and on which axis?

Reference: Nasiriany, Liu, Zhu, *Augmenting RL with Behavior Primitives for Diverse Manipulation Tasks* (MAPLE,
ICRA 2022).

**Expectation (from the 2026-11-03 MCTS vs Z3 no-go).** On tasks that the PDDL model describes exactly, Z3 matches or
beats RL. RL should win where the hard part is outside the symbolic model:
- **Geometry-dependent choices.** Which strategy, and its continuous θ (handover pose, push distance), given the
  actual layout.
- **Enabler behaviours.** An action whose only value is a side effect (pull a tray to bring an item into reach), which
  the PDDL vocabulary does not contain.
- **Test-time cost.** The policy is amortised over instances; Z3 is solved again at every replan.

The three tasks are chosen to test those, with one in-vocabulary control.

---

## 1. Bimanual MAPLE, kept minimal

**Decisions.** One primitive per decision. The arm is part of the primitive type. The idle arm holds its last
commanded pose (σ6 implicit; the impedance controller tracks its last target). No parallel joint actions in v1.

**Primitive library** (d_A = max d_a = 7; the parameter head outputs 7 numbers in [-1, 1], truncated to d_a of the
chosen type and scaled to that type's bounds):

| type | silos | params | d_a | what it does |
|---|---|---|---|---|
| reach_{L,R} | σ1 | x, y, z | 3 | up to hover height, across, down to (x, y, z); keeps the hand orientation and the gripper (carries a held item) |
| grasp_{L,R} | σ3 + σ1 | x, y, z, ψ | 4 | open, hover above (x, y) top-down with closing axis at yaw ψ, down, close, lift 10 cm |
| push_{L,R} | σ3 + σ1 + σ9 | x, y, z, ψ, δx, δy, δz | 7 | close, hover, down to the start, push by δ, back off, up, open |
| release_{L,R} | σ3 + σ1 | — | 0 | open, retreat 8 cm up |
| pull_{L,R} | σ8 | δx, δy, δz | 3 | straight TCP translation (drawers); gripper unchanged |
| atomic_{L,R} | σ8 + σ3 | δx, δy, δz, δψ, grip | 5 | 0.5 s small move (≤ 5 cm, ≤ 0.3 rad) and gripper command: fills gaps the other primitives miss |
| handover_{L→R, R→L} | σ5 | x, y, z | 3 | giver carries to (x, y, z); receiver grasps the item's other half; giver lets go and backs off |
| lift_both | σ4 | δz | 1 | both hands move the jointly held object |

A task enables a subset of the types (T1: no pull, no lift_both). A primitive whose precondition cannot hold (a
handover with an empty giver hand, a lift_both without two grasps) is a no-op that costs 0.5 s.

**Observation.** A flat vector, privileged state: per arm, TCP position, hand rotation (6D), finger opening, holding
flags per object, object − TCP vectors; per object, position and rotation (6D); the fraction of the time budget left.

**Reward.** MAPLE's robosuite form, adapted to primitives of varying duration:
- A staged dense task reward r_stage(s) ∈ [0, 1] (reach, grasp, lift/carry, success) is integrated over the
  primitive's sim time in *atomic units* of 0.5 s (MAPLE's atomic step), sampled every 0.1 s.
- On success the episode ends with a bonus equal to the atomic units left in the budget (as if the agent sat in the
  success state, as in robosuite's fixed-horizon episodes).
- Plus λ·(s_aff(s, x; a) − 1) per decision (a penalty in [−λ, 0]), with MAPLE's affordance
  s_aff = max_{p ∈ P} 1 − tanh(max(‖x_reach − p‖ − τ, 0)), keypoints P per (type, arm) from the task (graspable
  objects for grasp, pushable objects for push, targets for reach, the handover zone for handover); 1 for release and
  atomic; 0 when a type has no keypoint.
- Episode budget in sim seconds (MAPLE: 150 atomic steps); the episode also ends if an object falls off the table.

**Algorithm.** SAC with MAPLE's hierarchical policy (Algorithm 1 of the paper):
- Task policy π_tsk(a | s): categorical over the enabled types.
- Parameter policy π_p(x | s, a): one sub-network per type, tanh-Gaussian over d_A, truncated to d_a.
- Twin critics Q(s, a, x) on [s, one-hot(a), x masked to d_a]; target networks.
- Losses as in the paper (critic, task policy, parameter policy), with the expectation over the discrete type taken
  exactly over all types (lower variance than sampling it).
- Automatic entropy tuning: task target 0.5·log k, parameter target −d_a per type (MAPLE also raises them during
  the first 600k atomic steps; off here, see §7).
- Hyperparameters from MAPLE's Table I (256-256 MLPs, Adam, batch 1024, γ 0.99, τ 1e-3, reward scale 5, λ_aff 3),
  except the learning rate (see §6).
- Own minimal PyTorch implementation on CPU (MAPLE's rlkit code has old dependencies). Asynchronous MuJoCo workers
  (one process each) feed a single learner.

---

## 2. Three tasks, one advantage each

| task | horizon | what makes it hard | expected winner |
|---|---|---|---|
| **T1 Basket relay** (scene env4_basket_push): bar on the right (right arm only); basket at b-r, bm or b-l (± 2 cm) | 3–8 | Strategy depends on where the basket is: direct place, handover at θ, or the left arm pushes the basket into the right arm's reach. θ is continuous | RL ≈ Z3 with calibrated costs on success; RL may win on makespan through θ |
| **T2 Drawer + tray** (subset of env1): self-closing drawer (one arm pulls and holds while the other places a cube), then two cubes onto the tray and lift_both | 12–18 | Long horizon and coordination (hold while the other arm acts) | **Z3 (control)**: shows where RL is not needed |
| **T3 Tray pull (enabler)**: an item on a tray, out of the grasp reach of both arms; the tray's handle is reachable only by L, the basket only by R | 6–10 | The pull gets no direct reward, only a side effect (the item comes into reach). Z3 has no operator for it | RL > Z3 |

All tasks randomise poses (and later friction / mass), so outcomes are stochastic and closed-loop control matters.

---

## 3. Baseline: Z3 + event-triggered replanning

[../alphabi/exec/replan.py](../alphabi/exec/replan.py)'s loop on the same sampled initial states:
- Z3 plans on the symbolic state observed from MuJoCo; the plan runs one joint step at a time with the silos; replan
  when the observed state differs from the prediction, a skill times out, or the plan runs out.
- Objectives: fewest steps, and expected duration with the calibrated costs (out/costs.json), the stronger of the two.
- T1 and T2 run as-is. T3: twice, as-is (no plan exists without a pull-tray operator) and with a hand-added
  `pull-tray` operator, to price the domain engineering Z3 needs.
- Advantage of Z3 to keep in mind: its plans use lockstep joint steps (both arms act at once), while MAPLE v1 is one
  arm at a time.

Also: **scripted recipes** per task (the env's correctness test and an upper bound on success).

---

## 4. Metrics

- Success rate; makespan (sim s); number of primitives.
- Training cost (decisions, sim hours, wall hours); test-time compute per instance (Z3 planning time vs one forward
  pass per decision).
- Task sketches: compositionality f_comp (MAPLE eq. 1) and the edit distance between the learned sketch and the Z3
  plan (does RL rediscover the planner's plan, or find push instead of handover?).
- Ablations (T1 and T3): Flat (type and params sampled independently), No-Aff (λ = 0).

---

## 5. Steps

1. `SiloEnv` (reset, step(type, params), staged reward, affordance), primitive library, T1, scripted T1 check,
   throughput measurement.
2. SAC + networks, asynchronous workers, logging, checkpoints. Smoke test (a few hundred decisions).
3. Z3 baseline on T1 instances.
4. **Train T1.** Go/no-go: ≥ 80 % success within 50k decisions; if not, check reward and affordance before scaling.
5. T2, T3 envs + scripted checks + Z3 runs (T3 with and without `pull-tray`).
6. Runs: MAPLE 3 tasks × 3 seeds; Flat and No-Aff on T1 and T3, 2 seeds.
7. Analysis and write-up.

**Compute.** env4 runs at 2.8× realtime → ~1.5 s wall per primitive → ~25k decisions/hour on 10 of the 12 cores. A
100k–300k-decision run takes 4–12 h. Fallback: 2 seeds, ablations on T1 only. CPU PyTorch, no GPU.

**Left out on purpose.** Goal conditioning, GNN or object-pointer inputs, parallel (a_L, a_R) actions, multi-task
training, perception.

---

## 6. Other questions this answers

1. **Knowledge budget.** Affordance keypoints (MAPLE) vs PDDL operators, statics and regions (Z3): which knowledge
   solves which task? No-Aff shows whether "the affordance is the plan".
2. **Are the silos a learnable action space?** Phase 1 showed hand recipes exist; this tests whether a learner finds
   them, and whether atomic actions are needed to fill gaps (MAPLE's peg-insertion lesson).
3. **Does RL rediscover the planner's plan?** Sketch vs Z3 plan; alternatives such as push instead of handover.
4. **Hierarchical vs flat heads** when parameters depend on the arm.
5. **Cost of one-arm-at-a-time decisions** against Z3's lockstep plans: is a joint (a_L, a_R | a_L) head worth v2?
6. **Closed-loop recovery.** Does the policy recover from perturbations as well as replanning does?
7. **Amortisation.** After how many instances does RL training cost less than Z3's total planning time?

---

## 7. Implementation

Run everything in the armos venv (`source ~/.venvs/armos_ws/bin/activate`). See §8 for the commands.

| file | what |
|---|---|
| `primitives.py` | the primitive library: types, parameter bounds, building each primitive from the silos |
| `env.py` | `SiloEnv`: reset / step(type, params), observation, integrated staged reward, affordance, termination |
| `tasks.py` | task definitions (T1: sampler, objects, stages, success, keypoints, enabled types) |
| `scripted.py` | scripted policy per task: env check, durations, upper bound |
| `sac.py` | networks (task policy, per-type parameter sub-networks, twin critics) and the MAPLE SAC update |
| `train.py` | asynchronous worker processes, replay buffer, training loop, evaluation, logging, checkpoints |
| `baseline_z3.py` | Z3 + replanning on the same sampled instances |

**T1 scene.** `sim/envs/optimality_benchmark/env5_basket_relay` (+ `pddl/tasks/env5_basket_relay.pddl`, map built
with alphabi's `smap.py`): env4 with b-l moved from y = 0.33 to 0.60. In env4 the right arm still drops the bar into
a basket at b-l (it reaches y ≈ 0.5 with the bar's overhang), so there was no choice to make. At 0.60 the direct
strategy fails and a handover or a push is needed.

**Deviations from MAPLE's Table I** (CPU budget, ~100k–150k decisions instead of 5M atomic steps):

| | MAPLE | here | why |
|---|---|---|---|
| learning rate | 3e-5 | 3e-4 | ~30× fewer samples |
| batch | 1024 | 256 | 39 ms vs 145 ms per update on CPU |
| target update τ | 1e-3 | 5e-3 | fewer updates |
| updates per decision | ~3 (1000 per 3000 atomic steps) | 1 (`--utd`) | learner time; can be raised to ~2.5 |
| parameter loss | for the sampled type | mean over all types | every type's parameters keep improving, so the task head compares types at their best parameters |
| α_p | one, target −max d_a | one per type, target −d_a | types have different d_a |
| affordance term | λ·s_aff per decision (paper's wording), λ = 3 | λ·(s_aff − 1), λ = 1 | the bonus form paid per decision: the first T1 run spammed short always-afforded primitives (83 % atomic / release / no-op handover, ~47 decisions per episode, 0 successes after 6.5k decisions) |
| no-op primitive | (none: MAPLE has no preconditions) | affordance 0 | a failed-precondition handover was a free 0.5 s action |
| success check | robosuite's per-task check | bar centre inside the walls and above the floor **in the basket frame**, not held, not touching the table, basket upright | the world-box check accepted push-only "successes" (run 2: bar on the table under a tilted basket) and an atomic-nudging one (run 4: bar outside the walls but inside a rotated basket's larger world box) |
| type exploration | none beyond entropy | with probability 0.3 a uniformly random type (params from π_p) until 30k decisions | with the penalty form the third T1 run collapsed onto the zero-penalty types: 95 % atomic / release after the warm-up, grasp / push / reach ~1 % each, 0 successes at 6.4k decisions |
| exploration | high entropy targets for the first 600k atomic steps | 3k uniform random decisions; normal targets (0.5 log k) from the start (`--raise-entropy` restores the raised ones) | with raised targets the type entropy never reached 0.95 log k, α_t grew to ~6 and the per-decision entropy bonus (~12) outweighed the task reward: many short decisions paid best (atomic spam in runs 3–5) |

**Checks done.**
- Scripted T1 (`scripted.py t1 -n 2`): direct 0/2 at b-l (as intended), 2/2 at bm and b-r; handover 2/2
  everywhere; push 3/3 at b-l after widening the workspace to y ±0.80. Sim times: direct 15–16 s, handover 24–26 s,
  push 29–34 s. 3–4 decisions.
- SAC on a toy contextual bandit (type depends on the observation, each type's parameters must hit a target):
  correct type 100 %, reward 0.97 of the 1.0 optimum.
- `train.py` smoke run (4 workers, 300 decisions): workers, buffer, updates, eval rounds, logs, checkpoints work.
- Z3 baseline on the 20 evaluation instances (seeds 10000–10019; basket at b-l 5, bm 9, b-r 7):
  - steps: 19/20, makespan 28.2 s at b-l (push, grasp in parallel), 15.3 s at bm, 14.9 s at b-r; Z3 0.2 s / instance.
  - duration: 19/20, 26.9 s at b-l, same elsewhere.
  - The failure (seed 10007, both objectives): after the push the basket stopped > 3 cm from bm, matched no region,
    and the replan found no plan. This is the region-discretisation failure mode MAPLE's continuous parameters avoid.
  - Scripted handover at b-l takes 24–26 s, under Z3's 27–28 s push route: there is makespan headroom for RL.

**Throughput.** Random primitives average 5.3 s of sim time (~1.9 s wall); trained ones should be closer to the
scripted ~4 s (~1.1 s wall). 10 workers: ~18k–30k decisions per hour; 150k decisions ≈ 5–8 h.

## 8. Commands

```bash
source ~/.venvs/armos_ws/bin/activate
python projects/maple/scripted.py t1 -n 2                               # env check, all strategies x regions
python projects/maple/scripted.py t1 --basket b-l --strategy push --viewer
python projects/maple/baseline_z3.py t1 -n 20                           # Z3 + replanning, eval seeds
python projects/maple/baseline_z3.py t1 -n 20 --objective duration
python projects/maple/train.py t1 --seed 0                              # MAPLE (10 workers, 150k decisions)
python projects/maple/train.py t1 --seed 0 --flat --tag flat            # Flat ablation
python projects/maple/train.py t1 --seed 0 --lambda-aff 0 --tag noaff   # No-Aff ablation
```

Outputs: `projects/maple/out/<task>__<tag>__s<seed>/` (config.json, episodes.jsonl, progress.csv, ckpt.pt, final.pt)
and `projects/maple/out/z3_<task>__<objective>.jsonl`.
