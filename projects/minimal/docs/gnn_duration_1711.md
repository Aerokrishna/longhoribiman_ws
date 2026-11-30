# Durations for the bimanual GNN policy (plan of 2026-11-17)

**Dropped on 2026-11-17** (user decision). The duration model (exec/duration.py), its check
(exec/durations_check.py), `--decide search+time` and `--durations` were removed from the code; this file keeps the
record. What stays from it: the conflict rule (`--conflict moves`), `--early` (off), the parallel handover.

## Problem
The teacher (CP-SAT) and the policy count joint steps; durations play no role. In real time this leaves arms idle
when waiting and acting tie on steps. env2 (m2 + search, real time, 84.6 s):

| t [s] | event | cause |
|---|---|---|
| 52.1 → 55.6 | left arm free, waits while the right arm pushes the sugar box; then both move to the tray handles | policy: `wait` has p = 1.000; BFS gives 3 remaining joint steps for `wait` and for `move(left, tray-gl)` (a tie), so the step-count labels never prefer moving early |
| 60.2 → 63.5 | right arm at its handle waits for the left grasp | executor: `_own` says both grasps use `tray`, so they run one after the other, though neither moves it |
| 14.1 → 15.7 | right release into the tray waits for the left release | same rule (both releases use `tray`) |

## A general duration model
Every primitive is a fixed sequence of Cartesian segments (approach, descend, gripper, lift, ...) run with
trapezoidal speed limits (sim/skills/silos.py: 0.2 m/s and 0.5 m/s², 0.8 rad/s and 2.0 rad/s², settle 0.3 s):

    T(action, scene) = Σ_segments T_trap(d_i, θ_i) + gripper + settle
    T_trap(d) = d/v + v/a  (d ≥ v²/a),   2·sqrt(d/a)  (shorter)          (the same for the rotation θ)

- **Analytic**: exact for our controller up to contact effects. Its only constants are the robot's own limits, so it
  changes with the task automatically (it is not a measured per-skill table).
- **Learned** T̂(primitive, segment distances / rotations, object mass and size, contact): the analytic time as an
  input, a learned correction on top. Trained on logged actions (every simulated action is one (features, measured
  time) pair; random MuJoCo scenes give thousands; later real-robot runs refine it).

## Encoding it in the GNN
| change | purpose |
|---|---|
| distances as attributes of arm→region and arm→grasp-point edges | the network sees how far each target is, not only whether it is reachable (from IK / geometry at deployment) |
| running actions as explicit edges (arm → target, in progress) with progress and remaining time τ | replaces "the busy arm's action applied as done" in the async examples: the other arm is free in τ, not now |
| auxiliary duration head per candidate (supervised by T̂ or the logs) | duration-aware internal state |
| value head: time to go [s] next to steps | search can compare finishing times |

## Time-aware labels (needed for the policy to use any of it)
- **Earliest start (cheap)**: keep the step-optimal CP-SAT plan, take its partial order (which action depends on
  which), schedule each action as early as its dependencies allow with T̂. A free arm's label is its next scheduled
  action, or `wait` if its dependencies are not met. env2 above would be labelled `move(left, tray-gl)`.
- **Time-optimal (full)**: CP-SAT with interval variables (no overlap per arm, durations from T̂), minimise the
  makespan. A new model, slower to label; only if earliest start leaves clear gains.
- Both need geometry in the generator: regions get positions, and reach follows from them (e.g. left arm y > 0.15).

## Interruption
A teacher with exact durations never interrupts. Interruption pays only when reality differs from the estimate, so
it is learned from perturbed rollouts: DAgger with random duration noise (±30%) and mid-action disturbances, plus an
`abort(arm)` primitive labelled by the teacher planning from the interrupted state, retreat cost included. The
running-action edges make these states visible to the network.

## Steps
1. **Runtime, no retraining** (exec/run_sim.py)
   a. conflict rule: two actions on the same object may run together when neither moves it;
   b. start your part early: a free arm whose part of the next joint step is already legal starts it;
   c. measure env1, env2, env4 (greedy / search, real time).
2. **Analytic duration model** (exec/duration.py) and `exec/durations_check.py`: predicted vs actual time of every
   action on the three scenes; every run logs (action, features, predicted, actual) for T̂.
3. **Duration tie-break in the search** (`--decide search+time`): fewest joint steps first, then the estimated
   finishing time (per-arm free times along each path); only where steps are known to tie (goal within depth 3; a
   free arm choosing between `wait` and steps that keep the step count). Compare with plain search.
4. Learned T̂ on logs + random scenes, tested on unseen scenes.
5. Retrain: geometry in the generator, earliest-start labels, the new features and heads; fine-tune from the model
   the overnight round selects.
6. Interruption: duration noise, disturbances and `abort` in DAgger.

## Results

### Step 1 (2026-11-17): conflict rule and start early, m2, real time, sim seconds
| | env1 | env2 | env4 |
|---|---|---|---|
| old rule (`--conflict strict`) | 88.1 | 84.6 | 56.2 |
| new rule (`--conflict moves`, default) | **86.7** | **81.2** | 56.2 |
| new rule + `--early` | 86.7 | 83.7 | 56.2 |

- Greedy and search take identical steps on all three (real time, and env2 lockstep: 86.6 s both). The 101.2 /
  107.5 s greedy times for env2 in commands.md were stale; search gives no gain on these in-distribution scenes.
- New rule: the two releases into the tray and the two grasps of the tray handles now overlap; a release into the
  drawer still waits for a turn of its handle.
- Start early does not help: on env2 the left arm goes to its handle 3.5 s sooner, but the right arm (push -> move
  -> grasp -> carry) is the critical path, and its grasp of a tray the left already holds takes 6.1 s instead of
  3.8 s. Off by default (`--early`).
- Consequence for steps 2-3: acting early pays only for an arm on the critical path, which needs durations of
  both arms' remaining actions (exactly what the duration model gives); interaction effects (grasping a body the
  other hand already holds) are what the learned correction has to capture. On env1/2/4 little is left to gain
  (no idle arm on the critical path except the tray-handle wait, now removed); step 3 needs harder scenes.

### Handover skill (2026-11-17)
`silos.Handover(receiver_prep=...)`: the receiver opens its hand and goes to a pre-pose 5 cm behind its pre-grasp
(computed from the planned point) while the giver carries; then the short correction from the object's actual
pose. Phases (env2, plan): giver carry 3.57 s, receiver pre-grasp 2.33 -> 0.92 s, slow approach 1.70 s, close
0.80 s, giver release + retreat 1.90 s. Handover 10.6 -> 9.2 s (env1 and env2, no events).

### Step 2: analytic duration model (exec/duration.py, exec/durations_check.py)
Skeleton per primitive from Executor.act, trapezoids with the controller's limits; carry with the object
admittance's own limits (0.05 m/s, 0.25 m/s^2, read from BimanualCfg). Rotations ignored. `run_sim.py --durations
FILE` logs every action (prediction, measured time, hand positions, other arm busy).

Real time, env1 + env2 + env4, 131 actions: **MAE 0.39 s, mean error 8%, measured/predicted 1.00, correlation
0.988**. Per kind (measured / predicted): grasp 4.54 / 4.81, move 3.51 / 3.26, release 5.03 / 5.80 (the slowest
part: predicted 13% long), handover 9.25 / 9.44, push 9.22 / 9.68, insert 7.60 / 8.29, turn 3.31 / 3.30, carry
17.25 / 18.32.

### Step 3: `--decide search+time` (real time)
A free arm (the other busy, predicted to end at its start + prediction) chooses among: the policy's step, waiting,
an action of its own in the policy's plan for the next 3 joint steps, or a move to where it acts next (e.g. the
handover point). Each is played to the goal with the policy (prior + masking) on the rules, every action scheduled
as early as its arms and the earlier actions it conflicts with allow, durations from step 2. It switches only with
no more joint steps and at least 0.5 s sooner.

| m2, real time, sim s | env1 | env2 | env4 |
|---|---|---|---|
| search, start of the day (old conflict rule) | 88.1 | 84.6 | 56.2 |
| + conflict rule (`--conflict moves`) | 86.7 | 81.2 | 56.2 |
| + parallel handover | 85.3 | 80.1 | 56.2 |
| + `search+time` (free arm) | **84.1** | 80.1 | 56.2 |
| `search+time --time-joint` | 84.1 | 81.4 | 56.2 |

- env1: waits where acting would delay the other arm (`wait` instead of `grasp(left, strawberry)` at 2.5 s and of
  the drawer opening at 6.9 s), 1.2 s faster.
- The env2 banana wait: after the parallel handover the giver's carry overlaps the receiver's approach, so moving
  to `mid` early saves little. Model: 0.3 s gain (below the margin, it waits). Forced: the handover is 1.3 s shorter
  but the 5.1 s move makes it start 1.9 s later, run 0.6 s slower (80.7 s). The model chose right.
- Joint decisions (`--time-joint`) reorder the plan (the push first): the policy's rollouts from unfamiliar states
  are noisy (in one version the policy then put its right hand under the tray and the carry failed), env2 1.3 s
  slower. Off by default.
- Overall: env1 -4.0 s (4.5%), env2 -4.5 s (5.3%), env4 0 (no idle arm). Most of it from the executor (conflict rule,
  handover), 1.2 s from the duration tie-break. These scenes have little idle time left; the weak part of the
  tie-break is the policy rollout used as the plan evaluator, not the duration model.
