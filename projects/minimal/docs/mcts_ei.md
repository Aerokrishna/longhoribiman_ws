# MCTS + expert iteration over symbolic candidates and continuous parameters (plan, 2026-11-20)

Goal: learn **when**, **by which arm** and **where** (handover point, place point, free-space target) the two arms act,
so that tasks finish faster in MuJoCo with less arm interference. One big run decides whether search + expert
iteration improves the policy and whether searching continuous parameters adds new coordination.

Background: [coordination_policy_ideas.md](coordination_policy_ideas.md) §3, §5; first run (2026-11-19, discrete only,
5 scenes, 3 rounds): the policy alone got 6-9% faster on env2 / env4 / env5 and stayed equal on env6 / drawer. Rounds
were unstable, and MCTS with value-head leaves was no better than the one-step sweep (value error about 1.2 s).

---

## 1. Two layers

| Layer | What | Output |
|---|---|---|
| 1. Task planning (symbolic) | the GNN scores every legal joint step (rules.legal / legal_one) | top 5 candidates + `wait` |
| 2. Search (continuous) | MCTS in the real executor; each child is a (candidate, parameter point) pair | the action and its parameter to run |

The network then learns to imitate the search: which candidate and which point.

---

## 2. Networks

**One trainable network** (CoordNet, [coord_net.py](../coord_net.py)), plus **one frozen copy of m3d4** (the anchor: a
pull in the policy loss, and the baseline). No other networks.

| Part | Layers | Input | Output |
|---|---|---|---|
| Node input | 2 linear maps to 128, summed | symbolic node features (16) + node geometry (11, zero-initialised) | node embedding (128) |
| Encoder (m3d4's) | 5 relational message-passing layers, hidden 128, LayerNorm, residual; 14 relation types (7 + reversed) | node embeddings + relations | node embeddings; graph embedding = mean |
| Policy head (m3d4's scorer + parameter input) | per arm slot: kind embedding + arm, object, target node projections + **parameter projection (new, zero-initialised)**; MLP 3×128 → 128 → 128 → 1 | each (candidate, point) pair + graph embedding | one score per pair; softmax over the node's children |
| Value head (new) | MLP 128 → 128 → 3 | graph embedding | remaining time / 30 s, remaining interaction / 10, success logit |
| Old value head | MLP 128 → 128 → 1 | graph embedding | step-to-go (kept, unused) |

**Symbolic inputs** (graph.py, unchanged):
- node features: type (arm, object, region, grasp point, container), arm side, object kind (1-arm, 2-arm,
  pushable), region accessible / empty, grasp-point joint;
- relations: loc, hold, at, reach, part, goal (unmet only), blocked;
- candidate slots: (kind, arm, object, target) for the left and the right arm.

**Continuous inputs**:
- node geometry (11): position relative to the middle of the table top; position known; arm busy; time since its
  running action started; hand-to-target distance of that action; hand-to-hand distance; the target's offset from
  the hand.
- **parameter features (new, per (candidate, point) pair)**: the point (relative position); is it the executor's
  default; distance from each hand to the point; their sum for two-arm actions (handover, carry); distance from the
  point to the other hand and to the other arm's target; offset from the default point.

The distances are computed from poses: hand pose minus region, object or sampled point.

---

## 3. Continuous parameters (sample, then score)

| Action | Parameter | Sampled in |
|---|---|---|
| move to a surface region | target point (x, y) | the region's patch |
| move to `mid` (air) | target point (x, y, z): a free-space point to wait, park or pre-position | the box both arms reach |
| handover | handover point (x, y, z) | the same box |
| release / place | place point (x, y) | the region's patch (tray interior, surface) |
| carry | placement offset at the goal (x, y) | the goal region's patch |
| push | end position (x, y) | along the push path |
| grasp, turn, insert | none | |

- The executor takes the point as an override; its logic is unchanged. Unreachable points fail, and the failure
  penalty teaches the search to avoid them.
- The free-space point uses the existing `mid` region with a sampled position: no new symbolic action. Whether to
  park or pre-position is left to the search.

**How points are generated**, at a node, for a candidate:
1. Always the executor's default point (the search is never worse than now).
2. Uniform samples in the table's sampling area.
3. Samples around the best points found so far (Gaussian, about 3-5 cm), so the search refines them.

The policy head scores each (candidate, point) pair; the network never generates a continuous value.

---

## 4. Search

**Node** = a paused sim process at a decision (an arm became free): MuJoCo + executor state, forked to expand
([exec/mcts_rt.py](../exec/mcts_rt.py)).

**Children** = (candidate, point) pairs. At creation: the default point of each of the top 5 candidates + `wait`.
**Progressive widening**: a new child is added only when the node has been visited enough (about 2 × the square root
of its visits). The new child's candidate is drawn by its GNN prior; its point by the rules above.

**Selection**: PUCT. It prefers children with a high policy score, a low average cost so far, and few visits.

**Reward**, per edge (decision to next decision), all measured in the sim:
- minus the sim seconds that pass;
- minus λ (1 s per unit) × the interaction cost in that interval: time the hands are closer than 18 cm (weighted by
  how much closer), plus 1 s per executor back-out. Exempt: two-arm actions, both arms going to the same node,
  working on what the other hand holds;
- at the end: a 60 s penalty if the episode fails.

Travelled distance is not rewarded: it is an input. A point "close to both arms" wins only if it saves time or
interference.

**Value function**: the expected remaining cost from a state (remaining time + λ × remaining interaction + 60 s × the
chance of failing). It depends on the continuous state (poses, the other arm's progress). It is used only at leaves.
Leaf estimate: **a short rollout (3 decisions) with the current policy, then the value head**. The rollout part is
exact; the value head covers the rest. Its error was too large to use alone in the first run.

**Backup**: the leaf estimate plus every edge cost on the way up is added to each edge on the path; an edge's value
is the average of these returns.

**Example** (env6, the right arm holds the apple at 5.3 s; the left arm pushes the tray until 14.0 s):

| Child | Edge (to next decision) | Leaf estimate | Return |
|---|---|---|---|
| move(right, tray-in), default point | 8.7 s (waits for the push), interaction 0 | 20.3 s | 29.0 s |
| move(right, mid), default point | 4.6 s, interaction 0 | 22.0 s | 26.6 s |
| move(right, mid), point 6 cm nearer the tray | 4.4 s, interaction 0.1 | 21.4 s | 25.9 s |

After the decision's expansions, the most-visited child is played. Its visit share and those of the other children are
the policy target; the remaining measured cost of the played episode is the value target.

---

## 5. Training loop (expert iteration)

```
round 0   scenes -> sweep: every child (top-5 candidates × default + a few points) expanded once, rolled out to
          the end with m3d4; play the cheapest            -> data (no value head yet)
          train network_1 from m3d4
round k   scenes (new generated ones) -> MCTS episodes with network_k (32 in parallel, one per core)  -> data
          train candidate network on all rounds' data
          gate: candidate vs network_k, policy alone, held-out scenes
          keep the candidate as network_k+1 only if success is not lower and makespan is lower
```

- **Policy loss**: cross-entropy to the search's target over the node's children (sweep: softmax of minus cost /
  1 s; MCTS: visit shares), plus 0.3 × cross-entropy to the anchor's distribution over the same candidates.
- **Value loss**: remaining time and interaction (MSE; successful episodes only) + success (BCE). Targets come from
  the played episodes and from every rollout.
- **Balanced batches**: half policy examples, half value examples (first run: policy was 5% of the data, and its
  loss barely moved).
- **Few epochs** (about 10, early stop on validation); the gate decides, not the validation loss.
- **Evaluation** every round: the policy alone (no search) and the search, on training and held-out scenes:
  success, makespan, interaction, arm idle time.

---

## 6. Phases

| Phase | What | Done when |
|---|---|---|
| 0. Fixes | gate by policy-alone sim result; balanced batches; short rollout + value at leaves; fewer epochs | a 2-round rerun on the 5 scenes gives no regressions across rounds |
| 1. Scene generator | random placement of the build_ycb_envs.py templates (surfaces, tray, cabinet, cupboard, jar, socket and peg, YCB objects); reach by IK; symbolic task + bind file from the same sampler; keep a scene only if the CP-SAT plan runs in MuJoCo (`run_sim.py --plan`) | hundreds of valid scenes; m3d4 solves most of them |
| 2. Distance features | parameter features for the default points only (discrete search) | the network trains with them; first-run results reproduced or better |
| 3. Continuous parameters | executor overrides per action kind; point sampling; progressive widening; children stored with their parameter features | on env6, the search finds points better than the defaults |
| 4. Big run | two arms on the same generated scenes, 5-10 rounds: **A** discrete only, **B** discrete + continuous | see below |

**Status 2026-11-20.**
- Phase 0 implemented:
  - leaves: 3-decision rollout + value head (`mcts_rt.py --leaf mixed`, default for search);
  - balanced batches and early stop (`coord_train.py`);
  - gated round driver [coord_loop.py](../coord_loop.py) ([run_coord.sh](../run_coord.sh) calls it; state file, resumes);
  - [coord_report.py](../coord_report.py) shows gate decisions.
- Phase 1 implemented: [scenegen.py](../scenegen.py) (`make`: sample + CP-SAT; `check`: the plan open loop in MuJoCo
  + m3d4; `index`: train / eval split). Scenes load as `gen/<name>` everywhere (envs.py, sim_exec.load_bind).
  Reach comes from the layout (distance from the arm's base + a middle band of random width), not IK.
- Executor limits found by the check, built into the generator:

  | Limit | Evidence (failures in the checks) | Generator rule |
  |---|---|---|
  | handovers | 25 of 35 failures followed a fruit / socket handover; banana 6 of 6 fine | `mid` only with the banana; reject plans that hand over anything else |
  | middle band near the robot | grasps at x 0.30-0.42 failed 12 of 26 (sides 0 of 128) | middle surfaces at x 0.45-0.65 |
  | tray pushed from the right | 4 of 4 failed | pushed tray on the left only (env6) |
  | cupboard handle, right arm | could not let go / close | left arm only (env5); still 4 of 11 pass |

  Pass rate in MuJoCo: 22 of 57 → 38 of 73 → **45 of 66 (68%)**; m3d4 solves 30 of the 45.

**Status 2026-11-24.**
- Phase 0+1 server run: 547 of 876 generated scenes run their plan in MuJoCo (train 432, eval 115); m3d4 solves 421.
  Two gated rounds on the 5 hand-built scenes: all 3 candidates rejected (each loses env5; the value-head search
  solved env5 0/12, stuck in a grasp / release cycle until the 120-decision cap; the rollout sweep beat it on every
  scene). Details: memory/2026-11-24.md.
- Run A (phase 4, discrete only; phases 2-3 not built) set up: every round a sweep (`coord_loop.py --later sweep`),
  decision budget 4 x the plan steps (`--max-steps-factor 4`), 96 train scenes per round, gate on all 115 eval scenes
  ([run_runA.sh](../run_runA.sh), train_machine.md §11).

**Criteria for the big run** (fixed before it starts):
- **Expert iteration works** if, in arm A, the policy alone gets faster over rounds on held-out generated scenes
  (at least 5% vs m3d4 and vs the round-0 sweep), with no loss of success.
- **Continuous search helps** if arm B beats arm A on the same held-out scenes in makespan or interaction.

**Compute** (32 cores, about 0.5 s per expansion): roughly 200k expansions per hour. A round of 32 episodes with
32-64 expansions per decision fits in about an hour; round 0 (rollouts) takes longer.

---

## 7. Files

| File | Role | Status |
|---|---|---|
| exec/mcts_rt.py | search: fork nodes, sweep / search / eval, interaction cost, scene jitter | discrete done; leaves, widening, parameters to add |
| coord_net.py | CoordNet (m3d4 + geometry + value head) | parameter projection to add |
| coord_train.py | training, anchor pull | balanced batches, gate to add |
| run_coord.sh, coord_report.py | rounds, table | gate, two-arm run to add |
| scene generator (new) | random MuJoCo scenes + symbolic tasks + bind files | to write |
| exec/sim_exec.py | executor | parameter overrides to add |

---

## 8. Results

### 8.1 Run A: discrete expert iteration on the generated scenes (2026-11-24 11:56 → 11-25 03:40, 15.7 h)

**Setup.** m3d4 as the start; rounds 0-6, each a sweep (every top-6 candidate expanded once and rolled out to the
end, the cheapest played; target softmax(−cost / 1 s)) on 96 train scenes taken in turn from the 432 (672 episodes,
every train scene at least once); a candidate trained on all rounds' data (init: the current network, early stop);
gate: policy alone on the 115 eval scenes, accepted if it solves more, or as many at a lower cost (makespan +
interaction). Decision budget 4 × the plan's steps (min 30). No phase 2 / 3. Output: `out/coord_runA`
([run_runA.sh](../run_runA.sh), [train_machine.md](train_machine.md) §11).

**Gate history** (policy alone, 115 eval scenes; cost on the scenes both networks solve):

| Round | Search on train scenes (solved / 96, makespan) | Candidate | Solved | vs | Cost change | Gate |
|---|---|---|---|---|---|---|
| 0 | 91, 39.5 s | c1 | 82 | m3d4 (91) | +2.0% | rejected |
| 1 | 93, 38.1 s | c2 | 90 | m3d4 (91) | +0.8% | rejected |
| 2 | 93, 36.0 s | c3 | 89 | m3d4 (91) | −3.0% | rejected |
| 3 | 95, 37.5 s | c4 | 93 | m3d4 (91) | +0.6% | **accepted** |
| 4 | 90, 38.4 s | c5 | 92 | c4 (93) | −0.4% | rejected |
| 5 | 91, 39.7 s | c6 | 94 | c4 (93) | −1.2% | **accepted** |
| 6 | 95, 34.9 s | c7 | 98 | c6 (94) | +0.6% | **accepted** |

**Final network c7 vs m3d4** (policy alone, 115 eval scenes):

| | m3d4 | c7 |
|---|---|---|
| solved | 91 (79%) | **98 (85%)** |
| scenes gained / lost vs m3d4 | | 11 / 4 |
| makespan, 87 scenes both solve | 35.8 s | 35.5 s (−0.8%; median ratio 1.000) |
| cost (makespan + interaction), same scenes | 36.39 | 35.92 (−1.3%) |
| interaction, same scenes | 0.60 | **0.42 (−30%)** |
| same scenes: ≥5% faster / ≥5% slower / identical (±0.5%) | | 23 / 12 / 35 |
| failures at the decision budget | 5 of 24 | 6 of 17 |

- Gains are mostly pushtray scenes (35 → 39 of 42) and assembly (12 → 14 of 20). Tray right → left is still the weakest
  module (6 → 7 of 15). One of c7's 4 losses (g00479) hits the decision budget (a no-progress loop); the other 3 stop
  short of the goal at 38-62 s.
- Churn: every candidate gained 7-11 eval scenes and lost 4-19. Over all 8 networks, 56 eval scenes are solved by
  all, 4 by none, 55 by some.

**Against the criterion (§6).**
- *Faster by ≥5% with no loss of success*: **not met.** Success is up (+7), but makespan is −0.8% and cost −1.3%.
- Interaction dropped by 30% on the common scenes. This is the clearest change, and it is not part of the criterion.
- +11 / −4 is not significant on its own (sign test, one-sided p = 0.06). Also, c7 was selected with the same 115
  scenes it is reported on, so the +7 is an upper estimate. A fresh test set (new seeds, e.g. `scenegen.py make
  --seeds 1500 3000`) is needed for a clean number.

**Why the gain is small: the teacher signal.**
- The sweep is better than m3d4 mostly in success, not in time. Over the 672 sweep episodes, its median makespan is
  3% below m3d4's on the same scenes (mean 6.5%), and it solves 136 episodes that m3d4 fails.
- It rarely disagrees with the network. It overrides the GNN's top-1 in 10-14% of decisions per round (11911 decisions
  over rounds 0-6). 52-64% of the overrides are worth less than 0.5 s (within the sim's run-to-run variation); 2-8% fix
  a failing top-1. In 54% of decisions, two or more candidates are within 0.5 s of the best, so the target is
  close to flat there.
- So most policy targets are ties or noise. The network moves among near-equal actions, which shows up as churn
  in solved scenes, while the time gain stays near zero.

**Training.** Validation policy loss is best at epoch 1-2 in every candidate (1.66 → 1.23 from c1 to c7), then rises.
An epoch's time grows with the accumulated data, 175 s → 1244 s, and training is about half of a late round.

**Conclusions.**
1. The gate works on 115 scenes: no accepted candidate lost success, and the current network improved in three
   steps (91 → 93 → 94 → 98).
2. Discrete expert iteration with the sweep raises success (+7 scenes) and lowers interaction (−30%), but it does not
   make the policy faster. The ≥5% makespan criterion is not met.
3. The bottleneck is the training signal, not the search. The sweep agrees with m3d4 almost everywhere, and where it
   disagrees the difference is mostly below the sim's noise.
4. Before run B (§6 phases 2-3), change the loop: train only on overrides worth more than ~1 s or that fix a failure
   (elsewhere the anchor's distribution); gate with success not lower *and* cost lower (or a margin of a few scenes);
   about 3 epochs; and report the final network on a fresh test set.

---

## 9. PUCT search and run 2 (2026-12-10 / 12-11)

**Why run A could not work.** Its teacher was the one-step sweep (m3d4 decides everything after the first step). The
earlier MCTS (`--mode search`) gave unvisited children the worst value, and Q was scaled across the whole tree; with
m3d4's peaked prior it followed m3d4's line to the end of the episode (probe: top child 90% of visits, results equal
to m3d4).

**New search** (`exec/mcts_rt.py --mode puct`):
- children = the network's top 3 at every node; PUCT, Q scaled within each node (range ≥ 1 s), an unvisited child
  starts at its visited siblings' mean (first-play urgency); all root children tried once;
- each simulation expands one new child and rolls it out to the end with the policy;
- the sim is deterministic: a top-1 child takes its parent's rollout (no new rollout); subtrees with nothing left to
  expand are skipped; edges keep the best cost found (B); the episode plays argmin B (the path replays exactly);
- budget: 128 rollouts per decision, kept subtree included; a rollout stops once its path costs 5 s more than the
  root's best (no change to choices: identical makespans on 12 scenes, −31% wall time);
- target: softmax(−(B − min B) / 1 s); children within 0.5 s of the best share by the prior (all tied: the prior).

**Go / no-go** (36 generated train scenes, seed 0): search 36/36 vs m3d4 24/36 (+12, −0); makespan −7.9% on the 24
both solve (11 ≥5% faster, 0 slower); interaction −48%; 12% of decisions overridden. Median 31.5 min per episode.

**Run 2** (`run_ei2.sh`, train_machine.md §14): new balanced scenes (rearrangement / articulation / assembly), test
split from separate seeds, PUCT every round on jittered layouts, policy-only training, strict gate, report on test.
Criteria as §6: the policy alone ≥5% faster than m3d4 on the test split with no loss of success.
