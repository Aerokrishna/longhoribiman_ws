# RA-L plan: m3d4 as the submitted policy (2026-11-25)

The policy is fixed: **m3d4** (the GNN over the scene graph, distilled from the CP-SAT teacher with DAgger). The
phases below make the contribution stronger. Phase 2 is required; the others strengthen it. Earlier review of the
pitch: [why_RAL.md](../../../literature/ideas/why_RAL.md). Existing benchmark results:
[cpsat_vs_gnn.md](cpsat_vs_gnn.md) (E1 scale, E2 recovery).

| Phase | What | Status | Needed for |
|---|---|---|---|
| 0 | Motion planning + collision avoidance (maybe retrain) | placeholder | execution success; the real robot (safety) |
| 1 | Time-aware coordination: MCTS + EI or another method | paused, bug to find | the makespan / role-allocation claim |
| 2 | Experiments, baselines, ablations, real robot | **required** | acceptance |
| 3 | Perception: scene graph from vision (then a VLM) | level 1 planned | the real-robot runs in phase 2 |

Dependencies: the real-robot part of phase 2 needs phase 3 level 1 (the graph must come from cameras) and, for two
Pandas sharing a workspace, at least the collision avoidance part of phase 0.

---

## Phase 0: motion planning and collision avoidance (placeholder)

**Why we need it.**
- *Execution failures are not policy failures.* In MuJoCo, 329 of 876 generated scenes fail even with the CP-SAT
  plan run open loop, and m3d4 fails 126 of the 547 that pass. The causes found so far are in the executor:
  handovers of anything but the banana, grasps in the middle band near the robot, pushing the tray from the right,
  and the right arm on the cupboard handle. Skills move in straight Cartesian lines with no collision checking
  (`sim/README.md`, σ1).
- *A claimed component that is absent.* The draft says the policy assumes motion planning and IK constraints. Reach
  and accessibility are a hand-written table today ([why_RAL.md](../../../literature/ideas/why_RAL.md) A5, B7).
  Reviewers of a bimanual TAMP paper will check this.
- *Arm-arm interference* is handled only by the executor's back-outs and the interaction cost. Without collision
  avoidance, two real Pandas sharing a workspace are unsafe.
- *Fair comparison.* The bimanual TAMP baselines (phase 2) plan motions; ours does not.

**Open questions (to discuss).**
- Planner: cuRobo (GPU, batch IK and motion, used by MODAP and SDAR), or OMPL / MoveIt 2 on the real robot.
- Where feasibility enters: only in the executor (the policy unchanged), or as computed reach / accessible flags in
  the scene graph (the labels change, so m3d4 would need retraining from scratch or at least fine-tuning).
- Is retraining from scratch needed? Only if the graph's features or the teacher's rules change. If motion planning
  stays below the symbolic layer, m3d4 stays.

---

## Phase 1: time-aware coordination (paused)

**Problem.** The CP-SAT teacher minimises **joint steps** and then arm actions. It has no durations. Real steps take
different times (a carry is slower than a pick; a handover waits for both arms), and they depend on the scene
(distances, the other arm's position). So a step-optimal plan can be slow in wall-clock time, and it can put the two
arms close together. We want a policy that:
- minimises **makespan** (wall-clock time to finish), not steps;
- minimises **interaction** (time the hands are close, executor back-outs);
- allocates roles accordingly: which arm takes which object, when one arm should work alone or wait, when to
  pre-position;
- learns the durations from sim experience. There is no fixed duration table: durations depend on the state
  (memory: no-fixed-duration-calibration).

**What we tried: MCTS + expert iteration** ([mcts_ei.md](mcts_ei.md)).
- Search in the real-time MuJoCo executor. Each node is a paused sim process at a decision (an arm became free),
  forked to expand. The children are m3d4's top-6 candidates. Edge cost = measured sim seconds + λ × interaction.
- Round 0: a sweep (each candidate rolled out to the end, cheapest played). Later rounds: PUCT with a value head
  (phase 0 of mcts_ei.md), then a sweep in every round (run A).
- A gated loop: train a candidate on the search's targets, keep it only if it beats the current network on held-out
  scenes, policy alone.

**Results so far.**
- 5 hand-built scenes: all 3 candidates rejected. Each lost env5, where the value-head search was stuck in a
  grasp / release loop.
- Run A (432 train / 115 eval generated scenes, 7 rounds): final c7 vs m3d4 solved 98 vs 91, makespan −0.8%,
  interaction −30%. The ≥5% makespan criterion is not met (mcts_ei.md §8).

**Why it has not worked yet, and what to change.**
- The sweep agrees with m3d4's top-1 in 86-90% of decisions, and half of its overrides are worth less than 0.5 s, below
  the sim's run-to-run variation. In 54% of decisions two or more candidates are within 0.5 s of the best. Most targets
  are ties or noise, so the network churns between near-equal actions.
- Changes needed:
  1. Find the bug (the user's view: the method works; a bug remains). Candidates: the target construction in sweep
     mode, the edge-cost bookkeeping across forks, the data mix seen by `coord_train.py`.
  2. Train only on overrides worth more than ~1 s or that fix a failure; elsewhere the anchor's distribution.
  3. A stricter gate: success not lower *and* cost lower; report on a fresh test set, not the gate's set.
  4. Fewer epochs (validation is best at epoch 1-2).
  5. Then phases 2-3 of mcts_ei.md: distance features per candidate, continuous points (run B).
- Alternatives to MCTS + EI, if it stays flat: duration-aware relabelling (CP-SAT with a makespan objective, durations
  regressed from sim logs, as Behrens 2019 does with fixed durations), or offline RL / advantage-weighted regression on
  the logged sim episodes.

**What would count.** On a fresh test set: ≥5-10% lower makespan than m3d4 at equal or better success, and lower than
a makespan-optimising classical scheduler given the same estimated durations.

---

## Phase 2: experiments, baselines, ablations (required)

**Claims to defend.** One learned policy over a closed action vocabulary that (a) **coordinates**: chooses arm roles,
interaction type and sync vs async; (b) **recovers** from disturbances during execution; (c) **generalises** to unseen
task compositions, container types and sizes beyond the teacher; and does so in milliseconds, in sim and on a real
dual-arm robot.

### 2.1 Baselines

| Baseline | Family | What it tests | Effort |
|---|---|---|---|
| CP-SAT teacher, replan from scratch | optimal planner, online | "why not run the planner": latency, scale | exists (E1, E2) |
| CP-SAT repair (reuse plan suffix + bridge) | optimal planner, online | recovery | exists (E2) |
| CP-SAT with makespan objective + estimated durations (Behrens 2019 style; STAAMS code is public) | classical dual-arm scheduler | coordination quality in time | medium |
| Matching + ordering for monotone rearrangement (TOM, Shome 2021) / dependency-graph peeling (SDAR 2025) | classical dual-arm rearrangement | coordination on their own task family | medium (rearrangement subset only) |
| MODAP-style synchronous step plan, split into per-arm queues executed async (Gao 2024) | classical dual-arm, async | sync vs async | medium |
| LLM planner with replanning (LLM+MAP / RoboPARA style), given the same symbolic state | learned (foundation model) | generality vs a zero-shot planner | low-medium |
| Single-arm and strict-lockstep versions of m3d4 | internal | the value of coordination | low |

Pan 2021 (multi-manipulator TAMP) and Chen 2022 (MILP + MAPF) are cited and compared on features, not run.

**Status 2026-11-25:** the CP-SAT baselines (open, scratch, repair, makespan with measured durations), sync vs async
and strict lockstep are implemented in MuJoCo ([baselines.md](baselines.md)); smoke-tested, ready for the server.
The LLM planner is on hold; TOM / SDAR heuristics not started.

### 2.2 Ablations

| Ablation | Question |
|---|---|
| No DAgger (BC only) | Is recovery from on-policy data? |
| No async states in training | Is async decision-making learned from the async labels? |
| No blocked / reach relations in the graph | Do the relational features matter? |
| MLP or transformer instead of the GNN | Does the relational inductive bias matter for generalisation? |
| One optimal label vs all optimal next steps | Do multi-label targets help? |
| Data 25 / 50 / 100% | Learning curve |
| Decoding: greedy / masked / search (d3) | What the decoding adds |

### 2.3 Experiments, tables and plots

| # | Experiment | Output | Status |
|---|---|---|---|
| E1 | Scale: success, plan length / optimum, time per decision vs number of objects (4-20) | plot: success and time vs objects; table | done ([cpsat_vs_gnn.md](cpsat_vs_gnn.md)) |
| E2 | Recovery: success vs disturbance rate, recovery latency | plot: latency CDF; table | done (fix the perturb.py move bug, rerun) |
| E3 | Generalisation: held-out splits (unseen combos, new container types, nested, more objects, large) | table | results exist (11-18); needs one clean table and baselines |
| E4 | Coordination: makespan, idle time, interaction; mode use (handover / carry / push / async) per family | table + stacked-bar plot; vs single-arm, lockstep, makespan scheduler | to do |
| E5 | MuJoCo execution on generated scenes: m3d4 closed loop vs the CP-SAT plan open loop, per module, with and without disturbances | table + per-module bars | partly (547 scenes, open loop 62% of 876) |
| E6 | Ablations (2.2) on E3 + E2 | table | to do |
| E7 | Real robot: 3-4 tasks (packing, shelving, drawer, handover); N trials each, with and without live disturbances; one unseen composition | table + video | needs phases 3 (level 1) and 0 |
| E8 | Behaviour analysis: role swaps after a disturbance, interaction choice per scene | figures | to do |

Every table: success, steps / optimum, makespan (sim), decision latency, and for recovery the recovery time.

---

## Phase 3: perception (scene graph from vision)

**Level 1 (no VLM):** a fixed RGB-D camera; AprilTags on fixtures (tray, basket, shelf, drawer) give regions and
grasp points as measured offsets; Grounded-SAM-2 (or SAM 2 + DINOv2 templates, CNOS style) gives the YCB objects,
masked depth gives (x, y, yaw). A `RealScene` with the same interface as `sim_exec.Scene` feeds `observe()`, so m3d4
and the executor are unchanged. Rehearse first in MuJoCo with rendered images. Needed for E7 regardless of its value
as a contribution.

**Real-robot plan (2026-11-25):** [real_robot.md](real_robot.md): ROS 2 packages `m3d4_interfaces` + `m3d4_ros` in
longhoribiman_ws/ros (ArUco markers for fixtures / grasp points, Grounded-SAM-2 objects, scene graph by `observe()`,
orchestrator = `run_realtime` with `RosBimanualRobot` over dls_ik); both FR3s, camera and perception on one Jetson Thor.

**Level 2 (later):** a VLM that builds the scene graph (objects, regions, relations, goal) from images and a
language instruction. For RA-L this adds to the contribution only if it is evaluated (graph accuracy, task success with
the VLM graph vs ground truth). Otherwise it is a demo and belongs in future work.
