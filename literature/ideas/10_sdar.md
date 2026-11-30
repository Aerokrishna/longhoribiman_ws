# 10. High-Performance Dual-Arm Task and Motion Planning for Tabletop Rearrangement
Zhang, Huang, Yu (Rutgers) · arXiv 2025 (venue not stated) · [arXiv 2512.08206](https://arxiv.org/abs/2512.08206)

(Short 7-page paper. Some numbers below are read from its bar charts, Figs. 5–10.)

## Summary
(#n = open problem n in [open_problems_bimanual](open_problems_bimanual.md) §4)

**Problem:** non-monotone dual-arm rearrangement of entangled cuboids in close proximity, aiming for high success and short execution time.

**Planner / scheduler:** rule-based dependency-graph "peeling" (SDAR-T) proposes candidate next-step object pairs, including swaps and buffer moves. SDAR-M uses GPU batch IK (cuRobo) to pick a feasible candidate and plan a synchronous dual-arm motion, with sequential fallbacks. Interleaved step-by-step loop; no separate scheduler.

**Limitations vs open problems:** greedy, no lookahead or optimality; strict lockstep (#4); no handover, joint carry or enabling actions (#1, #5, #6); about 5 s per step, too slow for disturbance-scale reaction (#18); fallbacks are motion-level only, with no execution-time failure detection or recovery (#13–#16).

## 1. Problem
- Two arms with 2-finger grippers rearrange n cuboids on a small table (poses in SE(2)). Start and goal poses are strongly entangled, so the task is **non-monotone**. The arms work in close proximity.
- Find a sequence of feasible intermediate arrangements where each arm holds at most one object per step. Goal: high success rate and short execution time.

## 2. Symbolic only, or motion-aware?
- Motion-aware, in **two layers**, run in an **interleaved loop** (SDAR-T, then SDAR-M, repeated until the instance is solved):
  1. **SDAR-T (task planner).** Dependency-graph analysis. Each call outputs a **list of candidate next-step sub-tasks**, each an (object for r1, object for r2) pair. It does not output a single choice.
  2. **SDAR-M (motion planner).** GPU-based (cuRobo). Picks the best candidate pair using batch IK, then plans a synchronous dual-arm motion. Falls back step by step on failure.
- Feedback goes only one way: SDAR-M chooses among SDAR-T's candidates. A motion failure does not send constraints back to the task planner. It triggers motion-level fallbacks instead.
- Buffers: SDAR-T only sets a "NeedBuffer" flag. SDAR-M samples the actual buffer pose.

## 3. World / scene representation
- No PDDL. The state is an **arrangement**: one SE(2) pose per object, or "held by r1/r2".
- **Dependency graph (DG)**: one vertex per object. Edge i→j if i's goal footprint overlaps j's current pose, i.e. j must move before i can be placed. The DG is rebuilt from the current state at every step.
- SDAR-T sorts the DG structure into **independent objects** (out-degree 0), **chains**, and **cycles** (strongly connected components).
- Each arm keeps a state: gripper OPEN/CLOSE, assigned object ID, grasp angle, and execution stage (ToStart / ToGoal).
- Full geometry exists only in the cuRobo layer.

## 4. Task planner algorithm
- **Rule-based DG "peeling"** (Alg. 1), not search, Z3 or DP:
  - Independent objects first. Candidates are permutations of independent pairs.
  - Then chains: resolve leaf nodes one at a time. Candidate is the terminal pair.
  - Then cycles. A 2-object cycle becomes a **direct dual-arm swap**. A longer cycle: take adjacent pairs, one object goes to a buffer. Candidates are all adjacent pairs, with NeedBuffer set.
  - Last object: one arm does it, the other retracts.
- **Node-arm assignment**: pair up the front nodes of the removal sequence, e.g. (4,7), (7,8), (4,8). Order within a pair does not matter.
- Works directly with two arms. The baseline [Gao & Yu, IROS 2022] instead first finds an optimal single-arm plan and then splits it.
- **Not a full plan at once.** Each call returns only the **next step** (as a candidate list). Many removal sequences are kept implicitly. Greedy: no lookahead or backtracking stated.

## 5. Scheduler
- No separate scheduler. Ordering comes from the peeling rules. Timing is fixed by synchrony.
- **GPU selection among candidates (SDAR-M "SelectBestTask")**:
  - For each candidate pair, the start grasp is fixed by the previous motion. Arm poses for the goals are sampled.
  - Grasp angles are tried in an expanding order: two top-down grasps first, then side grasps with larger and larger approach angles.
  - For buffers, k non-overlapping buffer poses are sampled, with grasps for each.
  - **Batch IK in cuRobo**: about 256 IKs per batch on an RTX 4090. About 20 batches per selection, about 1.7 s.
  - The "best" candidate is chosen by **IK feasibility**. The paper says "lowest cost" but does not define the cost.
- The best-first sampling depth depends on compute budget, parallelism and how many samples are feasible.

## 6. Skills
- Fixed and implicit (no operator language):
  - **pick** and **place** with a 2-finger gripper, top-down or side grasps at sampled angles;
  - **buffer** placement (temporary relocation);
  - **dual-arm swap** for 2-object cycles (both arms hold objects at the same time);
  - **retract** (idle arm goes to its retract pose).
- Gripper OPEN/CLOSE fires when an arm reaches its start or goal.
- No handover, joint carry, push or stacking.

## 7. Replanning, uncertainty, failure
- The DG and next step are recomputed each iteration from the current (planned) state. In principle this is receding-horizon. Re-sensing between steps is not stated.
- **Motion-level failure recovery** (Alg. 2), a fallback chain at planning time:
  1. cuRobo MotionGen, joint dual-arm plan;
  2. **ArmUntangle**: a rule-based move that untangles the arms, then a second cuRobo plan;
  3. **Sequential single-arm** fallback: r1 acts while r2 waits at retract, then the reverse;
  4. failure.
- Deterministic, fully known poses. Skills are assumed to succeed once a motion is found. No model of slips, drops, pose noise or disturbances.
- Real robot uses ArUco-tagged cubes and a camera (Fig. 1). Whether perception closes the loop during execution is not stated. The authors list "richer perception and online feedback" as future work.
- What probabilistic modelling would add:
  - **Score candidates by expected success, not IK feasibility alone.** MotionGen alone often fails (SDAR-T+cuRobo: 49 % success), and motion planning takes 91 % of the time. A learned P(MotionGen success | pair, grasp angles, arm proximity) could rank candidates and skip ones likely to need ArmUntangle or the sequential fallback.
  - **Grasp-angle success prior.** Side grasps on cuboids are riskier than top-down ones. Expected cost = time + P(fail)·recovery cost would pick angles more robustly than "first feasible".
  - **Probabilistic DG edges.** With pose noise, footprint overlap becomes a probability. Edges with small margins could be treated as soft, or buffers chosen far from likely conflicts.
  - **Buffer choice under uncertainty.** Of the k sampled buffers, prefer ones least likely to block future goals or the other arm.
  - **Closed-loop recovery.** The DG is already rebuilt each step. Rebuilding it from observed (posterior) poses after each step would give recovery from drops or nudges almost for free.

## 8. Outcome / objective
- Measured: **success rate**, **execution time** (wall-clock robot time), **number of actions** (sum over both arms), and compute time. There is no single explicit optimised cost.
- Both arms are busy by construction (paired sub-tasks). The only exceptions are the last object, buffer steps and the sequential fallback. The paper criticises the baseline's D7 plan, where one arm holds an object while idle.
- Travelled distance: not stated.
- Results (simulation; mixed cases M0–M15 with 12 objects each, plus S4–S12, D6–D12, R4–R18):
  - **Success**: SDAR 100 %, baseline 85 %. SDAR-T+baseline MP 98 %, baseline TP+SDAR-M 96 %, SDAR-T+cuRobo 49 %, baseline TP+cuRobo 11 %.
  - **Execution time**: baseline is about **2.8×** slower (median of Fig. 8; text says "nearly three times", "60+ % reduction"). Same motion planner, SDAR-T vs baseline TP: >60 % time saved. The motion planner is the dominant factor.
  - **Actions**: SDAR-T is fewer or equal in nearly all cases. Baseline/SDAR ratio up to about 1.2 (single cycle), parity on random cases. Exception: D7, where the baseline uses fewer actions.
  - **Compute**: about 5 s per dual-arm sub-task. IK selection 0.52 s/step (9 %), motion planning 5.17 s/step (91 %). Python, i9-14900K + RTX 4090.
  - Real robot: 2× UR5e + Robotiq 2F-85, 10 wooden cuboids forming the letters of "ICRA2026". Collision-free, executed in parallel.

## 9. Long horizon? Coordinated motion?
- **Non-monotone: yes.** Cycles are broken with buffers or swaps. Up to 18 objects and about 18 actions (Fig. 6). Built greedily, one step at a time.
- **Phase/temporal sync: strict, at sub-task level.** Both arms go ToStart together, grasp, then go ToGoal together and release. The authors call "synchronous" the "elephant in the room". Asynchronous coordination is left as future work.
- **Spatial sync**: cuRobo plans both arms jointly, giving collision-free close-proximity motion. ArmUntangle resolves arm-arm entanglement. This is collision avoidance only; there is no coupled constraint.
- Cooperation: parallel pick-place, plus the **swap** primitive (needs both arms holding at once). No shared object manipulation.

## 10. Generalisation to new tasks
- No learning. Each instance is solved online from start and goal poses.
- Any SE(2) tabletop rearrangement of graspable objects works with no change. Both arms must reach the whole workspace (an assumption).
- New task types (stacking, other skills, other objects) need new DG semantics and peeling rules, and possibly new grasp samplers. Not addressed.
- k > 2 arms: future work ("what a k-arm system can achieve").

## 11. Limitations
- Strict synchrony: a fast arm waits for the slow one.
- Greedy, rule-based next-step planning. No optimality guarantee, no lookahead. Selection by IK feasibility; the cost is not defined.
- Motion planning dominates (about 5 s/step), so "near real-time" rather than real-time.
- Fallbacks keep success at 100 % by giving up parallelism (sequential mode). How often they fire is not stated.
- Deterministic, open-loop as described. No modelling of execution failure or perception.
- Cuboids on a plane. No stacking, handover or joint carry. Both arms assumed to reach all of W.
- Single baseline family ([20] and its hybrids). Number of trials per case and variance not stated.
