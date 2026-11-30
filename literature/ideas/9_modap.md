# 9. Toward Holistic Planning and Control Optimization for Dual-Arm Rearrangement
Gao, Ye, Zhang, Huang, Yu · arXiv 2024 · [arXiv 2404.06758](https://arxiv.org/abs/2404.06758)

(Notes are from arXiv v1, the only version.)

## Summary
(#n = open problem n in [open_problems_bimanual](open_problems_bimanual.md) §4)

**Problem:** cooperative dual-arm rearrangement across a shared table, minimising real execution time under velocity, acceleration and jerk limits.

**Planner / scheduler:** MCHS heuristic search gives a synchronous step plan (pick-place, handoff, lazy buffers). It is split into per-arm sub-task queues run asynchronously. cuRobo plans motions, with dual-goal sampling and priority yielding for arm–arm conflicts; Toppra time-parametrises each segment.

**Limitations vs open problems:** one-way pipeline: the task plan optimises steps and ignores motion, so no conditional-feasibility feedback (#2); sync vs async fixed by the pipeline, not chosen per step (#4); cubes, overhand grasps, handoff only (#1, #5); deterministic, open-loop, no recovery (#13–#19); demos and own baseline only (#20).

## 1. Problem
- Cooperative Dual-Arm Rearrangement (CDR): two arms on opposite sides of a table move n objects from a start to a goal arrangement, working in close vicinity.
- Goal: a task + motion plan with **short execution time** that respects velocity, acceleration and jerk limits. MODAP = Makespan-Optimized Dual-Arm Planner.

## 2. Symbolic only, or motion-aware?
- Motion-aware, but the pipeline is **one-way**:
  1. **Task plan (MCHS, from [7])**: synchronous action steps. Ignores motion.
  2. **Decomposition**: each action becomes a per-arm sequence of sub-tasks (TT / MT / GT, see 6).
  3. **Motion layer**: cuRobo plans each arm's current sub-task; conflicts resolved by dual-arm planning (Algo. 1–3).
  4. **Time-parametrisation**: Toppra on each dual-arm trajectory segment.
- No feedback from motion failures to the task planner is described.

## 3. World / scene representation
- No PDDL. State = **arrangement**: one SE(2) pose per object.
- Workspace W split by reachability: W1 (arm 1 only), W2 (arm 2 only), shared overlap. Overlap ratio ρ = |W1 ∩ W2| / |W1 ∪ W2|.
- Same-side start/goal → overhand pick-n-place. Otherwise → handoff.
- Full geometry in a calibrated digital twin (pyBullet); objects located by ArUco markers.

## 4. Task planner algorithm
- **MCHS** (Manipulation Cost-based makespan Heuristic Search, from the authors' IROS 2022 paper [7]): heuristic search that **minimises the number of action steps**.
- Each step: each arm does a pick-n-place, a coordinated handoff, or idles.
- Temporary storage via **"lazy buffer allocation"** (from [7], [22]).
- Outputs the **whole task plan at once**. Search details are in [7], not in this paper.
- Abstract claims IK sampling "during the task planning phase"; the body describes this only as dictated IK seeds in the motion layer (see 5).

## 5. Scheduler
- No separate scheduler. The synchronous MCHS plan is turned into **asynchronous** per-arm sub-task queues Π1, Π2. Each arm starts its next sub-task as soon as its current one ends.
- **Algo. 1** (loop until both queues are empty):
  - cuRobo plans single-arm trajectories τ1, τ2 for the current sub-tasks (self- and scene-collision only).
  - No inter-arm collision → merge until one trajectory ends.
  - Both arms on TT → **SampleDualGoal** (Algo. 2): shorter arm reaches its goal; other arm's config sampled in growing spheres (γ0 → γn, radius doubled) around where it would be, else along the straight line to its home config. cuRobo then plans dual-arm to that goal.
  - One arm on MT/GT → **PlanPartialPath** (Algo. 3): priority planning. That arm follows its fixed path; the other yields along a path toward home only as far as needed.
  - Case where neither arm can be replanned: avoided by extra collision clearance (MT paths are only a few cm).
  - Each segment sped up by **Toppra** (time-optimal path parametrisation).
- **cuRobo fixes**:
  - cuRobo alone cannot do CDR: it plans dual-arm motions **synchronously** (both arms reach goals together).
  - **IK seeds dictated**: MT seed = current config; TT seed = fixed config with end-effector 30 cm above the arm's reachable region. Avoids bad IK (e.g. elbow below gripper).
  - **Detour avoidance**: 32 overhand poses per arm → 1024 dual-arm configs; collision-free ones added to cuRobo's geometric graph.

## 6. Skills
- Task level: **overhand pick-n-place**, **handoff**, **idle**.
- Sub-task level:
  - **TT (traveling)**: moves between home / pre-pick / pre-place / pre-handoff poses; idle = TT with p1 = p2.
  - **MT (manipulation)**: straight line between pre-pose and pick/place/handoff pose (k cm above).
  - **GT (gripper)**: open/close, stay k timesteps.
- Fixed set. Cubes, top-down grasps, Robotiq 2F-85 on two UR5e.

## 7. Replanning, uncertainty, failure
- No online replanning or recovery. Plans are computed in simulation and **executed open-loop** (ServoJ joint-position streaming via ur_rtde, up to 500 Hz, both arms synchronised per cycle).
- Deterministic: known poses (ArUco once), skills assumed to succeed, perfect timing assumed.
- Only uncertainty studied: **sim2real tracking error** (RMSD ≈ 1° per joint, 5 mm end-effector at 1.57 rad/s). Called "negligibly small".
- What probabilistic modelling would add:
  - **Timing uncertainty in asynchronous merging**: merged τ1/τ2 is only collision-free if both arms hit their waypoints on time. A distribution over sub-task durations (or the measured RMSD vs speed curve) could set the inter-arm clearance, instead of a fixed margin.
  - **Handoff / grasp success probability**: MCHS could prefer pick-n-place over handoff in the overlap region when handoff is riskier, trading a step for reliability.
  - **Buffer choice under pose noise**: lazy buffer allocation could pick buffers with low collision probability given ArUco pose error.
  - **Receding-horizon re-execution**: Algo. 1 already plans sub-task by sub-task, so it could re-run from the measured state after a drop or slip; MCHS re-run on the remaining objects.

## 8. Outcome / objective
- Task layer: **fewest action steps**. Evaluated on **execution time** (makespan) and total C-space trajectory length (L2).
- Arms are not forced to be busy, but asynchrony removes idle waits; BL "has one arm idling in most of the execution".
- Baselines: **BL** (MCHS + yield-to-home conflict resolution, smoothed) and **BL-TP** (BL + Toppra). 20 random instances per point, 6–18 objects, ρ ∈ {0.5, 0.75, 1.0}, 500 s limit.
- Execution-time savings:
  - ρ = 0.5: **13–32 %** vs BL, **3–30 %** vs BL-TP.
  - ρ = 1.0: **29–44 %** vs BL, **11–40 %** vs BL-TP.
  - Typical 5-object, ρ = 1.0 case: BL-TP still 32 % slower.
  - ρ = 0.75 numbers: not stated in text (figure only).
- MODAP trajectories are **longer** yet faster. Computation time **2–3×** that of the baselines.
- Gain grows with overlap ρ (more conflicts to resolve).

## 9. Long horizon? Coordinated motion?
- Long horizon in object count: **up to 18 objects**, with buffers (non-monotone possible). Real demo: letter "A" → "R" with a handoff.
- **Temporal sync**: task plan is lockstep, but **execution is asynchronous** at sub-task level. How the two arms are timed to meet at a handoff: not stated explicitly.
- **Spatial sync**: handoff is the only coupled action. Otherwise arms just avoid each other: dual-goal sampling or priority yielding.
- No joint carry or bimanual holding.

## 10. Generalisation to new tasks
- No learning. Each instance solved from scratch.
- New CDR instance: give start and goal arrangements; works as is. New table layout needs new W1/W2 regions; real setup needs re-calibration (7 shared poses).
- New task types (stacking, articulated objects, tool use): outside the formulation; would need new task primitives and sub-task types. Not discussed.
- More than two arms: not discussed.

## 11. Limitations
- One-way pipeline: task plan optimises steps, not time, and ignores motion; no motion → task feedback.
- No optimality guarantee on execution time; "makespan-optimized" is heuristic.
- Neither-arm-replannable case avoided only by clearance, not solved.
- cuRobo has no dynamic obstacles, hence the custom yielding logic.
- 2–3× more computation; absolute planning times not reported in text.
- Deterministic, open-loop execution; no failure recovery.
- Cubes, overhand grasps, handoff only; two arms only.
- Real-robot evaluation is tracking accuracy (5 scenes, 4 cubes) plus demos; makespan comparison is simulation only, against the authors' own baseline.
