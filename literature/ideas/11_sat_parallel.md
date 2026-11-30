# 11. Parallelizing Task and Motion Planning in Heterogeneous Dual-Robot Systems Using Satisfiability Solver
Hatmabadi, Liu, Omer, Firouzipouyaei, Nowé, Vanderborght · Robotics and Autonomous Systems 207 (2027) 105772 · [doi](https://doi.org/10.1016/j.robot.2026.105772) · [video](https://youtu.be/Pzjnzdlk-1Q)

## Summary
(#n = open problem n in [open_problems_bimanual](open_problems_bimanual.md) §4)

**Problem:** idle arms in sequential TAMP plans. A feasible PDDLStream plan is turned into a parallel two-arm schedule without changing assignments, handovers or grasps.

**Planner / scheduler:** PDDLStream gives the sequential grounded plan. Scheduler: SAT (Glucose3) interleaves object-centric action groups on a two-row grid; primitive overlaps are then proposed, collision-validated, and deferred if unsafe. First SAT solution, no makespan objective.

**Limitations vs open problems:** parallelism added after planning, so roles and interaction type cannot change (#1); overlaps are synchronized pairs, the shorter primitive waits (#4); predefined grasps, handover and object poses (#7, #8); 75–80 s planning, open-loop, no recovery (#13–#18).

## 1. Problem
- Sequential TAMP plans (PDDLStream) run as one action stream, so one arm sits idle for long stretches even when steps are only weakly coupled.
- They add a **post-plan layer** that turns a feasible sequential plan into a parallel two-arm schedule **without changing the planner**: same robot assignments, handovers, grasps and placements.

## 2. Symbolic only, or motion-aware?
- Motion-aware, in **three stages**, one-way:
  1. **PDDLStream**: a sequential plan where every action is grounded by streams (pose, grasp and handover-grasp samplers with IK and collision checks). The robot for each action is fixed here.
  2. **SAT macro-interleaving**: object-centric action groups placed on a 2-row grid (one row per robot) to create cross-robot switching points. No geometry.
  3. **Primitive refinement + collision validation**: groups expanded back to primitives. Overlaps are proposed near switching points, and each one is checked by planning the motion segments and collision-checking them. Unsafe overlaps are **deferred locally**.
- No feedback to the task planner. A rejected overlap only falls back toward the original sequential order.

## 3. World / scene representation
- **PDDL** domain, problem and stream files. Predicates cover object placement, gripper state, handover conditions and assembled substructures (IsAssembled, SSupported).
- A derived predicate **SSafe** ties an inserted child to the specific sampled pose of its parent.
- Three graph or grid structures:
  - **Precedence graph E_prec**: grasp → place, handover coupling, parent → child assembly.
  - **Conflict relation E_conf**: pairs of primitives that collide if run together. Never enumerated; queried on demand.
  - **Boolean grid** x_{r,t,e}: robot row r × column t × element e (group or Wait).
- Grasps come from a **predefined set per object**, tagged by end-effector type (finger or suction). Handover configurations come from a **predefined set of cooperative poses**.

## 4. Task planner algorithm
- Task level: **PDDLStream** (adaptive planner) gives a sequential, grounded plan. Planning takes 8–50 s in simulation and 75–80 s on hardware.
- Interleaving: **SAT (Glucose3)** over groups:
  - X(o) = pick → place by one robot;
  - Y(o) = pick → pass (giver);
  - Z(o) = pass → place (receiver).
- Constraints:
  - each group exactly once, on its own robot's row;
  - one element per cell;
  - Y(o) at column t forces Z(o) at t+1 on the other row (handover locked);
  - after an X(o), the other row must not wait if a group is available (switching);
  - a parent's group comes before its child's.
- Horizon fixed to H = |G0| + |G1|. The **first satisfying assignment** is used: no optimisation and no makespan objective.
- Outputs the **whole schedule at once**, offline.

## 5. Scheduler
- The SAT stage + refinement **is** the scheduler. It sits on top of the planner.
- SAT columns are **ordering positions, not time**.
- An accepted overlap runs as a **synchronized primitive pair**: the column lasts as long as the longer primitive, and the other robot waits. No arbitrary start offsets are searched.
- Conflicting overlaps are deferred to the earliest later admissible column, keeping group order, handover adjacency and one-action-per-robot. In the worst case it returns to the sequential order.
- Baseline: a **Temporal Plan Graph (TPG)**, which adds slack after planning but checks no geometry.

## 6. Skills
- Fixed PDDL actions: **pick, place, pass (handover)**, plus **insertion** (peg–hole, cylinder–slot).
- Heterogeneous end-effectors: **fingered gripper** and **suction cup**. A handover is used when the second grasp site cannot be reached by one robot, e.g. to reorient a part before insertion.
- No hold, joint carry or push. Insertion is not described as force-controlled.

## 7. Replanning, uncertainty, failure
- None online. The plan and schedule are computed offline and executed open-loop. Hardware objects start at **predefined poses**.
- Deterministic: every grounded action is assumed executable, and validation only checks collisions.
- Future work: "limited online adjustment under execution-time disturbances".
- What probabilistic modelling would add:
  - **Duration uncertainty**: overlaps are lockstep pairs sized by the longer primitive. Duration distributions (the cited robust probabilistic STN work) could set column lengths and keep overlaps safe when one primitive runs late.
  - **Collision margin under pose noise**: E_conf queries are binary. A collision probability under object and tracking error would decide which near-contact overlaps to keep. Near-contact motion is why TPG was excluded from hardware.
  - **Success-aware deferral**: when a conflict forces deferral, defer the block with the higher failure risk (suction vs finger, insertion vs transfer), not just the first conflicting one.
  - **Handover reliability**: predefined handover poses with a success prior would let the planner choose between a handover and a single-robot route.

## 8. Outcome / objective
- Measures: **execution time**, **total idle time** (both arms), **schedule horizon** vs the lower bound T_lb (collisions ignored), and scheduling compute.
- Objective in practice: **reduce idle time** by creating switching points. No travelled-distance metric.
- Simulation (15 scenarios: 5 task families × base distances 0.9 / 1.0 / 1.16 m; up to 2 cubes, cylinder, slot, peg, hole; ≤ 2 insertions, ≤ 2 passes):
  - SAT scheduling ≤ 1.2 s; TPG up to 7.0 s.
  - Execution time, e.g. scenario 10: 43.6 s sequential → 41.0 TPG → **35.2 SAT**. Abstract: up to **19.8 %** in six-object scenes.
  - Idle time lower than TPG in **13 of 15** scenarios. Scenarios 6 and 11 (one cube) show a slight increase.
  - Gains are smaller at 0.9 m: more overlaps are rejected and deferred.
  - SAT horizon approaches T_lb more often than TPG.
- Hardware (dual Panda, 3 six-object cases, 30 runs each):
  - execution 470.0 → **353.7 s (−24.8 %)**, 517.1 → **404.6 s (−21.7 %)**, 518.0 → **405.0 s (−21.8 %)**;
  - total time (planning + execution) −17 to −21 %;
  - the macro schedule reaches T_lb in all three cases; validation pushes the final horizon above it.

## 9. Long horizon? Coordinated motion?
- Short horizon: 2–6 objects, schedules of about 3–15 slots.
- **Temporal sync**: handovers are locked (Y then Z in adjacent columns). Overlaps are **lockstep primitive pairs**. Otherwise the arms run interleaved.
- **Spatial coordination**: collision avoidance only (robot–robot, robot–object, object–object), checked along trajectories. Handover is the only coupled action.
- Cooperation comes from **heterogeneity**: one end-effector reaches a grasp site the other cannot.

## 10. Generalisation to new tasks
- No learning. PDDLStream re-plans each instance; the post-plan layer is reused unchanged.
- New hardware needs: robot model, collision geometry, end-effector capabilities, **grasp templates, approach distances, handover configurations** (authors).
- New task types need new PDDL actions and streams.
- Only **two robots**: the two-row grid and pairwise constraints don't extend directly; the authors say larger teams need new representations.

## 11. Limitations
- Cannot change robot assignment, handover choice or grasps; parallelism is limited to what the sequential plan allows. If the plan has no cross-robot structure, the result stays sequential.
- First SAT solution only. No optimality or completeness (authors).
- Columns are not time: overlaps are synchronized pairs, so the shorter primitive waits.
- Dense shared workspaces → many validation deferrals and smaller gains.
- Deterministic and open-loop; objects at predefined poses; no recovery.
- Predefined grasp sets and handover poses.
- Two robots only. TPG baseline not run on hardware. Simulation and real runs use different joint step sizes (Δq 0.2 vs 0.04), so their times aren't comparable.
