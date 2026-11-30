# 3. A Constraint Programming Approach to Simultaneous Task Allocation and Motion Scheduling for Industrial Dual-Arm Manipulation Tasks
Behrens, Lange, Mansouri · ICRA 2019 · [arXiv 1901.07914](https://arxiv.org/abs/1901.07914) · [code](https://github.com/boschresearch/STAAMS-SOLVER)

(Paper 2 in papers.md, ICRA 2022 / TAMPER, is single-arm and was skipped.)

## Summary
(#n = open problem n in [open_problems_bimanual](open_problems_bimanual.md) §4)

**Problem:** allocation, ordering and timed collision-free motion for industrial dual-arm cells where the abstract steps are already given.

**Planner / scheduler:** one constraint program (OR-Tools CP) over OVCs linked to per-arm roadmaps and a precomputed collision table. Arms run asynchronously; wait intervals are time-scaled; objective is makespan in seconds. No symbolic task planner.

**Limitations vs open problems:** decomposition and coupling constraints written by hand, so it cannot choose the interaction type (#1) or move to new tasks (#7); joint carry left to an unplanned controller (#5); fixed locations and roadmaps need recompute for new geometry (#8); offline, deterministic, open-loop: no detection, failed-state representation or response (#13–#16); simulation only (#20).

## 1. Problem
- Industrial dual-arm cells: the abstract steps are already known (e.g. from CAD/assembly data). What is open is **which arm does what, in what order, along which motion and with what timing**.
- They solve allocation, ordering and collision-free timed motions jointly as one constraint program (STAAMS), minimising makespan in seconds.

## 2. Symbolic only, or motion-aware?
- Motion-aware, but there is **no symbolic task planning**: the abstract plan is an input.
- It is **one integrated CP model**, not separate layers, with two submodels:
  1. **Task model**: OVCs, which hold actions, locations, arm choice and time intervals. It has no kinematics.
  2. **Motion model**: per arm, a sequence of roadmap configurations with wait/travel time intervals. It has no task information.
- **Connection Variables** link the two: "the i-th configuration of arm A's motion series must reach the j-th location of OVC ω". A single solver satisfies both submodels, so there is no failure-feedback loop.
- Arm-arm collisions are handled by a precomputed **collision table**: pairs of conflicting configurations may not be occupied at the same time.

## 3. World / scene representation
- No PDDL and no scene graph. The world is:
  - a finite set of **6-DoF locations** (container slots, holders, button, ...);
  - a **roadmap** per arm, i.e. a dense joint-space sample whose edges are weighted by travel time, with a location → configurations map;
  - **resources** that can be reserved exclusively (gripper, tool, workpiece holder);
  - **active components**: arms and machines, e.g. the molding machine door.
- Assumptions: controlled, unobstructed cell. All locations are known in advance and objects never obstruct each other. This makes offline roadmaps and collision tables possible.

## 4. Task planner algorithm
- There is no task planner. The solver is **constraint programming** (Google OR-Tools CP solver): backtracking search plus constraint propagation, with makespan optimisation.
- Custom variable order: locations → arm assignment → connection variables (order of visits) → horizon → configurations → time intervals (wait times = time-scaling).
- Value heuristics:
  - minimum value for connection and horizon variables, which favours short motion series;
  - random values otherwise;
  - Luby restarts in the time-scaling step.
- **Iterative deepening on the horizon** is inside the model: a horizon variable H per arm, with all configurations after H fixed.
- Outputs the **whole timed plan at once**. It is anytime: the first solution can come in 0.1 s and improves with more time.

## 5. Scheduler
- The whole method is a scheduler: allocation + ordering + motion timing in one model.
- Each arm has its own motion series with real time intervals, so arms run **asynchronously**. There is no lockstep.
- Last step is **time-scaling**: the solver picks the wait times that avoid collisions, resolve resource conflicts and satisfy inter-OVC timing constraints, without unnecessary waiting.
- Comparison: Kimmel & Bekris fix the order and only time-scale. Here the order is optimised too, and that consistently gives a lower makespan.

## 6. Skills
- No fixed skill library. An action is a **primitive at a location for a duration**: pick, place, drill, push button, hold in fixture, etc.
- An **OVC** is an ordered list of (primitive, location, interval) to be done by one arm, plus constraints within it. Pick-and-place is one 2-step OVC.
- Bimanual actions are made from **two OVCs coupled by constraints**:
  - Electrical check: ω_push's button interval must lie *during* ω_fixture's hold interval.
  - Bimanual container pick: grasp poses must be a compatible pair, the pick intervals end together and the place intervals start together.
- The joint carry itself is left to a separate "dedicated controller" that is not planned.

## 7. Replanning, uncertainty, failure
- None. The plan is computed offline and executed open-loop.
- Deterministic: known locations, expected travel times from roadmap edges, every action assumed to succeed.
- Future work they name: safe approximations for actions with unknown space occupancy or duration, e.g. under force/position control.
- What probabilistic modelling would add:
  - **Stochastic durations**: optimise a quantile of the makespan, or keep slack in the wait intervals, so that one slow pick does not cause a collision or break a sync constraint.
  - **Success probabilities per (arm, location, primitive)**: allocation could avoid risky reaches. Expected retry cost enters the makespan.
  - **Pose uncertainty**: inflate the collision table or reserve a margin.
  - **Online rescheduling**: CP can warm-start from the current plan when a failure or delay is detected, since the first solutions come in about 0.1–3 s.

## 8. Outcome / objective
- **Makespan in seconds** (real time, not steps). Travelled distance enters only through travel time. Arm utilisation is not an explicit goal, but good ordering keeps both arms busy.
- Sorting (12–24 objects, Nextage in Gazebo): converges in about 3 s and beats fixed-order time-scaling. Scenario (b) is near the collision-free lower bound.
- Scaling to **200 objects in < 180 s**: first solution at 1.1–1.37× the lower bound, settling at about 1.1×.
- Custom search order matters: the generic min-domain strategy is much worse at short time limits.

## 9. Long horizon? Coordinated motion?
- Long in action count (200 objects, hundreds of visits), but shallow in reasoning. There are no non-monotone or obstruction cases, because the decomposition is given.
- **Temporal sync: yes.** Inter-OVC constraints express "during", "end together", "start together" and ordering. The arms are otherwise asynchronous.
- **Spatial sync: partial.** Collision avoidance comes from the configuration-pair table, and the grasp pair for a bimanual pick must be compatible. The coupled closed-chain motion during a joint carry is not planned; it is delegated to a controller.

## 10. Generalisation to new tasks
- No learning, so each instance is solved from scratch.
- **New robot or layout, same task**: the OVC task model is reused unchanged. Only the motion model is swapped: robot model, seed and tuck configurations, kinematic chain names, static collision scene, workpiece locations. Roadmaps, collision tables and the location map are then generated automatically. Shown for Nextage → 2× KUKA iiwa.
- **New task**: write a new set of OVCs by hand (steps, locations and inter-OVC constraints). This is the costly part; they suggest natural language or demonstrations as future input methods.

## 11. Limitations
- The abstract plan is given. The method cannot decide **what** actions are needed (no clearing, no temporary moves, no handover discovery).
- Static, unobstructed cell with known locations. Objects never block each other.
- Motions limited to precomputed roadmaps. Collisions are checked only between discrete configuration pairs. Precompute cost is not reported.
- Offline, deterministic, open-loop: no failures, no feedback, no perception.
- Primitives are only "reach location + dwell". There are no contact-rich or trajectory primitives (welding is future work), and the joint carry is not planned.
- Simulation only (Gazebo). The search strategy needs hand tuning per use case.
