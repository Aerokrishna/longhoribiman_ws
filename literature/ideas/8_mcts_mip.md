# 8. Multi-Robot Geometric Task-and-Motion Planning for Collaborative Manipulation Tasks
Zhang, Chan, Zhong, Li, Kolapo, Koenig, Agioutantis, Schafrik, Nikolaidis · Autonomous Robots 47, 2023 · [arXiv 2310.08802](https://arxiv.org/abs/2310.08802)

(Journal extension of their CASE 2022 paper. It adds the roof-bolting study, the 2–6 robot scaling runs and more detail on grounding and the tree search.)

## Summary
(#n = open problem n in [open_problems_bimanual](open_problems_bimanual.md) §4)

**Problem:** multi-robot geometric TAMP among movable obstacles: which robot moves which object, where, in what order, and when to hand over, moving as few objects as possible.

**Planner / scheduler:** precomputed binary geometric predicates (reachability, occlusion, handover) form a task graph (CMTG). A MIP (CPLEX) generates task skeletons, MCTS searches over them, and reverse-search grounding samples placements and BiRRT trajectories. Timing is inside the MIP: lockstep, with robots reset home each step.

**Limitations vs open problems:** binary predicates miss graded or conditional feasibility (#2); predefined handover regions, no joint manipulation (#1, #5); monotone, synchronous (#4); predicates recomputed per scene (#8); 20–360 s planning, open-loop, no recovery (#13–#18).

## 1. Problem
- **MR-GTAMP**: several robots move goal objects into goal regions among movable obstacles. They must decide which robot moves which object, where to, in what order, and when to hand over.
- Monotone (each object moved at most once) and synchronous (robots start and stop each step together). Objective: short plans that move few objects.

## 2. Symbolic only, or motion-aware?
- Motion-aware: **three layers plus an MCTS outer loop**.
  1. **Phase 1: precompute collaborative info.** Motion-planner/IK queries per robot give binary predicates: ReachablePick/Place, OccludesPick, OccludesGoalPlace, EnableGoalHandover. Run in parallel, with one sim copy per robot.
  2. **Task-skeleton generator.** Builds a graph (CMTG) from the predicates, then a **MIP** gives skeletons: which robot moves which object with which grasp at which step. Placements and trajectories are left open.
  3. **Grounding.** A reverse search (from MAMO/RSC, Stilman 2007) samples placements and plans trajectories with BiRRT + IKFast.
- Interaction: if grounding is only partial, it returns the grounded suffix S′ plus newly blocking objects M\*. The MIP is called again for M\*, and the new skeletons become new tree edges. Grounding failures are tracked so dead branches are skipped.

## 3. World / scene representation
- **No PDDL.** Goal = conjunction of **InRegion(M, Re)**. Objects and regions have known, fixed shapes, with a fixed grasp set per (object, robot).
- **CMTG (collaborative manipulation task graph)**:
  - nodes: objects, and partially grounded actions ⟨M, Re, R_pick, R_place, g_pick, g_place⟩;
  - edges: action, block-pick, block-place.
- Precedence ("move the blocker first") comes from occlusion predicates computed on swept volumes.
- Full geometry is in PyBullet.

## 4. Task planner algorithm
- **MIP** (CPLEX) over the CMTG, with binary X^t per (object, action) and step:
  - objective: **minimise the number of moved objects**;
  - constraints: blockers moved first (pick and place precedence), each object moved at most once, **≤ 1 action per robot per step**, ≥ 1 action per step.
- The step limit T grows until feasible, so skeletons have few steps. Diverse skeletons come from adding "different solution" constraints. The max T and the max number of skeletons are hyperparameters, tuned per instance.
- **MCTS** over skeletons:
  - UCB with prior 1/|S̄|, which favours skeletons that move fewer objects;
  - reward 0 on failure, 1 + α/|S\*| for a full plan, and a partial reward ∝ grounded fraction for partial grounding (α = 1).
- Outputs the **whole plan at once**: a sequence of grounded joint actions (one action or wait per robot per step), with trajectories.

## 5. Scheduler
- **No separate scheduler.** The MIP assigns robots and time steps directly.
- Lockstep: all robots start and stop each step together, and return to their initial configuration after each step.
- A wait action lets a robot do nothing or move out of others' way (borrowed from Pan et al., note 1).

## 6. Skills
- Fixed set:
  - **pick-and-place** (same robot);
  - **handover** = pick-and-place with R_pick ≠ R_place, at a **predefined handover point**;
  - **wait**.
- Handovers only for goal objects. Box-moving domain has no handovers.
- Roof bolting: the roof bolter is treated as the second "robot". It receives the bolt by handover and places it.

## 7. Replanning, uncertainty, failure
- Replanning happens only **at planning time**: partial grounding causes new MIP calls and new tree edges. Execution is open-loop. No execution monitoring.
- Deterministic, **full observability** (authors: cannot handle perception noise). Every grounded action is assumed to succeed.
- The motivating scene is dynamic (workers leave tools around in the mine), but each step is planned offline from a known scene.
- What probabilistic modelling would add:
  - **Soft predicates**: replace binary Reachable/Occludes/EnableGoalHandover with success probabilities under pose noise. The MIP could then minimise expected moved objects, or cap the failure risk of a skeleton with a chance constraint.
  - **Handover vs. relocate trade-off**: a success probability for the fixed handover point would let the MIP choose clearing obstacles when the handover is risky.
  - **MCTS with stochastic rewards**: UCB already averages rewards. Grounding outcomes could be sampled (perturbed object poses), so the value reflects robustness, not one lucky grounding.
  - **Uncertainty-inflated V_fut**: grow the reserved swept volumes in reverse grounding to leave margin for execution error.
  - **Online reuse**: after a failure, recompute Phase-1 predicates on the observed scene and keep the tree's grounded suffixes as a warm start.

## 8. Outcome / objective
- Objectives: **number of moved objects** (MIP + reward) and **makespan in steps** (growing T). **No trajectory length or execution time**, which the authors flag as future work.
- Arm utilisation is not optimised. At least one action per step, so other robots may wait.
- Setup: 20 trials per instance, 1,200 s timeout. Baselines: **Ap1** = composite-robot RSC (DFS); **Ap2** = Pan et al. 2021 (note 1).
- Results (Ap1 / Ap2 / Ours):
  - PA5: success 100/80/100 %; time 5.6/6.1/**2.4 s**.
  - PA7: success 80/70/**100** %; time 39.8/10.5/**4.0 s**; moved objects 4.8/4.3/**4.1**.
  - PA10: success 55/40/**90** %; time 129.2/–/**19.6 s**; makespan 4.6/–/**4.2**.
  - BO8 (2 PR2s): success 85/35/**100** %; time 246.5/–/182.2 s; makespan 4.8/–/**3.4**; moved objects 7.6/–/**5.0**.
  - Ap2 has a slightly shorter makespan on PA7 (3.0 vs 3.1).
- Scaling (PA, 18 movable objects, 5 goal objects), 2→6 robots:
  - success 60/80/85/75/70 %;
  - time 148.4 → 362.7 s;
  - makespan 6.1 → **3.4**;
  - moved objects 8.9 → 7.7.
- Roof bolting (5 trials):
  - planning 144.1 / 100.8 s, of which **motion planning 143.4 / 100.2 s** and skeleton generation 0.6 s;
  - execution 250 / 270 s on a real ABB IRB 1600 + roof bolter.

## 9. Long horizon? Coordinated motion?
- Short horizons: about 3–6 steps, up to 18 movable objects. Monotone only, so swaps and Tower of Hanoi are excluded.
- **Temporal sync**: strict lockstep steps.
- **Spatial sync**:
  - concurrent trajectories must be collision-free with each other and with the objects others move;
  - a handover needs both robots at the shared handover point without colliding.
- In PA, motion planning is **omitted**: only the IK pick/place configurations are collision-checked. So arm–arm motion coordination is only really tested in BO and roof bolting.
- Handover is the only cooperative action. There is no joint carry or hold-while-acting.

## 10. Generalisation to new tasks
- No learning; every instance is solved from scratch.
- New goal in the same domain: give the InRegion goal and the scene. Phase 1 recomputes the predicates automatically.
- New domain needs:
  - regions, a grasp set per (object, robot), and **hand-chosen handover points**;
  - tuning of the max T and the skeleton count per instance.
- Action types beyond pick-place and handover are outside the formulation. Roof bolting had to be cast as one MR-GTAMP per step, with a predefined bolt target.

## 11. Limitations
- Monotone, synchronous, robots reset to their home configuration each step (authors).
- Predefined handover regions; handovers only for goal objects (authors).
- Full observability, open-loop execution (authors).
- Ignores trajectory length and execution time (authors).
- Occlusion info only for placing goal objects. It assumes free spots will always be found for relocated non-goal objects.
- Main failure mode: running out of skeletons.
- 5–6 robots give lower success and longer planning times (more clutter, harder arm–arm avoidance).
- PA has no real motion planning. Roof-bolting trajectories were smoothed by hand before execution.
