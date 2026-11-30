# 1. A General Task and Motion Planning Framework for Multiple Manipulators
Pan, Wells, Shome, Kavraki · IROS 2021 · [pdf](http://kavrakilab.org/publications/pan2021multiple_manipulators.pdf)

## Summary
(#n = open problem n in [open_problems_bimanual](open_problems_bimanual.md) §4)

**Problem:** multi-arm task and motion planning in a shared workspace: which actions, which arm, and collision-free motions, with the fewest synchronous steps.

**Planner / scheduler:** Z3 SMT (SAT-planning encoding, growing horizon) over PDDL with reachability regions. A scheduler grounds robot-to-action permutations per step, ranked by base-to-goal distance. RRT-Connect plans motions; failures go back to Z3 as constraints.

**Limitations vs open problems:** interaction vocabulary fixed to pick/place/handoff (#1, #5, #6); lockstep steps, not time (#4); regions hide conditional feasibility (#2) and cannot express in-between failed states (#14); open-loop, no recovery (#13–#19); every instance solved from scratch (#12).

## 1. Problem
- Multi-arm TMP in a shared workspace: find a task plan **and** collision-free motions with the fewest synchronous steps.
- Treating n arms as one composite robot blows up the task planner. They make it scale with simultaneous actions and a scheduler.

## 2. Symbolic only, or motion-aware?
- Motion-aware. There are **three layers**:
  1. **Task planner (Z3SIM).** Symbolic. Its only geometry is which reachability region each robot can reach.
  2. **Scheduler.** Knows the geometry. Assigns concrete robots to the actions of each step.
  3. **Motion planner.** RRT-Connect in the composite C-space. Each action has an IK goal sampler (grasp, place, handoff poses).
- Feedback: a motion failure becomes a **motion constraint** that blocks that (robot, action) grounding. The constraint is pushed onto the Z3 stack and the task planner replans incrementally.

## 3. World / scene representation
- **PDDL** domain + problem: actions, preconditions, effects, initial state, goal.
- Workspace discretised into **regions of unique reachability**. For 2 arms there are 3 regions: left-only, right-only, shared.
- Exact poses inside a region are not in PDDL. They are sampled online when the action is grounded.
- Full geometry (meshes, robots) exists only in the motion layer (DART sim).

## 4. Task planner algorithm
- **Z3 SMT, SAT-planning encoding** with a fixed horizon h. The horizon grows until the formula is SAT, so the plan has the **fewest steps** (optimal makespan in steps).
- Usual SAT-planning mutex is relaxed. They allow **one action per robot per step**, with cross-robot mutex: two simultaneous actions are allowed only if neither one's effects break the other's preconditions.
- Incremental solving: motion constraints are pushed onto the solver stack, so it does not restart from scratch.
- Outputs the **whole plan at once**: ℓ steps, each an n-tuple of actions (NO-OP allowed).
- The plan is **partially grounded**: if several robots can reach a region, the robot variable is left open.
- Not a heuristic search. The composite baseline needed Fast Downward (lazy greedy) because composite Z3 ran out of memory beyond 3 objects.

## 5. Scheduler
- Not a time scheduler. It **fully grounds robot-to-action assignments** per step.
- For n equally capable robots there are at most n! permutations per step. All are the same to the task planner, but not geometrically.
- It sorts the permutations by a heuristic: the **max Euclidean distance from robot base to action end-effector pose** (smaller is better). Then it motion plans them in that order.
- Per step:
  - try the next permutation;
  - if all fail, use a **sequential fallback** (run the step's actions one after another);
  - if that also fails, send **all** collected motion constraints to Z3 in one batch.
- When Z3 runs out of plans, the constraints are reset and the MP time budget is increased (MP failures may be time-outs, not true infeasibility).
- **Anytime**: the first plan may contain sequential fallbacks. The search ends when a plan with no fallback is found, which is the makespan-optimal coordinated plan.
- Gain: fewer task-planner calls, since up to n! groundings are checked per Z3 call.

## 6. Skills
- Fixed set of PDDL operators, written by hand for each domain.
- Benchmarks: **PICK, PLACE, STACK, UNSTACK, HANDOFF**, plus **NO-OP**.
- Real-robot demo adds **CLEAN** (wipe a region with a duster; the region must be free of objects).
- Cuboids with top-down grasps only.

## 7. Replanning, uncertainty, failure
- Replanning happens only **at planning time**, triggered by motion-planning failures. There is no execution monitoring and no online recovery. The plan is run open-loop.
- Fully deterministic: known state and geometry, every symbolic action assumed to succeed once a motion is found. There is no model of slips, drops, pose noise or disturbances.
- What probabilistic modelling would add:
  - **Success probability per grounding** (robot, action, region/pose). The scheduler could order permutations by expected success instead of Euclidean distance. A plan could then trade a few more steps for higher success. The authors' follow-up ([2] in papers.md, ICRA 2022) does this with an MDP over failing actions.
  - **Learned feasibility**: predict MP failure before calling RRT, which cuts the wasted MP + Z3 calls that dominate run time.
  - **Belief over poses/state**, to decide when to re-observe and replan during execution rather than only at planning time.
  - **Expected makespan**: retries and recovery cost enter the objective, instead of the nominal step count.

## 8. Outcome / objective
- Objective is **number of synchronous steps** (makespan in steps). Not wall-clock time, not travelled distance, not arm utilisation.
- Parallelism is a by-product: fewer steps means more simultaneous actions. Idle arms get NO-OPs, and nothing forces both arms to be busy.
- Distance appears only as the scheduler's ordering heuristic, not as a cost.
- Results:
  - Z3-simultaneous vs FD composite: optimal makespan, mostly faster. MT6: 10 steps in 70 s vs 27 steps in 21.5 s.
  - With the scheduler: higher success and usually fewer Z3 calls than without it.
  - Scales to **5 robots / 10 objects** (6 robots timed out at 35 min).
  - Real 2×UR5 CLEAN demo: 7 steps, 1.8 s.

## 9. Long horizon? Coordinated motion?
- Moderate horizon only: 3–6 objects, plans of about 4–10 steps. Includes non-monotone cases (Move Towers, Obstructed Pick, and CLEAN needs a temporary move).
- **Temporal sync**: strict lockstep. All arms start and end each step together, so a fast arm waits for the slow one.
- **Spatial sync**: simultaneous actions are planned as one coordinated motion in composite C-space. This is only collision avoidance, not a coupled constraint.
- HANDOFF is the only cooperative action. There is no joint carry, hold or stabilise. The authors list richer coupled actions as future work.

## 10. Generalisation to new tasks
- No learning, so there is nothing to transfer. Each instance is solved from scratch.
- New goal, same action set: write a new PDDL problem (goal + initial state). It works out of the box.
- New task type: write new PDDL operators, and an IK goal sampler for each new action. Re-discretise reachability regions for the new layout (the authors say this can be automated).
- New robot count: the encoding changes (one action slot per robot), but no redesign is needed.

## 11. Limitations
- Lockstep sync. Optimal in steps, not in time or path length.
- Scheduler permutes only robots, not objects, poses or grasps. Grasps are top-down only.
- Deterministic, full state, open-loop execution; no execution-time recovery.
- Geometry reduced to reachability regions, so many symbolically valid plans are geometrically infeasible. Search wastes time on them, and task planning dominates run time.
- Hand-written operators and samplers. Strategies outside the operator set (push, tool use, arm as fixture) can never appear.
- Small scale: ≤ 6 objects for 2 arms; times out at 6 robots.
- Arms coordinate only by avoiding each other and by handoff.
