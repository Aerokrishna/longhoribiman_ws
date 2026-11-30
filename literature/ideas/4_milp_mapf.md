# 4. Cooperative Task and Motion Planning for Multi-Arm Assembly Systems
Chen, Li, Huang, Garrett, Sun, Fan, Hofmann, Mueller, Koenig, Williams · 2022 (arXiv preprint) · [arXiv 2203.02475](https://arxiv.org/abs/2203.02475) · [video](https://youtu.be/hknZwLZowds)

## Summary
(#n = open problem n in [open_problems_bimanual](open_problems_bimanual.md) §4)

**Problem:** multi-arm assembly with structural precedence and support holds: assign tasks to 2–3 arms and plan asynchronous timed trajectories with low makespan.

**Planner / scheduler:** MILP (Gurobi; vehicle routing with time windows plus collision exclusion on mode-changing edges) for assignment, order and timing; then PBS-AT (priority-based search with SIPP) for collision-free paths on multi-modal roadmaps.

**Limitations vs open problems:** tasks and precedence are inputs, so what to do and which interaction (#1) are not decided; no handover or joint lift (#5); about 1000 CPU-h of collision annotation per structure (#8, #12); strict hierarchy, no backtracking; open-loop, simulation only, no recovery (#13–#16); too slow to replan online (#18).

## 1. Problem
- 2–3 fixed-base arms, possibly with different end-effectors, assemble a structure in close proximity. Parts have structural precedence, and some parts must be **held** while another is attached.
- Goal: assign tasks to arms and plan collision-free, **asynchronous** timed trajectories with low makespan.

## 2. Symbolic only, or motion-aware?
- Motion-aware, as a **strict three-phase hierarchy with no backtracking**:
  1. **Roadmap generation + collision annotation.** A multi-modal PRM per arm. Pairwise swept-volume collisions (robot–robot, robot–object, object–object) are precomputed.
  2. **Task assignment (MILP).** A relaxed problem on an abstract "plan roadmap" per arm. It includes travel-time lower bounds and collisions on **mode-changing edges** (grasp, attach, detach) only.
  3. **Path finding (PBS-AT).** Priority-based multi-agent path finding on the full roadmaps produces collision-free timed paths that follow the assignment.
- If phase 3 fails there is no feedback to phase 2. To make that rare, the MILP includes the critical manipulation collisions; without them "the system fails ... for most assembly problems".

## 3. World / scene representation
- No PDDL. Two inputs per arm:
  - **Mode graph.** Modes Free, Carry(o), HoldG(o). Primitives Transit, Transfer(o), Detach(o), Attach(o), GraspG(o), ReleaseG(o).
  - **Precedence-constrained tasks ⟨T, P⟩.** A task is a sequence of primitives done by one arm. P gives partial orders between primitive start/end times, extracted from the design structure.
- Geometry lives in a **multi-modal roadmap** per arm. Vertices carry a mode and a grasp pose; edges carry a primitive, a grasp and a traversal time from joint velocity limits.
- Collisions are stored as **annotated pairs of swept areas** (edge or vertex conditions; object at start or at goal).

## 4. Task planner algorithm
- There is no symbolic planner. The tasks (assemble o, support o) are given; the planner chooses **who does which task, in what order, and when**.
- **MILP** solved with Gurobi, modelled as a vehicle routing problem with time windows plus exclusion constraints:
  - Per-arm path flow over its plan roadmap (start → tasks → goal).
  - Arrival times respect edge traversal times.
  - Each task goes to exactly one arm. Precedence on primitive times.
  - **Collision constraints**: mode-changing edges that collide must not overlap in time. Edges that hit an object's start or goal pose must come before its detach or after its attach.
  - Objective: makespan.
- Solved to optimality for the relaxed problem: first solution in 3–90 s, optimal in 10–175 s.
- **Path finding (PBS-AT)**:
  - High level: depth-first search over **priority orderings** between subplans, seeded by the precedence constraints. When two paths collide, it branches on which one has priority.
  - Low level: **recursive SIPP** (safe-interval A*) plans a subplan and the following subplans of the same arm together, with continuous time.
  - Incomplete, but biased toward short makespan.
- Outputs the **whole plan at once**: a timed trajectory per arm.

## 5. Scheduler
- Scheduling is part of the MILP: arrival and primitive times are decision variables, so allocation, order and timing are solved together.
- **Asynchronous**: each arm runs on its own clock. Synchrony appears only where precedence demands it.
- PBS-AT then **re-times and reroutes** inside the assignment: SIPP adds waits and picks detours ("spanned" vertices) when "highways" are blocked.

## 6. Skills
- Fixed primitives from the mode graph: **Transit, Transfer, Detach, Attach, GraspG, ReleaseG** (support hold).
- Each mode-changing primitive has a **skill sampler**: 24 grasps for Lego, 8 for other objects. Collision-free manipulation trajectories are sampled offline.
- Cooperation is the **support task** [GraspG(o), ReleaseG(o)]: one arm holds o at its goal while another attaches the next part.
- **No handovers and no joint lifting**: one arm per object at a time. Handover is listed as future work.

## 7. Replanning, uncertainty, failure
- None at execution time. The plans are simulation-only and open-loop.
- Fully deterministic: known geometry, light rigid objects, objects "glued" once assembled, exact traversal times.
- No replanning between phases: a PBS-AT failure ends the run.
- What probabilistic modelling would add:
  - **Duration uncertainty**: MILP with chance or robust time constraints. SIPP with safety margins in the safe intervals so delays don't cause collisions.
  - **Grasp/attach success probabilities** in the assignment: prefer arms and grasps likely to succeed. Expected rework enters the makespan.
  - **Online repair**: PBS-AT is fast (17–122 s), so after a delay or a failed attach, re-solving only the remaining subplans with fixed priorities would be feasible. The MILP and roadmap stages are not.
  - **Stability uncertainty**: decide support tasks from the probability that a part slips, instead of from fixed design rules.

## 8. Outcome / objective
- **Makespan** (time). No explicit distance or utilisation objective, but the makespan objective drives "each robot simultaneously productive, not idle".
- No baseline comparison or makespan numbers. Results are planning statistics only:
  - Domains: Lego Bridge (2 arms, 17 bricks, with holds), Puzzle Vault (3 suction arms, 14 blocks), Truss Boat (3 arms, 16 bars, cramped), Card House (gripper + suction arm, 23 plates).
  - MILP: up to about 19 k binaries, optimal in ≤ 3 min. PBS-AT: ≤ 2 min, ≤ 44 node expansions.
  - **Precompute dominates**: roadmaps take about 100 min per arm, collision annotation **741–1289 CPU-hours** (100 AWS CPUs in parallel).

## 9. Long horizon? Coordinated motion?
- Long horizon by count: 14–23 objects, 129–190 subplans. Assembly is **monotone**: no intermediate placements or regrasps.
- **Temporal sync: yes, through precedence.** For a support task, GraspG(B) must end before Attach(R) starts, and ReleaseG(B) must come after Attach(R) ends. This is phase-style coupling, encoded as start/end ordering.
- **Spatial coordination: close-proximity collision avoidance** in space-time (annotated collisions + SIPP). There is no coupled closed-chain motion: no joint carry and no handover.
- The arms work asynchronously in a shared, crowded space. This is the main difference from lockstep methods such as [1] and [5].

## 10. Generalisation to new tasks
- No learning. Each structure is solved from scratch, **including** the expensive roadmaps and annotations.
- A new structure needs:
  - new precedence-constrained tasks, extracted from the design, with support tasks annotated;
  - new grasp/skill samples;
  - a new multi-modal roadmap and collision annotation (hours on a cluster).
- New arm types need only a new mode graph and samplers (shown with gripper + suction).

## 11. Limitations
- Strict hierarchy, no backtracking. PBS-AT is incomplete.
- Huge per-structure precompute: about 1000 CPU-hours of annotation. They propose lazy or GPU collision checking as future work.
- Tasks and precedence are given. The method decides who/when/how, not what.
- One arm per object: no handover, no joint lift. Monotone only.
- Simplified physics: light rigid parts, glued on attach, parts delivered at the top of the structure in 3 domains.
- Deterministic, open-loop, simulation only. No makespan comparison against baselines.
