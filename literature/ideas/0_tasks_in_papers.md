# Tasks in the reviewed papers

# 10. High-Performance Dual-Arm Task and Motion Planning for Tabletop Rearrangement (SDAR)

Summary : Rule-based peeling of the object dependency graph (independents, chains, cycles) proposes candidate next-step object pairs, swaps or buffer moves. GPU batch IK (cuRobo) picks a feasible pair and plans synchronous dual-arm motion, with sequential fallbacks.

Tasks shown : non-monotone tabletop rearrangement of cuboids, SE(2) only, 2 arms (simulation)
- Random : random start and goal arrangements,
- Single cycle : start/goal give one dependency cycle, e.g. two objects that must swap places.
- Double cycle : two separate cycles, e.g. D7.
- Mixed : independent objects + chains + cycles, all with 12 objects 

Not shown : handoff, joint carry, stacking, async execution, execution-time failures or replanning.

# 9. Toward Holistic Planning and Control Optimization for Dual-Arm Rearrangement (MODAP)

Summary : MCHS heuristic search gives a synchronous step plan (pick-place, handoff, lazy buffers), split into per-arm queues executed asynchronously. cuRobo plans motions with dual-goal sampling and priority yielding for arm conflicts; Toppra then time-parametrises every segment.

Tasks shown : cooperative dual-arm rearrangement (CDR) of cubes, SE(2) only, 2 UR5e on opposite sides of a table
- Random CDR instances (simulation): 6–18 objects, 20 instances per point, workspace overlap. Same-side start/goal → overhand pick-n-place; other side → handoff; buffers when blocked. 

Not shown : stacking, other object shapes, joint carry, failure handling or replanning.

# 8. Multi-Robot Geometric Task-and-Motion Planning for Collaborative Manipulation Tasks

Summary : Precomputed reachability, occlusion and handover predicates form a task graph. A MIP generates task skeletons that move the fewest objects, MCTS searches over them, and reverse-search grounding samples placements and BiRRT trajectories. Steps are lockstep.

Tasks shown : monotone multi-robot pick-and-place among movable obstacles (PyBullet)
- Packaging : Kinova arms move goal objects into goal regions among movable obstacles, e.g. sort colored objects into boxes of the same color; 3–5 goal objects, 1 start region, 3 goal regions; handovers allowed; IK-only checks (no motion planning).

Not shown : non-monotone tasks, async execution, joint carry, execution failures.

# 5. Fast, High-Quality Dual-Arm Rearrangement in Synchronous, Monotone Tabletop Setups (TOM)
Shome, Solovey, Yu, Bekris, Halperin · T-ASE 2021 · [note](5_tom.md)

Summary : Two arms, monotone tabletop: min-weight perfect matching pairs objects across arms, then an optimal TSP orders the pairs. Edge costs are dRRT* coordinated motion costs; the lazy variant blocks failed edges and re-solves. Strictly synchronous.

Tasks shown : monotone tabletop rearrangement of uniform cuboids (each object moved once, starts and goals don't overlap), random instances, simulation only
- Planar disc "pickers": two disks hovering over a plane, can pick only directly above an object; up to 24 objects; 50 runs.
- Two 7-DoF Kuka arms across a table, objects in the shared reachable region, one top-down grasp per object.

Not shown : buffers, handover, non-monotone tasks, real robot.

# 4. Cooperative Task and Motion Planning for Multi-Arm Assembly Systems

Summary : Given precedence-constrained assembly tasks, a MILP (vehicle routing with time windows plus collision exclusion) assigns tasks, order and timing per arm. Priority-based search with SIPP then finds collision-free asynchronous timed paths on precomputed multi-modal roadmaps.

Tasks shown : multi-arm assembly with structural precedence and support holds (simulation)
- Lego Bridge: 2 arms, 17 bricks; one arm holds a brick while the other attaches the next.
- Puzzle Vault: 3 suction arms, 14 blocks.
- Truss Boat: 3 arms, 16 bars, cramped workspace.
- Card House: gripper arm + suction arm, 23 plates.

Not shown : handover, joint lift, non-monotone tasks, real robot, failures.

# 3. A Constraint Programming Approach to Simultaneous Task Allocation and Motion Scheduling for Industrial Dual-Arm Manipulation Tasks

Summary : Abstract steps are given as ordered visiting constraints. One constraint program (OR-Tools) jointly picks arm allocation, visit order, roadmap configurations and wait times, using a precomputed arm-arm collision table. Asynchronous arms; minimises makespan in seconds.

Tasks shown : industrial dual-arm cell, Nextage in Gazebo (simulation only)
- Sorting: pick colored objects from the table and drop each into the container for its color; each container is reachable by one arm only.
  - (a) 12 objects, high conflict; (b) (a) + 8 easy objects = 20; (c) random, 24 objects.
  - Compared with the collision-free lower bound and fixed-order time-scaling (Kimmel & Bekris style).
- Scalability: sorting like (b), 20 → 200 parts (+2 per run, 80 runs), 180 s limit.

Not shown : real robot, obstruction or temporary moves, joint-carry planning, failures.

# 1. A General Task and Motion Planning Framework for Multiple Manipulators
Pan, Wells, Shome, Kavraki · IROS 2021 · [note](1_tamp.md)

Summary : Z3 SMT plans over PDDL with reachability regions, one action per robot per step, growing the horizon for fewest steps. A scheduler tries robot-action permutations with RRT-Connect; motion failures return to Z3 as new constraints.

Tasks shown : tabletop block world, 2 UR5 in DART, 3 reachability regions, 3–6 cuboids, top-down grasps; actions PICK, PLACE, STACK, UNSTACK, HANDOFF; 50 random runs each (25 with starts/goals in the shared region)
- Flat to flat (FF): move blocks to new table spots; starts and goals may overlap, so possibly non-monotone.
- Flat to tower (FT): build two towers from flat blocks.
- Move towers (MT): rebuild two towers in a random block order (non-monotone).
- Obstructed Pick (OP3, OP4): target block hemmed in by 2–3 taller neighbours.

Not shown : async execution, joint carry, execution-time failures.

# 11. Parallelizing Task and Motion Planning in Heterogeneous Dual-Robot Systems Using Satisfiability Solver
Hatmabadi et al. · RAS 2027 · [note](11_sat_parallel.md)

Summary : Post-plan layer on a sequential PDDLStream plan. A SAT solver (Glucose3) interleaves object-centric action groups on a two-row grid; primitive overlaps are proposed, collision-checked, and deferred if unsafe. Robot assignments, handovers and grasps stay unchanged.

Tasks shown : heterogeneous dual-arm (finger gripper + suction cup) pick, place, handover (pass) and insertion
- Simulation: Objects up to 2 cubes, cylinder, slot, peg, hole; ≤ 2 insertions (peg into hole, cylinder into slot), ≤ 2 handovers (e.g. pass a part to reorient it before insertion). Family names not checked.
- Hardware: dual Panda, 3 six-object assembly cases, 30 runs each.
- Compared: sequential PDDLStream plan, Temporal Plan Graph (TPG, simulation only), SAT schedule.

Not shown : more than 2 robots, joint carry, failures or replanning.
