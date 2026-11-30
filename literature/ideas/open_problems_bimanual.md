# Classical bimanual planning: limitations, state representations, open problems, and the silo framework

Built from the template notes in this folder:

| # | Note | Paper |
|---|---|---|
| 1 | [1_tamp](1_tamp.md) | Pan IROS 21: Z3 + scheduler |
| 3 | [3_cp](3_cp.md) | Behrens ICRA 19: CP / OVC |
| 4 | [4_milp_mapf](4_milp_mapf.md) | Chen 22: MILP + MAPF |
| 5 | [5_tom](5_tom.md) | Shome T-ASE 21: matching + TSP |
| 8 | [8_mcts_mip](8_mcts_mip.md) | Zhang AuRo 23: MIP + MCTS |
| 9 | [9_modap](9_modap.md) | Gao 24: MODAP |
| 10 | [10_sdar](10_sdar.md) | Zhang 25: SDAR |
| 11 | [11_sat_parallel](11_sat_parallel.md) | Hatmabadi RAS 27: post-plan SAT parallelisation |

Paper 2 is single-arm. Notes 6 and 7 are not in the folder.

---

## 1. Combined limitations (papers 1–11)

| Limitation | Papers |
|---|---|
| Deterministic world, full state, every action assumed to succeed | all |
| Execution open-loop. "Replanning" happens only at planning time, after motion-planning failures | all (10 has motion-level fallbacks only) |
| Rigid, known, simple objects: cuboids, top-down or fixed grasp sets | 1, 5, 8, 9, 10, 11 (4: glued parts; 3: known locations; 11: objects at predefined poses) |
| Interaction vocabulary is pick / place / handover / swap / buffer / support-hold; 11 adds insertion | all |
| No joint carry, closed-chain motion, push, tool use or arm-as-fixture | all (3 and 4 hand off the coupled phase to an unplanned controller) |
| Handover points given by hand. 1 and 9 don't say how handover poses are chosen; 3, 4, 5, 10 have no handover | 8, 11 |
| Geometry reduced to hand-made abstractions: reachability regions, fixed locations, grasp sets | 1, 3, 8, 9 |
| Heavy per-scene precompute: roadmaps, collision tables | 3, 4 (741–1289 CPU-h), 5 (O(n²) dual-arm queries) |
| Decomposition or precedence given as input; the planner decides who/when, not what | 3, 4 |
| Lockstep sync: the fast arm waits | 1, 5, 8, 10; 9 only at task level; 11 within each overlapped primitive pair |
| Parallelism added only after planning: assignment, handovers and grasps cannot change | 11 |
| Objective is a proxy (steps, objects moved, max-distance), not real time | 1, 5, 8, 9 (task layer) |
| Monotone only: no buffers or regrasps | 4, 5, 8 |
| Hierarchy without feedback: task → motion is one-way | 4, 9, 10, 11 |
| Incomplete or greedy search, no optimality on the full problem | 4 (PBS-AT), 5 (TOM), 10 (greedy rules), 11 (first SAT solution) |
| Small or unclear real-world validation | 3, 4, 5: sim only; 9, 10: demos only; 11: 3 cases × 30 runs, the most systematic real test |
| Each instance solved from scratch; nothing learned or reused | all |

---

## 2. What classical / optimisation methods have not explored, and what remains a bottleneck

### Not explored in any of the 10
- **Execution-time failure**: drops, slips, displaced or removed objects, partial skill completion.
- **Uncertainty in any form**: pose noise, skill success probability, duration variance.
- **Physical cooperation beyond handover**: holding or stabilising during contact, joint carry, bracing, active presentation for insertion.
- **The second arm as an enabler**: changing what the other arm can do (push the container closer, tilt a plate, hold a lid). The other arm is treated only as a resource competing for space and time.
- **Non-prehensile and contact-rich actions**: push, slide, pivot, articulated objects (drawers, hinges, valves). Insertion appears only in 11, and is not described as force-controlled.
- **Deciding sync vs async per step**. It is fixed by the formulation; 9 is asynchronous only at execution level; 11 chooses overlaps only after planning, inside a fixed plan.
- **Task specification from a goal alone across task types**. New action types need new operators, OVCs, rules or samplers.
- **Perception → symbols**. Every paper reads poses from privileged state or ArUco tags.

### Bottlenecks that remain
- **Feasibility, not sequencing.** Sequencing and assignment are solved well, often optimally. The cost is in deciding what is geometrically possible, all existing ones are offline or costly to do online.
- **Coupling between the arms.** Feasibility for arm A depends on what B does: blocking, enabling, holding. All papers model it only as collision exclusion.
- **Latency.** Seconds to minutes per plan (1: 1–70 s; 4: minutes plus precompute; 8: 20–360 s; 10: about 5 s per step; 11: PDDLStream 75–80 s on hardware). That is too slow to re-plan during execution.

---

## 3. Common ways to represent the state and world

| Representation | Used in | What it captures | What it drops |
|---|---|---|---|
| **Symbolic predicates (PDDL / SMT)** | 1; 11 (PDDLStream: predicates + samplers for poses, grasps, handovers) | object relations, holding, which robot reaches which region, assembly support | poses inside a region (1), contact, forces |
| **Time-slot Boolean grid** (robot × slot × action) | 1 (SAT horizon), 11 (2-row grid) | who does what in which slot, exclusivity, handover adjacency | real durations (11: slots are ordering, not time), geometry |
| **Arrangement** (one pose per object) | 5, 9, 10 | object positions | arm state beyond held/free; physics |
| **Object graphs** (dependency / precedence / blocking) | 4 (precedence tasks), 8 (CMTG), 10 (dependency graph), 11 (precedence + on-demand conflict relation) | ordering constraints from overlap or occlusion | why an edge holds (geometry), uncertainty in the edge |
| **Configuration roadmaps + collision tables** | 3, 4, 5 (dRRT\*) | arm motions and timing, arm–arm conflicts | everything not sampled; scene changes need recompute |
| **Mode graphs** (Free / Carry / Hold) | 4 | contact mode of each arm and object | modes outside the graph (push, pivot, joint carry) |
| **Discrete locations + resources** | 3 | fixed 6-DoF poses, exclusive resources (gripper, tool) | any pose not listed |
| **Binary geometric predicates from motion queries** | 8 (Reachable, Occludes, EnableHandover) | feasibility facts per robot | graded or conditional feasibility |
| **Workspace partition** (left / right / shared, overlap ratio) | 1, 9 | which arm can act where | anything finer than a region |

What all of them share:
- discrete;
- fully observed;
- one deterministic successor per action;
- arm state limited to holding/free;
- no forces, contact or stability;
- no belief over state;
- no representation of a partly done or failed action.

---

## 4. Problems to solve for general bimanual coordination with online recovery

### A. Coordination
1. **Interaction-type choice.** For a given scene and goal, when should the arms act independently, hand over, support, move jointly, or have one enable the other? This is a decision, not a fixed operator.
2. **Conditional feasibility.** What arm A can do depends on what arm B does at the same time or just before. Feasibility is not a property of one arm.
4. **Temporal coupling.** Which steps need phase sync (simultaneous grasp, lift, release), which need only ordering, and which are free. Timing must be decided before roles are fixed.
5. **Spatial coupling.** Closed-chain constraints during joint manipulation, and holding forces during the other arm's contact. These go beyond collision avoidance.
6. **Exploiting side effects.** Contact with objects not being held (push, brace, catch) as a deliberate part of the strategy.

### B. Generalisation
7. **Abstraction that transfers.** Which state and action description stays valid across objects, layouts and tasks without re-deriving predicates or regions per scene?
8. **Feasibility in unseen geometry.** Predicting what is possible without per-scene precompute or exhaustive motion queries.

12. **Amortisation.** Planning cost per instance must fall with experience, not stay constant.

### C. Online recovery
13. **Detecting deviation.** Separating success, failure and "not yet done" mid-skill, and deciding at what granularity to monitor.
14. **Representing failed states.** Slipped grasp, half-inserted peg, object dropped between regions. Today these cannot be expressed. Our own Z3 baseline fails the same way: a pushed basket lands between regions, so there is no region and no plan.
15. **Response choice.** Retry, switch controller, switch strategy, swap arm roles, or replan from scratch. Each has a different cost and risk.
16. **Keeping progress.** Repairing without undoing completed sub-goals, and without breaking a coupled two-arm action halfway through.
18. **Reaction time vs plan quality.** A recovery decision is needed within the time scale of the disturbance, while the other arm may still be moving.
19. **Opportunism.** Using the new state when it helps (an object dropped closer to the other arm), not just restoring the old plan.

### D. Evaluation
20. **Benchmarks without disturbances.** None of the 10 papers measures recovery. A fair test needs scripted drops, displacements, removals and unreachability.
21. **Metric.** Steps, makespan, distance, success under disturbance and planning latency all disagree. Which one defines "better coordination"?

---
