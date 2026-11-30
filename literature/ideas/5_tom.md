# 5. Fast, High-Quality Dual-Arm Rearrangement in Synchronous, Monotone Tabletop Setups
Shome, Solovey, Yu, Bekris, Halperin · WAFR 2018 → IEEE T-ASE 2021 · [arXiv 1810.12202](https://arxiv.org/abs/1810.12202)

(Notes are from the arXiv/WAFR version. The T-ASE journal version may add material.)

## Summary
(#n = open problem n in [open_problems_bimanual](open_problems_bimanual.md) §4)

**Problem:** monotone dual-arm tabletop rearrangement: which arm moves which object, in what order, at minimum synchronized path cost. Also bounds the gain of a second arm and the cost of synchrony.

**Planner / scheduler:** TOM. A min-weight perfect matching (blossom) pairs objects across the arms, then an optimal TSP (Gurobi) orders the pairs. Edge costs are dRRT\* coordinated motion queries; the lazy variant re-solves after failed edges. The tour is the schedule.

**Limitations vs open problems:** monotone; no buffers, handover or shared objects (#1, #5, #6); strict sync, distance not time (#4); O(n²) dual-arm motion queries per scene (#8, #12); open-loop, recovery only by blocking edges at planning time (#13–#19).

## 1. Problem
- Two arms rearrange n objects on a table from start to goal poses. Starts and goals don't overlap (**monotone**: each object moved once).
- Find which arm moves which object and in what order, so that the synchronized dual-arm path has minimum cost. Also: how much does a second arm help, and how much does synchrony cost?

## 2. Symbolic only, or motion-aware?
- Motion-aware, in **two layers**:
  1. **Combinatorial layer**: assignment of objects to arms + ordering (matching + TSP, or MILP / exhaustive search).
  2. **Motion layer**: **dRRT\*** coordinated dual-arm planner. It gives the cost of every candidate transfer pair and transit pair.
- The combinatorial costs **are** coordinated motion-plan costs. Every edge weight needs a dual-arm motion query, and these queries dominate run time.
- **Lazy variant**: use precomputed shortest-path cost estimates instead of motion plans. Solve the combinatorial problem, then motion plan only the chosen sequence. On failure, block that edge and solve again.

## 3. World / scene representation
- No PDDL or predicates. The state is an **arrangement**: one stable pose per object. The task is (A_init, A_goal).
- Two graphs:
  - **Transfer graph G**: one vertex per object. Directed edge (A, B) means "arm 1 carries A while arm 2 carries B", weighted by the coordinated transfer cost.
  - **Transit graph G_Γ**: one vertex per matched pair, plus the arms' safe start configuration. Edges are coordinated moves from one pair's goals to the next pair's starts.

## 4. Task planner algorithm
- **TOM (Tour Over Matching)**, hierarchical:
  1. **Min-weight perfect matching** on G (Edmonds' blossom, O(n³ log n)). This fixes which objects are moved together and by which arm, minimising **transfer** cost.
  2. **Optimal TSP tour** over the matched pairs (Gurobi). This fixes the order, minimising **transit** cost.
- Justified by a lemma: for large n, transfers dominate the cost, so optimising them first loses little.
- **Optimal baselines**:
  - Exhaustive search over all pair sequences, O(n!).
  - **MILP**: a tour over the pair graph covering each object exactly once, with subtour elimination added lazily.
  - Both need O(n⁴) motion queries. TOM needs O(n²).
- Outputs the **whole plan at once**: a sequence of synchronized transfer/transit pairs.

## 5. Scheduler
- No separate scheduler. The TSP tour is the schedule.
- **Synchronous** by assumption: both arms transfer at the same time, then both move at the same time.
- After planning, **velocity tuning / smoothing** removes the waits caused by synchrony. It shortens execution time but not the distance cost. The appendix reports that the savings are not significant.
- **NO ACT**: a pair in which one arm does nothing, for when the arms can reach unequal numbers of objects.

## 6. Skills
- Only **transfer** (pick + carry + place) and **transit** (empty move), plus NO ACT.
- Kuka experiments: one top-down grasp per object pose; uniform cuboids.
- No handover, no regrasp, no push, and no cooperative manipulation of a single object.

## 7. Replanning, uncertainty, failure
- Replanning happens only **at planning time**: the lazy loop blocks failed transfer or transit edges and re-solves. Execution is open-loop.
- Deterministic and fully known.
- **Object non-interactivity** assumption: resting objects never obstruct transfers or transits. The lazy variant relaxes this, because motion planning is done in execution order with all objects present.
- What probabilistic modelling would add:
  - **Edge costs as distributions** (duration, failure chance) instead of a single arc length. The matching and TSP can then optimise expected or robust cost; both stay polynomial or MILP-solvable with expected weights.
  - **Grasp/place success probabilities**: the matching could avoid pairs that are risky together, e.g. both arms working in the same crowded area.
  - **Pose uncertainty**: inflate the collision region around the other arm's path, trading a little distance for robustness.
  - **Online re-matching**: after a failure, re-solve matching + TSP on the remaining objects. This is cheap, being polynomial plus a small TSP.

## 8. Outcome / objective
- Cost = **Σ over synchronized operations of max(arc length of arm 1, arm 2)** in C-space. This is a distance-based makespan proxy. Travelled distance is the objective, measured as the slower arm's distance per step.
- **Both arms are busy in every step by construction** (paired transfers), except for NO ACT pairs.
- Theory (planar disc arms, random starts and goals in a unit square):
  - Two arms can be arbitrarily better than one (Lemma 1), and are never worse (Lemma 2).
  - Asymptotically ½ the single-arm cost, plus an overhead of about 4πr·c_t per object for collision avoidance.
  - **Synchronous** two arms: ratio ≈ ½ when pick/drop cost dominates, about 0.64 when pick/drop cost and arm radius are both small. **Synchrony costs little.**
- Experiments (planar disc pickers; two 7-DoF Kukas; 50 runs, 300 s limit, dRRT\* 3 s per query):
  - TOM: 100 % success on pickers up to 24 objects. Cost close to MILP/exhaustive optimum, about ½ the single-arm cost.
  - MILP scales better than exhaustive search. Lazy variants scale far better than single-shot ones. Random split is worst on the Kukas.

## 9. Long horizon? Coordinated motion?
- Long horizon in object count (up to 24), but **monotone**: one grasp per object, no buffers, no non-monotone cases.
- **Phase sync: yes, strict.** Each step both arms transfer at once, then both move at once. Smoothing relaxes this afterwards.
- **Spatial coordination**: dRRT\* plans each paired motion in the composite space, so collision-free simultaneous motion in a shared workspace. The arms never manipulate the same object.

## 10. Generalisation to new tasks
- No learning. Each instance is solved from scratch, including O(n²) dual-arm motion queries (or precomputed heuristic estimates).
- Any **monotone pick-and-place** instance works with no change: give start and goal poses.
- Anything else (non-monotone, stacking, handover, articulated objects, tool use) is outside the formulation. Matching + TSP depends on "each object moved exactly once by one arm". The authors list non-monotone and k-arm cases as future work.

## 11. Limitations
- Monotone only. Starts and goals must not overlap. No buffers or regrasps.
- Strict synchrony in planning. Optimises distance, not true time.
- TOM is hierarchical: transfers first, then transits, so it is not globally optimal.
- Only pick-place and transit. One grasp per pose. Uniform cuboids.
- Assumes objects do not interact (only relaxed by lazy checking).
- Deterministic and open-loop. Recovery happens only at planning time, by blocking edges.
- Cost bounds hold only for the planar disc model. Experiments are simulation only, and the arms are mostly in a shared reachable region.
