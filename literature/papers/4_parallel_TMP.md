# Parallelizing Task and Motion Planning in Heterogeneous Dual-Robot Systems Using Satisfiability Solver
A post-plan layer. It takes a *sequential* PDDLStream plan for two arms (one fingered, one suction) in which every action already has its robot fixed, and turns it into a parallel two-arm schedule. The task planner is not changed. A SAT solver chooses how the two robots' work is interleaved, and collision checking decides which overlaps are actually allowed. The objective is shorter execution time and less idle time, not optimality.


## Methodology
*Input (Stage 1, sequential TAMP)* : PDDLStream gives a plan $\pi = [a_1 \dots a_k]$ with actions `pick`, `place`, `pass` (handover). Each action carries its robot $r(a)$ and its continuous parameters (grasp, pose, handover configuration), sampled by streams. Grasps are tagged by end-effector type. A derived predicate `SSafe` ensures a child is inserted relative to the parent's *sampled* pose. Laid out on a two-row timeline (one row per robot), the plan is **block-structured**: one robot works through a long segment while the other waits.

*Idea* : keep everything the planner decided (which robot does what, handovers, grasps, poses, primitive motions) and change only **when** things run.

### What "macro-interleaving" means
- **Macro** = schedule *groups* of primitives (one object's manipulation chain), not individual primitives.
- **Interleaving** = reorder these groups on a 2-row grid so the two robots **alternate** instead of working in blocks. Each place where one robot's group sits next to the other robot's group is a **switching point**, a candidate for overlap.
- A grid column is an **ordering position, not a time interval**. Real durations only come in at Stage 3.

```
sequential (block):   R1: X(a) X(b) Y(c)  -    -    -          interleaved:  R1: X(a)  -   X(b) Y(c)  -
                      R2:  -    -    -   Z(c) X(d) X(e)                       R2:  -   X(d)  -    -   Z(c) X(e)
```

### Steps
1. **Group** (per object, consecutive actions by the same robot; internal order is frozen):
   - $X(o)$ : pick → place (one robot moves the object);
   - $Y(o)$ : pick → pass (the giver's side of a handover);
   - $Z(o)$ : pass → place (the receiver's side).

   Each group belongs to its planned robot, giving row sets $\mathcal{G}_0$, $\mathcal{G}_1$.
2. **SAT encoding** on a $2 \times H$ grid, with $H = |\mathcal{G}_0| + |\mathcal{G}_1|$ (enough for a fully sequential order). There is one Bool $x_{r,t,e}$ for "element $e$ (a group or `Wait`) is in cell (row $r$, column $t$)". The constraints are:
   - *unique placement* : each group appears exactly once, and only on its own robot's row;
   - *one-hot cell* : each cell holds exactly one element (a group of that row, or `Wait`);
   - *handover coupling* : if $Y(o)$ is at $(r, t)$, then $Z(o)$ is at $(\bar r, t+1)$. Also, $Z$ can't be in the first column and $Y$ can't be in the last;
   - *switching* : if $X(o)$ is at $(r, t)$, the other row at $t+1$ must hold an $X/Y$ group, not `Wait`. This is what forces alternation;
   - *precedence* : orderings taken from $\pi$, and a child group (e.g. a peg) can only come after a column that holds its parent (the hole).

   Solved with Glucose3. **The first satisfying assignment is used; there is no optimization.** No geometry is encoded.
3. **Expand** each group back into its primitives (pick, place, …), giving a 2-row primitive grid with `Wait` cells.
4. **Propose overlaps** near the switching points: move a primitive into a neighbouring `Wait` cell so that both robots have a primitive in the same column. A move is allowed only if it keeps one primitive per robot per column, handover adjacency, and the order inside each group.
5. **Validate** every column that holds two primitives. Generate both trajectories and check robot–robot, robot–object, and object–object collisions. The conflict relation $E_{conf}$ is queried lazily, only for proposed pairs, and never enumerated.
6. **Repair** : on a collision, *defer* the conflicting block to the next admissible column and re-check the affected columns. In the worst case it falls back to the original sequential order.
7. **Execute** column by column. A column lasts as long as its longer primitive, and the other robot waits (**lockstep at the primitive level**).

*Formal view (stated, but not solved directly)* : find slots $t(a)$ with $t(a_i) < t(a_j)$ for precedence edges, $t(a_i) \ne t(a_j)$ for the same robot, and $t(a_i) \ne t(a_j)$ for colliding pairs. That primitive-level problem is NP-hard, so they split it into SAT on groups (steps 1–2) plus greedy geometric repair (steps 4–6).

### Results
- **Sim:** 15 scenarios: 5 task families (pick/place, peg–hole, combined with handovers) × 3 distances between the robot bases.
  - SAT scheduling takes < 1.2 s, against up to 7 s for the Temporal Plan Graph (TPG) baseline.
  - Execution time drops by up to ~20% vs sequential (e.g. 44.0 → 37.7 s).
  - Idle time is lower than TPG in 13/15 scenarios.
  - Closer bases → more overlaps rejected → smaller gain.
- **Hardware:** dual Panda, 3 six-object cases × 30 runs. Execution time drops 21.7–24.8%, and total time (planning included) 17–21%.

## Key Takeaways
- Same principle as our "decouple planning from scheduling" option: the planner fixes *what* and *who*, and a post-plan step decides *when*.
- Their ~20% gain comes from starting with a **fully sequential** plan in which one robot is always idle. Our planner already outputs joint parallel steps, so less is left to recover. This is consistent with our prototype (env1 78.0 → 75.2 s).
- The part we lack is **geometric validation of overlaps**: collision-check only the pairs actually proposed, and defer when unsafe. This is cheap, and it covers arm–arm collisions in shared regions (`mid`, `shelf`), which our symbolic model ignores.
- Grouping primitives into object-level chains keeps the SAT instance small.

## Limitations
- **Allocation is fixed.** Parallelism is bounded by the plan's robot assignment and handovers. If one robot has most of the work, little can be gained.
- **No objective.** SAT returns the first feasible interleaving. "Switching" is a hard heuristic constraint, not makespan minimization, and $H$ is fixed.
- **Still lockstep at the primitive level.** Columns are synchronized, so the shorter primitive waits. There are no real durations and no start-time offsets.
- **Precedence partly comes from the plan's order** (plus parent–child), not from a minimal causal analysis. The paper is vague on exactly which orderings are kept, so the result may be more conservative than needed.
- **Overlaps are only proposed locally** near switching points, and deferral is greedy. The method is neither complete nor optimal.
- **Domain-specific:** pick/place/pass chains, two robots, and handover = an adjacent $Y \rightarrow Z$ pair.
- **Evaluation:** the reference bound $T_{lb}$ ignores collisions, TPG was not run on hardware, and sim and hardware times can't be compared (different motion discretization).
