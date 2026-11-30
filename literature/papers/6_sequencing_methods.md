# Two-arm task sequencing and scheduling: search, DP, optimization, learned, LLM
Ways to find the action sequence and arm assignment with the shortest makespan. Section 1 relates the algorithm families to our two solvers: [oracle.py](../../projects/search_based/oracle.py) (Dijkstra) and [smt_planner.py](../../projects/z3_smt/smt_planner.py) (Z3). Sections 2–4 list papers.

## 1. Algorithm families

### Search (the family oracle.py belongs to)
- **Dijkstra / uniform-cost:** what the oracle does. Optimal, but expands every state cheaper than the goal (env3: ~2M states).
- **A\***: Dijkstra plus an admissible heuristic. Options: h_max, LM-cut, pattern databases, or a lockstep bound such as the larger of the two arms' remaining work. Same optimum, far fewer states.
- **Operator decomposition** (from multi-agent path finding, Standley 2010): expand a_L first, then a_R, as separate tree levels. Branching becomes |A_L| + |A_R| instead of |A_L| × |A_R|.
- **Symmetry / partial-order reduction:** prune joint steps that differ only in the order of independent actions, or by swapping two interchangeable arms.
- **Satisficing:** greedy best-first search or weighted A* with h_FF (Fast Downward / LAMA). Fast, not optimal. Anytime variants (ARA\*) improve the plan while time allows.
- **Conflict-based search (CBS):** plan each arm alone, then branch on constraints wherever the arms conflict (shared zones).
- **MCTS / UCT:** sampled search, which handles stochastic outcomes.

### Dynamic programming
- **Bellman / value iteration:** V(s) = min over a of [c + V(s′)]. Dijkstra is its label-setting form. LRTDP and LAO\* are versions for stochastic outcomes.
- **Held–Karp-style DP over subsets:**
  - state = (set of objects already done, L region, R region), with O(2^k · r²) states;
  - exact when the tasks are independent transfers; a handover is a third kind of transfer.
- **Time-augmented DP:** add each arm's remaining busy time to the state. This gives true makespan with arms that run asynchronously.

### Optimization (the family smt_planner.py belongs to)
- **SAT/SMT planning:** our Z3 planner. Fewest lockstep steps, proved optimal.
- **SMT with real-valued time (OMT, optimization modulo theories):** a real start time and duration per action; minimise the makespan C_max. This is true makespan, not lockstep.
- **MILP:**
  - variables: arm assignment x_{i,a}, start times s_i;
  - precedence: s_j ≥ s_i + d_i;
  - big-M no-overlap per arm;
  - objective: minimise C_max.
- **CP-SAT (OR-Tools):** one optional interval per (task, arm), a NoOverlap constraint per arm, and precedence constraints. This is the most direct model of dual-arm scheduling.
- **ASP (answer set programming, e.g. clingo):** the planning rules and constraints written as logic rules, with built-in optimisation statements.
- **Metaheuristics:** greedy with random restarts, local search, large-neighbourhood search (LNS), genetic algorithms.
- **Plan then schedule:**
  - a sequential PDDL plan → a partial order from its causal links → a schedule (list scheduling, CP or SAT);
  - logic-based Benders decomposition splits the problem into an assignment master problem and a scheduling subproblem.

## 2. Bimanual / multi-arm papers using these

| Paper | Method | Objective | Note |
|---|---|---|---|
| Behrens, Lange, Mansouri, ICRA 2019 ([arXiv 1901.07914](https://arxiv.org/abs/1901.07914)) | Constraint programming (OR-Tools), "ordered visiting constraints" | Makespan | Task allocation and motion scheduling solved together; dual- and multi-arm; 200 objects in under 1 min |
| Shome, Solovey, Yu, Bekris, Halperin, T-ASE 2021 ([arXiv 1810.12202](https://arxiv.org/abs/1810.12202)) | Optimal MILP; TOM heuristic (matching + TSP) | Transfer + travel cost | Synchronous, monotone two-arm rearrangement; ~2× better than one arm |
| Gao & Yu, IROS 2022 ([arXiv 2207.08078](https://arxiv.org/abs/2207.08078)) | Heuristic best-first search over a dependency graph, with buffers | Steps | Our [1_greedy.md](1_greedy.md) |
| Pan et al., IROS 2021 | Z3 planner with one action per arm per step, scheduler, motion-failure feedback | Steps | Our [3_TMP.md](3_TMP.md); closest to our planner |
| Chen et al., 2022 ([arXiv 2203.02475](https://arxiv.org/abs/2203.02475)) | MILP (vehicle routing with time windows + exclusion constraints) + multi-agent path finding | Makespan | Multi-arm assembly, up to 23 objects |
| Hartmann & Toussaint, PlanRob 2023 ([arXiv 2305.17527](https://arxiv.org/abs/2305.17527)) | Greedy descent with random restarts over assignment and sequence; multi-agent path planner scores each candidate | Makespan | Up to 30% lower makespan than greedy; up to 4 arms |
| Bertolucci et al., TPLP 2021 ([arXiv 2010.01164](https://arxiv.org/abs/2010.01164)) | ASP | Plan length | Baxter, articulated objects, macro actions |
| Zhang et al., Auton. Robots ([arXiv 2310.08802](https://arxiv.org/abs/2310.08802)) | MCTS over task skeletons + MIP grounding | Feasibility / cost | Collaborative multi-robot manipulation |
| Gao et al., 2024, MODAP ([arXiv 2404.06758](https://arxiv.org/abs/2404.06758)) | Sampling-based task planning + trajectory optimisation (cuRobo) | Makespan | Arms working close together; asynchronous pick-and-place |
| Zhang, Huang, Yu, 2025, SDAR ([arXiv 2512.08206](https://arxiv.org/abs/2512.08206)) | Dependency-graph decomposition; GPU motion planning picks the best of many candidate task plans | Plan quality | Non-monotone rearrangement; two UR5e |

Our [4_parallel_TMP.md](4_parallel_TMP.md) (SAT interleaving of a sequential plan) belongs to the plan-then-schedule group.

## 3. Learned policies (IL / RL)
- **Lee, Yang, Lim, ICLR 2020:** RL meta-policy picks a skill for each arm plus a behaviour embedding; bimanual Jaco. Cited by MAPLE.
- **Grannen et al., CoRL 2023, BUDS ([arXiv 2309.01087](https://arxiv.org/abs/2309.01087)):** IL with fixed roles, a stabilising arm and an acting arm; a classifier decides when to re-stabilise; 20 demos.
- **BiKC, 2024 ([arXiv 2406.10093](https://arxiv.org/abs/2406.10093)):** hierarchical IL. A keypose predictor (one per sub-stage) drives a consistency-model trajectory policy.
- **Dual-arm rearrangement for Cartesian robots, 2024 ([arXiv 2402.13634](https://arxiv.org/abs/2402.13634)):** task assignment as an MDP with the arms as two agents; attention policy; reward = −makespan.
- **Wang & Gombolay, RA-L 2020:** GNN scheduling policy (IL on small problems, DQN on large) for multi-robot scheduling with time and space constraints. Not bimanual, but transfers directly.
- **PLOI, Silver et al., AAAI 2021 ([arXiv 2009.05613](https://arxiv.org/abs/2009.05613)):** a GNN predicts which objects matter, and the planner runs only on those. The planner stays; learning only guides it.

## 4. LLM-based
- **LABOR, Chu et al., Humanoids 2024 ([arXiv 2404.02018](https://arxiv.org/abs/2404.02018)):** the LLM issues left/right commands using predefined spatio-temporal coordination patterns and a skill library; NICOL in sim.
- **LLM+MAP, Chu et al., 2025 ([arXiv 2503.17309](https://arxiv.org/abs/2503.17309)):** LLM → PDDL, then a multi-agent planner produces a parallel two-arm plan.
- **RoboPARA, ICLR 2026 ([arXiv 2506.06683](https://arxiv.org/abs/2506.06683)):** the LLM builds a task dependency graph, then a scheduler maximises parallel use of the two arms; X-DAPT dataset; 30–50% shorter execution (claimed).
- **RoCo, Mandi, Jain, Song, ICRA 2024 ([arXiv 2307.04738](https://arxiv.org/abs/2307.04738)):** one LLM agent per arm; they discuss a plan, and motion-planner feedback (collisions) is sent back until the plan is valid.
