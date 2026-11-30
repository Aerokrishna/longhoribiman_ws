# Bimanual / multi-arm task planning with search, optimization and scheduling — reading list

Ten papers that solve arm-role allocation, sequencing, synchronous / asynchronous coordination, makespan or travel
optimization, and replanning with **classical machinery** (SMT, constraint programming, MILP, tree search, MCTS,
trajectory optimization), not learned policies. Together they cover most of what `problem_statement.tex` asks for,
with optimality or bounded-quality guarantees and at scales of 20–100+ objects.

## Coverage

| # | Paper | Method | Roles | Sync | Async | Makespan | Distance | Replan / failures | Scale |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Pan et al., IROS 2021 | SMT (Z3) + scheduler + motion feedback | ✓ | ✓ | – | steps | – | motion failures → constraints | 2 arms |
| 2 | Pan et al., ICRA 2022 / T-RO 2024 | TAMP + MDP over failing actions; failures → constraints | ✓ | – | – | – | – | **✓ core topic** | real robot, 40 trials |
| 3 | Behrens, Lange, Mansouri, ICRA 2019 | Constraint programming (OR-Tools) | ✓ | ✓ | ✓ | ✓ | – | – | 200 objects < 1 min |
| 4 | Chen et al., 2022 (arXiv) | MILP (VRP with time windows) + multi-agent path finding | ✓ | ✓ | ✓ | ✓ | – | – | 23 objects |
| 5 | Shome et al., T-ASE 2021 | Optimal MILP + matching / TSP (TOM) | ✓ | ✓ | – | – | ✓ | – | 2 arms, analysis |
| 6 | Hartmann et al., T-RO 2023 | Optimization + space-time sampling planner, decomposition | ✓ | ✓ | ✓ | ✓ | – | – | 12 robots, 113 parts |
| 7 | Toussaint & Lopes, ICRA 2017 | Logic-geometric programming, multi-bound tree search | ✓ | ✓ | – | ✓ (cost) | ✓ (cost) | – | cooperative manip. |
| 8 | Zhang et al., Auton. Robots 2023 | MCTS over task plans + MIP | ✓ | ✓ | – | plan length | – | – | multi-robot |
| 9 | Gao et al., 2024 (MODAP) | Sampling task planner + trajectory optimization | ✓ | ✓ | ✓ | ✓ | – | – | dual arm, close proximity |
| 10 | Zhang, Huang, Yu, 2025 (SDAR) | Dependency-graph decomposition + GPU selection among candidate plans | ✓ | ✓ | – | ✓ | – | – | dual arm, non-monotone |

---

## 1. A General Task and Motion Planning Framework for Multiple Manipulators
Pan, Wells, Shome, Kavraki · IROS 2021 · [page](https://www.kavrakilab.org/publications/pan2021multiple_manipulators.html) · note: [papers/3_TMP.md](papers/3_TMP.md)
- Z3 task planner with simultaneous actions per robot; optimal in joint steps.
- Scheduler assigns robot–action permutations; falls back to sequential if none is feasible.
- Motion-planning failures go back to Z3 as constraints, then replan.
- Our `projects/z3_smt` planner is essentially this task layer.
- **For us:** sync allocation + handovers + replanning on geometric failure is done.

## 2. Failure is an Option (ICRA 2022) → Task and Motion Planning for Execution in the Real (T-RO 2024)
Pan, Wells, Shome, Kavraki · [ICRA 22](https://kavrakilab.org/publications/pan2022failing-execution.html) · [T-RO 24](https://www.kavrakilab.org/publications/pan2024-tamper.html) · [arXiv 2406.03641](https://arxiv.org/abs/2406.03641)
- Actions can fail; domain modelled as an MDP with unknown success probabilities, updated on failure.
- Baselines: Retry, and Replan with the failed action blocked; the MDP approach beats both in physics sim.
- T-RO: plans with gaps filled by closed-loop behaviours at run time; behaviour failures fed back as constraints.
- 40 real-robot trials: faster execution, fewer actions, higher success.
- **For us:** recovery and failure-aware planning are already studied, without a learned high-level policy.

## 3. A Constraint Programming Approach to Simultaneous Task Allocation and Motion Scheduling for Industrial Dual-Arm Manipulation Tasks
Behrens, Lange, Mansouri · ICRA 2019 · [arXiv 1901.07914](https://arxiv.org/abs/1901.07914)
- Allocation and motion scheduling solved together as constraint optimization (Google OR-Tools).
- Ordered Visiting Constraints describe tasks and their order; robot-independent task model.
- Makespan-optimized robot programs; dual-arm, multi-arm and connected machines.
- 200 objects in under a minute.
- **For us:** asynchronous, makespan-optimal dual-arm scheduling is solved at scale by CP.

## 4. Cooperative Task and Motion Planning for Multi-Arm Assembly Systems
Chen, Li, Huang, Garrett, Sun, Fan, Hofmann, Mueller, Koenig, Williams · 2022 (arXiv preprint) · [arXiv 2203.02475](https://arxiv.org/abs/2203.02475)
- High level: MILP for task allocation under precedence constraints (vehicle routing with time windows + exclusion).
- Collision constraints and movement durations in the MILP give feasible, low-makespan plans.
- Low level: multi-agent path finding for collision-free motion.
- Up to 23 objects (Lego, bars, plates, irregular blocks), heterogeneous robots.
- **For us:** allocation + timing + precedence as one optimization; preprint only (no venue found).

## 5. Fast, High-Quality Two-Arm Rearrangement in Synchronous, Monotone Tabletop Setups
Shome, Solovey, Yu, Bekris, Halperin · IEEE T-ASE 2021 (WAFR 2018) · [arXiv 1810.12202](https://arxiv.org/abs/1810.12202)
- Optimal mixed-integer model for two-arm rearrangement.
- TOM heuristic: matching for transfers, then a TSP for the arms' travel between objects.
- Analysis: synchronous execution adds only a small overhead.
- ~2× better than a single arm.
- **For us:** travel distance as an objective, and evidence that sync vs async matters little in this class (cf. our −4 %).

## 6. Long-Horizon Multi-Robot Rearrangement Planning for Construction Assembly
Hartmann, Orthey, Driess, Oguz, Toussaint · IEEE T-RO 39(1), 2023 · [arXiv 2106.02489](https://arxiv.org/abs/2106.02489)
- Decomposes the long-horizon problem into short-horizon subproblems over subsets of robots.
- Optimization for manipulation constraints + bidirectional space-time planner (unknown arrival times, i.e. asynchronous).
- Up to 12 heterogeneous agents, 113 parts; executed on two real arms.
- Follow-up: Hartmann & Toussaint, PlanRob 2023 ([arXiv 2305.17527](https://arxiv.org/abs/2305.17527)): greedy descent with restarts over assignment and order, scored by MAPF makespan; up to 30 % lower makespan than greedy, up to 4 arms.
- **For us:** long horizons and asynchronous coordination scale without learning.

## 7. Multi-Bound Tree Search for Logic-Geometric Programming in Cooperative Manipulation Domains
Toussaint, Lopes · ICRA 2017 · [listing](https://researchr.org/publication/ToussaintL17)
- Tree search over symbolic action sequences; each node evaluated by increasingly exact optimization bounds.
- Cheap relaxed bounds first (initial and final pose only), full path optimization only for promising sequences.
- Cooperative (multi-arm) manipulation with a joint task–geometry cost.
- **For us:** search with bounds instead of a learned value; same role as MCTS leaf values, but admissible.

## 8. Multi-Robot Geometric Task-and-Motion Planning for Collaborative Manipulation Tasks
Zhang, Chan, Zhong, Li, Kolapo, Koenig, Agioutantis, Schafrik, Nikolaidis · Autonomous Robots 47, 2023 · [arXiv 2310.08802](https://arxiv.org/abs/2310.08802)
- Stage 1: collaborative information per robot (reachability, occlusion, possible collaborations), via a MIP.
- Stage 2: MCTS explores task plans; grounding failures expand new task skeletons.
- Beats two state-of-the-art baselines on planning time, plan length and objects moved.
- **For us:** MCTS used where it pays: exploring task skeletons under geometric feasibility, with a model, not learned values.

## 9. Toward Holistic Planning and Control Optimization for Dual-Arm Rearrangement (MODAP)
Gao, Ye, Zhang, Huang, Yu · 2024 (arXiv) · [arXiv 2404.06758](https://arxiv.org/abs/2404.06758)
- Makespan-Optimized Dual-Arm Planner: sampling-based task planning + trajectory optimization (cuRobo).
- Arms work in close proximity with asynchronous pick-and-place; trajectories respect acceleration and jerk limits.
- Up to 40 % more time-efficient than an optimized version of the best prior method.
- Precursor: Gao & Yu, IROS 2022 ([arXiv 2207.08078](https://arxiv.org/abs/2207.08078)), heuristic search over a dependency graph — our [papers/1_greedy.md](papers/1_greedy.md).
- **For us:** real (not lockstep) dual-arm makespan comes from task–trajectory co-optimization.

## 10. High-Performance Dual-Arm Task and Motion Planning for Tabletop Rearrangement (SDAR)
Zhang, Huang, Yu · 2025 (arXiv, ICRA 2026 submission) · [arXiv 2512.08206](https://arxiv.org/abs/2512.08206)
- SDAR-T: decomposes the object dependency graph into dual-arm task plans, better than splitting optimal single-arm plans.
- SDAR-M: GPU motion planning picks the best synchronous motion plan among many candidate task plans.
- 100 % success on non-monotone, long-horizon rearrangement; two real UR5e.
- **For us:** current state of the art for dual-arm rearrangement, and it is search + optimization.

---

## What this means for the direction
- Discrete structure (who does what, in which order, handover vs shared surface vs push, sync vs async) is solved by SMT / CP / MILP / tree search, often optimally (1, 3, 4, 5, 7).
- Real makespan, asynchronous arms and travel distance are optimization objectives in 3, 4, 5, 6, 9, 10.
- Replanning and failing executions have classical treatments (1, 2): constraints fed back, or an MDP over action success.
- Our own runs agree: Z3 + event replanning succeeded in every perturbation; MCTS with Z3 guidance gave no gain on 18 long tasks; async scheduling of the same plans saves ~4 %.
- Open gaps the papers leave: success / duration models learned from execution, choice among several controllers per skill, risk of irreversible failures, perception → symbols. Learning is better aimed there than at the high-level sequencing itself.
