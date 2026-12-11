# Research Memory — Goal-Conditioned Bimanual Planning

A day-by-day log of progress and ideas for the project
**"Goal-Conditioned Coordination and Adaptive Planning for Bimanual Manipulation"**
(source of truth for the write-up: [../problem_statement.tex](../problem_statement.tex)).

## Conventions

- One file per working day: `YYYY-MM-DD.md`.
- Each daily file has the same sections: **Summary**, **Progress**, **Current formulation snapshot** (only when it changed), **Ideas**, **Open questions**, **Next steps**.
- Ideas that are mine/our decisions are written plainly; observations raised while reviewing are marked *(review note)*.
- When the formulation changes, record the diff against the previous day rather than rewriting from scratch.

## Log

| Date | Focus |
|------|-------|
| [2026-10-24](2026-10-24.md) | First write-up: problem statement, skill-silo formulation, proposed framework, related work (Wan et al. 2025, ARCH, TASP); decided on a PDDL-style symbolic state |
| [2026-10-25](2026-10-25.md) | PerAct²/RoboEval survey; sim/ set up (32 MuJoCo envs), skill silos σ1–σ8 on armos, hardcoded recipes for 22 tasks with 5-iteration results |
| [2026-10-26](2026-10-26.md) | PerAct² scene cleanup and per-task overrides; σ9 push silo; sim fixes (drawer-lock contacts, gripper chatter); recipe rework; tasks pruned; phase1.md written (89/90) |
| [2026-10-27](2026-10-27.md) | PDDL sketch: shared silo domain, drawer and set-the-table problems, Π_H output format (literature/ideas/plan_PDDL.md) |
| [2026-10-28](2026-10-28.md) | Joint-action (a_L, a_R) Z3 planner built (pddl/, projects/tmp/): 3 envs solved, optimal step counts proved, matched by Dijkstra oracle; sim executor (sim/scripts/run_pddl_plan.py); env1 replaced by a long-horizon σ1–σ9 task |
| [2026-10-29](2026-10-29.md) | Literature note on PDDL: generalization limits, advantages, extensions, learned-symbol and non-symbolic alternatives (literature/papers/0_pddl.md); SMT-as-planner note (0b_smt_solver.md); partial-order scheduling prototyped, then reverted |
| [2026-10-30](2026-10-30.md) | MAPLE-style hierarchical policy over the silos, generalized across tasks: inputs, outputs, closed-loop vs whole-plan |
| [2026-11-03](2026-11-03.md) | MAPLE Q&A; RL on top of the Z3 plan: online statics, top-k/rollout exploration, learned costs fed to Z3, θ-policy for handover pose and push; expert iteration with Z3 as MCTS prior and leaf value instead of BC; high_policy_goodplan.md written (phases P0–P6); sequencing-methods literature note (6_sequencing_methods.md); alphabi: Z3 + event replanning in MuJoCo, abstract sim, task generator (18 tasks), Z3 vs MCTS comparison: no-go |
| [2026-11-04](2026-11-04.md) | Full-text review of the 10 classical papers + RSS18 LGP tool use + DVR: shared assumptions, feasibility-generalisation gap, silo gap, precondition-shaping enablers (helper arm repairs actor's failed precondition, reward ΔF); literature/ideas/gaps_classical_vs_learned.md |
| [2026-11-05](2026-11-05.md) | Template notes: paper 1 (Pan IROS 2021) → literature/ideas/1_tamp.md; paper 2 skipped (single-arm); paper 3 (Behrens CP) → literature/ideas/3_cp.md; paper 4 (Chen MILP+MAPF) → literature/ideas/4_milp_mapf.md; paper 5 (Shome TOM) → literature/ideas/5_tom.md; papers 6–10 (Hartmann, Toussaint MBTS, Zhang MCTS+MIP, MODAP, SDAR) → literature/ideas/8–10_*.md (6, 7 later removed); synthesis literature/ideas/open_problems_bimanual.md; paper 11 (Hatmabadi SAT post-plan) → literature/ideas/11_sat_parallel.md; LaTeX review tamp_scheduling_review.tex; MAPLE on the silos: plan (projects/maple/maple.md), implementation, env5 scene, Z3 baseline 19/20 on T1, T1 ready to train |
| [2026-11-06](2026-11-06.md) | Optimisation formulation; how Z3 uses Pre/Eff; minimal model (scene graph, loc/hold/ee/q, 8 operators, geometric feasibility) + GNN BC details in plan_alphabi.md; CP-SAT planner on it (projects/cpsat): same T* as Z3 on 59/59, solves 71/71 vs 59/71, median 3× faster |
| [2026-11-07](2026-11-07.md) | BC v1 + 3 DAgger rounds done: v1_r3 1.00/0.98 val, 19/19 all-module combo, drawer module 46/46; 7 failures are 2-cycles, visited-state masking → 382/382; BC policy closed loop in MuJoCo (policy_view.py): env1/2/4/5 succeed, env2 item-snatch recovered, env3 fails (arms cross) |
| [2026-11-08](2026-11-08.md) | Repo restructure: common/ (grounder, joint, domain, problem, generator), z3_smt/ (was tmp), search_based/ (oracle), cpsat/ (pure CP-SAT), alphabi/{bc,exec,stage4,benchmark}; Z3-vs-MCTS experiment and BC caches deleted (654 → 79 MB); METHOD.md for z3_smt, search_based, alphabi |
| [2026-11-09](2026-11-09.md) | Can alphabi go to RSS 2027 / RA-L? Close prior work (Wan 2025, ScheduleNet, RoboPARA, LLM+MAP, OPTIMUS); verdict not in its current form; proposed pivot of stage 4 to learned conditional feasibility; RSS stage 1 abstract due Dec 4 |
| [2026-11-10](2026-11-10.md) | GNN policy straight to the skill silos with no PDDL actions (exec/silo_exec.py, policy_direct.py); policy_view removed; realtime_view and async_view ported (same results; async env1 now succeeds, was looping); tasks-per-paper table for the 8 reviewed papers (literature/ideas/0_tasks_in_papers.md); benchmark suite (literature/ideas/benchmark_tasks.md, 60 tasks + v1_r3 coverage); general_alphabi.md (property features, silo slots, async + DAgger instead of runtime filters) |
| [2026-11-12](2026-11-12.md) | minimal model: m0 done (96.55% val accuracy, 96.7% rollouts), DAgger round 1 → m1 (96.46%, 120/120 rollouts, disturbed 86.9 → 91.2%); round 2 labelling running |
| [2026-11-16](2026-11-16.md) | Paper: skill sets (8) → 10 primitives, coordination classes A–E, Method reordered, Venn / scene-graph / overview figures; unlocking precedence: m2 fails unseen blocking types, masking 29→70/100, value head unusable for search, MCTS round 1 no gain; overnight round (unlock modules, large tasks, blocked relation, DAgger 3–5) ready on alakazam-ada — **handoff at the top** |
| [2026-11-18](2026-11-18.md) | Round 6 results: m3d4 selected (243 vs 242); stress 518/518 at steps/T 1.06 (m3d2 511/518, 1.14); heldout_nested 24→29/30; large_test greedy 88→86 |
| [2026-11-19](2026-11-19.md) | Self-supervised pilot (selfsup.py: walks + hindsight goals, labels 1.23x optimal; runs stopped, server needs key); Garrett papers review; coordination ideas §7 (KL-to-BC, retiming) |
| [2026-11-20](2026-11-20.md) | mcts_ei.md phases 0+1: gated expert-iteration driver, scene generator (45/66 scenes pass in MuJoCo) |
| [2026-11-24](2026-11-24.md) | Phase 0+1 server run: 547 generated scenes valid (m3d4 77%); gate rejected 3/3 expert-iteration candidates (all lose env5) |
| [2026-11-25](2026-11-25.md) | Run A final (mcts_ei.md §8); MCTS + EI paused; RA-L plan (docs/ral_plan.md); MuJoCo baselines (CP-SAT open / scratch / repair / makespan, async vs lockstep) |
| [2026-11-30](2026-11-30.md) | First real demo (basket push + fill + two-arm carry, taught poses, no camera): m3d4 lockstep = T* (11), async push oscillation; ros/gnn_demo_ros built (offline plan, calibrate + skills nodes, fake arms test) |
| [2026-12-10](2026-12-10.md) | MCTS + EI resumed: depth probe (old search followed m3d4); new PUCT search (top-3 prior, full rollouts, best-cost backup); go/no-go 128 sims on 36 gen scenes: solved 36 vs 24, makespan −7.9%, 0 slower; 12-11: run 2 code (early stop, best-cost target, memory control, puct loop, balanced scenes + test split, run_ei2.sh) |
