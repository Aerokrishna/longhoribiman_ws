# SMT solvers as PDDL planners
How a SAT/SMT solver such as Z3 solves a PDDL problem, and why it does **not** enumerate action sequences and score them. Our implementation is [projects/z3_smt/smt_planner.py](../../projects/z3_smt/smt_planner.py).

## Core idea: planning as satisfiability
- Fix a horizon $T$ and ask: *is there an assignment of truth values to "fact $f$ holds at step $t$" and "action $a$ runs at step $t$" that satisfies all the PDDL rules?*
- That question is one big logical formula $\Phi_T$. A plan of length $T$ exists ⇔ $\Phi_T$ is satisfiable.
- The solver never "runs" the actions. It finds a consistent assignment, and the plan is read off the action variables that are true.
- SAT handles pure STRIPS (booleans only). **SMT** = SAT + theories (integers, reals, pseudo-Boolean sums), which is needed for numeric fluents, durations, and action costs.

## Steps
1. **Ground** the PDDL: instantiate every schema with every type-correct object tuple. Drop static facts and actions unreachable in the delete relaxation.
2. **Create variables:** one Bool $f_t$ per fluent per step $t = 0..T$, and one Bool $a_t$ per ground action per step $t = 0..T-1$.
3. **Encode constraints** (next section) into $\Phi_T$.
4. **Solve.** If UNSAT, set $T \leftarrow T+1$ and repeat (incrementally, keeping what the solver has learned). If SAT, stop.
5. **Decode:** the plan is $\{a : a_t = \text{true}\}$ for each $t$. The first SAT $T^*$ is the fewest steps, and UNSAT at $T^*-1$ proves it.
6. **Optimize (optional):** add the constraint $\text{cost} \le c-1$ and re-solve until UNSAT (or use MaxSMT / `z3.Optimize`).

## The encoding
| Constraint | Formula | Meaning |
|---|---|---|
| Initial state | $f_0$ or $\neg f_0$ for every fluent | closed world at $t=0$ |
| Goal | $g_T$ for each goal atom | goal holds at the end |
| Precondition | $a_t \rightarrow p_t$ | an action needs its preconditions |
| Add effect | $a_t \rightarrow e_{t+1}$ | effects become true |
| Delete effect | $a_t \rightarrow \neg d_{t+1}$ | deleted facts become false |
| Frame axiom (positive) | $\neg f_t \wedge f_{t+1} \rightarrow \bigvee_{a \text{ adds } f} a_t$ | a fact only appears if some action adds it |
| Frame axiom (negative) | $f_t \wedge \neg f_{t+1} \rightarrow \bigvee_{a \text{ dels } f} a_t$ | a fact only disappears if some action deletes it |
| Mutex / parallelism | $\neg a_t \vee \neg b_t$ for interfering $a, b$ | two actions per step only if they don't conflict (∀-step); in our planner also one action per arm slot |
| Costs (SMT) | $\sum_t \sum_a c_a\, a_t \le C$ | pseudo-Boolean / integer bound |

- Everything is a **clause**, i.e. an OR of literals. The PDDL semantics becomes a few million clauses at most, all short.
- Optional **invariants** (e.g. "an object is in exactly one place") are redundant but help the solver prune earlier.

## Does it sample all actions for the horizon and then score them?
**No.** That would be explicit enumeration: $|A|^T$ sequences (or $|A_L \times A_R|^T$ joint ones), which is impossible beyond tiny problems. Our `oracle.py` is the "expand everything and take the arg min" approach, made tractable only by a visited set (Dijkstra). Even so, it took 381–582 s on env1/env3, against ~3 s for SMT.

What the solver does instead:
- **Constraints are not a score; they are the search.** It never generates a complete candidate and then checks it. Partial assignments are pruned the moment they contradict a constraint.
- **It reasons in every direction at once.** Propagation runs forward from the initial state, backward from the goal (the goal at $T$ forces some adder at $T-1$, which forces its preconditions …), and sideways through mutexes. This is closer to bidirectional, constraint-based search than to forward simulation.
- **One learned clause prunes exponentially many plans.** Learning "fact X can't hold at step 4" removes every plan that contains it, across all branches. Enumeration would rediscover that failure in each branch separately.
- **Many decisions are never made.** On structured problems, most action variables are forced by propagation, so the solver only guesses at real choice points (which arm, which order).
- **Parallel steps shorten $T$.** Several non-interfering actions per step mean fewer layers, so fewer variables and shorter propagation chains.

### Tiny example
One arm, block `b` at `A`, goal `at(b,B)`, $T=2$. Actions: `pick(b,A)` (needs `at(b,A)`, `free`), `place(b,B)` (needs `holding(b)`).
- Goal: `at(b,B)@2` = true. Init: `at(b,B)@0` = false, `holding(b)@0` = false.
- `place@0` needs `holding@0`, which is false, so `place@0` = false. Then `at(b,B)@1` has no adder at 0, so it is false.
- Frame axiom: `¬at(b,B)@1 ∧ at(b,B)@2` forces `place@1` = true, which forces `holding@1` = true.
- `holding@1` needs an adder at 0, which forces `pick@0` = true. The plan is found with **zero decisions**, by propagation alone.

## Why it is fast, and when it isn't
**Fast when:**
- the plan is mostly forced: propagation does the work;
- the horizon is short (parallel steps help);
- incremental solving over $T$ reuses learned clauses;
- redundant invariants add more propagation.

**Slow when:**
- **UNSAT proofs near $T^*$.** Proving that *no* plan of length $T^*-1$ exists requires refuting the whole space. Our sequential baseline on env3 stalled on $T \ge 21$ for this reason.
- **Long horizons.** The formula grows as $O(T \cdot (|F| + |A|))$, and long plans with weak propagation lose to heuristic forward search (FF, LAMA).
- **Large groundings.** Many objects and high-arity actions give many variables before search even starts.
- **Optimization.** Cost bounds are hard (weak propagation through sums). `z3.Optimize` did not finish on env3, and repeated SAT calls with a tightening PB bound worked better.
- **Continuous geometry.** Possible in principle via reals, but nonlinear kinematics and collision checking make the theory solver slow. That is why geometry stays in the motion layer.

## SMT vs forward state-space search
| | SAT/SMT planning | Heuristic forward search (FF, LAMA, A*) |
|---|---|---|
| Search space | assignments to (fact, step) and (action, step) variables | reachable states |
| Direction | all directions via propagation | forward from init |
| Pruning | learned conflict clauses | heuristic estimate + visited set |
| Optimality | fewest steps, proved via UNSAT at $T^*-1$ | with admissible heuristic (A*) |
| Concurrency / costs / numerics | natural (mutex clauses, PB, arithmetic) | needs special handling |
| Weak spot | long horizons, UNSAT proofs | large branching (e.g. joint actions) |

---

## Our implementation ([projects/z3_smt](../../projects/z3_smt))
Plans over the silo domain [bimanual_silos.pddl](../../pddl/domains/bimanual_silos.pddl). Each step is a joint action $A_t = (a_L, a_R)$.
1. **Parse and ground** (`pddl_ground.py`): STRIPS + typing + negative preconditions + action costs. Static facts are compiled away, actions unreachable in the delete relaxation are dropped, and duplicates are merged (`lift l r` = `lift r l`).
2. **Arm slots and interference** (`joint.py`): an action takes the slots of its `arm` parameters (one for a single-arm silo, both for a bimanual one). Two actions interfere if one deletes what the other needs or adds, or adds what the other needs false.
3. **Encode** (`smt_planner.py`): a Bool per fluent per step and per ground action per step. The constraints are preconditions, effects, explanatory frame axioms, at most one action per arm slot per step, and no interfering pair in the same step. Invariants found automatically (an item is in exactly one place; a hand is at exactly one region) are added for speed.
4. **Horizon loop:** $T = 0, 1, 2, \dots$ on one incremental solver. The first SAT $T^*$ is the fewest joint steps, and UNSAT at $T^*-1$ is the proof.
5. **Tie-break costs:** re-solve with a pseudo-Boolean bound "cost ≤ best − 1" until UNSAT, lexicographically (objective first). `z3.Optimize` was too slow on env3.
6. **Duration / energy objectives:** horizons beyond $T^*$ allow only busy steps. The search stops once $T \cdot c_{min} \ge$ the best cost, which makes the duration result a proof.
7. **Validate:** replay with the lifted schemas, both orders of every step. A Dijkstra oracle (`oracle.py`) cross-checks the optimum.
8. **Output:** a joint table with σ labels (σ2 = two moves in a step, σ6 = an idle arm that grips), a `.plan` for VAL, and a `.json` for the sim executor.

Results: env1 18 steps (2.7 s), env2 7 (0.1 s), env3 12 (2.8 s), all proved optimal and matched by the oracle.

## Decoupling planning from scheduling
**Problem.** Lockstep steps make the faster arm wait at every step boundary.

**Idea.** The planner decides *what* each arm does and in which order. A separate scheduler decides *when*. Prototyped on 2026-10-29 (`schedule.py`, `run_pddl_plan.py --async`) and then removed from the code; the results below are from that prototype.
1. **Partial order:** keep an edge $a \rightarrow c$ ($a$ in an earlier step) only if
   - *support:* $a$ is the last producer of a precondition of $c$;
   - *interfere:* $a$ and $c$ conflict;
   - *arm:* $a$ and $c$ are consecutive on the same arm (a bimanual action sits on both chains).
2. **Why it is valid:** every order of the actions that respects the edges is a valid plan (plan deordering), and actions with no edge between them never interfere, so they may overlap. Checked on 200 random orders per plan, plus a check that overlapping actions never interfere.
3. **Schedule:** start(c) = max over predecessors a of end(a), with durations = action costs.
4. **Dispatch:** at run time, an action starts when all its predecessors have *actually* finished and its arm(s) are free, so it adapts to real durations. An idle arm that grips something just holds still (σ6).

Example (env1): `release-handle-closing` waits only for `release d` (interfere: it re-seals the drawer), and `move-to left mid` starts at the same time. The σ6 hold falls out of the edges.

**Results** (steps-objective plans; all runs SUCCESS, 0 actions off the plan):

| Env | Symbolic: lockstep → partial order | Sim: lockstep → async |
|---|---|---|
| env1 | 31 → 31 | 78.0 s → 75.2 s |
| env2 | 11 → 11 | 24.1 s → 24.2 s |
| env3 | 18 → 18 | 49.0 s → 46.0 s |

**Why the gain is small:**
- **Task allocation is fixed by the lockstep plan.** In env1 the right arm's chain (drawer, fetch h, handover, push) is the critical path. Scheduling can't move work to the other arm.
- **Symbolic costs don't match real durations.** Grasp and release cost 1 but take ~4.8 s; moves cost 2 but take 2–4 s; push costs 3 but takes 9.4 s. The planner optimizes the wrong times, and with uniform costs per action type the symbolic schedule can't improve at all.

**Next:**
- calibrate action durations from sim timings;
- plan with them, either on a time grid where an action holds its arm for $d$ ticks (exact makespan optimum) or by feeding the schedule's makespan back as a cost bound to the planner;
- keep event-driven dispatch, which is robust to duration noise.
