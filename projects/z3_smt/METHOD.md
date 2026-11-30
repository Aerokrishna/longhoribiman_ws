# Bimanual silo planning with Z3 on the Boolean PDDL model

This note describes the planner in this directory: what goes in, how the task becomes a SAT/SMT problem, how the
solver is driven, and what comes out. It uses env2 (load a tray with both arms, then lift it) as the running example.
It is one of the three classical baselines for the alphabi planner, next to [CP-SAT](../cpsat/METHOD.md) on the
minimal model and the [Dijkstra oracle](../search_based/METHOD.md) on the same Boolean model.

## Summary

- The task is a **PDDL problem** over the silo domain [pddl/domains/bimanual_silos.pddl](../../pddl/domains/bimanual_silos.pddl)
  (16 operators). It is grounded into **Boolean fluent atoms** and **ground actions**: env2 has 23 atoms and 36
  ground actions, env1 81 and 222.
- A plan is a list of **joint steps** A_t = (a_left, a_right): one action per arm, an idle arm, or one bimanual
  action that takes both arms.
- For a horizon T, the planner builds a SAT formula with one Bool per atom per time point and one Bool per action per
  step. It tries T = 0, 1, 2, … on one incremental Z3 solver. The first satisfiable T\* is the **least number of
  joint steps**, and the UNSAT answer at T\*−1 **proves** it.
- Ties are then broken **lexicographically**: steps → lockstep duration → energy. Each cost is pushed down with a
  pseudo-Boolean bound until the formula becomes UNSAT, which proves that cost minimal.
- Every plan is replayed by an independent validator that re-instantiates the lifted PDDL schemas, in both orders of
  each step.

## Pipeline

```
pddl/domains/bimanual_silos.pddl + pddl/tasks/env2_tray_lift.pddl
   │  ① parse + ground                              common/pddl_ground.py: load() → ground()
   ▼
Task: fluent atoms (ids), init, goal, ground actions (pre, pre_neg, add, del, arms, cost)
   │  ② joint-step rules: arm slots, interference   common/joint.py: interference()
   │  ③ invariants (automatically found)            smt_planner.py: invariants()
   │  ④ encode horizon T as Boolean layers           smt_planner.py: Encoding
   │  ⑤ solve: least T, then cost bounds              smt_planner.py: plan()
   ▼
Plan: list of joint steps (lists of ground actions)        ← the planner's output
   │  ⑥ validate (lifted, both orders per step)      common/joint.py: validate()
   │  ⑦ write .plan (VAL) + .json (silo labels)      common/plan_cli.py
   │  ⑧ execute in MuJoCo                            sim/scripts/run_pddl_plan.py
   ▼
robot motion
```

---

## ① Input and grounding: `common/pddl_ground.py`

**Input.** A STRIPS PDDL domain with typing, negative preconditions, `=` and action costs, and a problem file. The
problem holds the objects, the initial state, the goal, and the scene facts written by hand (`reachable`,
`placeable`, `handle-of`, `push-path`, …).

**State representation: a set of true atoms.** The atoms are the instances of the domain's predicates:

| Kind | Predicates | env2 initial state |
|---|---|---|
| Arm state | `hand-at(a, r)`, `handempty(a)`, `free(a)`, `holding(a, o)`, `gripping(a, b)` | `hand-at(left, home-l)`, `hand-at(right, home-r)`, `handempty`, `free` (both) |
| World state | `at(o, r)`, `clear(r)`, `in(o, t)`, `lifted(t)`, `closed(d)`, `sealed(r)` | `at(p, pick-l)`, `at(q, pick-r)` |
| Static (scene) | `reachable`, `placeable`, `handover-point`, `opening-of`, `retrievable`, `handle-of`, `opens`, `self-closing`, `push-path`, `heavy`, `insertion-site` | 14 facts, e.g. `reachable(left, tray-l)` |

Closed world: an atom that is not listed is false. Goal of env2: `in(p, tray) ∧ in(q, tray) ∧ lifted(tray)`.

**Grounding** (`ground()`), in four passes:

1. **Instantiate** every schema over all type-correct argument tuples. Static preconditions (predicates no action
   changes) and `=` are evaluated against init on the spot, so most instances are dropped here.
2. **Delete-relaxed reachability.** Keep only actions whose positive preconditions can become true when deletes are
   ignored (a fixed point from init).
3. **Constant atoms.** Atoms that no remaining action adds or deletes are constants. Actions that need one false are
   dropped, and the atom leaves the model (it goes to `task.static`).
4. **Merge duplicates.** Two actions with the same arms, preconditions, effects and cost are one: `(lift left right
   tray)` = `(lift right left tray)`.

The result is a `Task` with integer atom ids. Each `Action` carries `pre`, `pre_neg`, `add`, `dele` (frozensets of
ids), `arms` (the arm parameters, which are its slots) and `cost` (from `increase total-cost`, in 0.5 s units).

| Task | Fluent atoms | Ground actions | Static facts |
|---|---|---|---|
| env2 tray lift | 23 | 36 | 14 |
| env4 basket push (alphabi domain) | 28 | 72 | 22 |
| env1 long horizon | 81 | 222 | — |
| env3 optimality | 76 | 258 | — |

## ② Joint steps: `common/joint.py`

- **Arm slots.** Each arm is a slot. An action with one arm parameter takes that slot; `lift`, `lower` and
  `handover` take both. A joint step has at most one action per slot.
- **Interference** (`interference()`). Two actions on different arms may share a step only if neither deletes what
  the other needs or adds, and neither adds what the other needs false. Then both orders give the same state, which
  is the union of their effects (∀-step semantics). The table holds the pairs that may **not** share a step: 0 in
  env2, 16 in env4, 320 in env3 (shared regions).
- **Silo labels** for printing: σ2 when both arms move in the same step, σ6 when an idle arm grips a body.
- **Costs** (`step_cost`, `plan_cost`): a lockstep step lasts as long as its longest action. Plan cost = (T steps,
  D = Σ_t max cost, E = Σ all action costs).

## ③ Redundant invariants: `smt_planner.py` → `invariants()`

Groups of atoms of which **at most one** (or **exactly one**) is true in every reachable state. Candidates are the
atoms of one predicate that differ in one argument, and all atoms that mention one object. A candidate is kept if
init has at most one true, and every action that makes one true also requires and deletes another one. env2 has 4,
all exactly-one:

```
{at(p, pick-l), holding(left, p), in(p, tray)}          the item p is in exactly one place
{hand-at(left, handle-l), hand-at(left, home-l), …}     the left hand is at exactly one region
```

They don't change the answer. They only prune the search; this matters most for the UNSAT proofs.

## ④ The SAT encoding: `smt_planner.py` → `Encoding`

For a horizon T:

```
time:            0        1        2    …    T
f[t, i]         [init]   [?]      [?]        [?]       one Bool per fluent atom i per time point
step:                0        1     …    T-1
x[t, k]             [?]      [?]                        one Bool per ground action k per step
y[t, n]             [?]      [?]                        "step t lasts at least duration level n"
```

**Constraints of each step t (`layer(t)`):**

| Rule | Formula |
|---|---|
| Init | `f[0, i]` fixed to init (closed world) |
| Pre / effect | `x[t,k] → ∧ f[t, pre] ∧ ¬f[t, pre_neg] ∧ f[t+1, add] ∧ ¬f[t+1, del] ∧ y[t, level(cost_k)]` |
| Frame (explanatory) | `f[t,i] ∧ ¬f[t+1,i] → ∨ x[t, deleters(i)]`; `¬f[t,i] ∧ f[t+1,i] → ∨ x[t, adders(i)]` |
| Arm slots | `AtMost(x[t, actions on slot a], 1)` for each arm |
| Interference | `¬(x[t,i] ∧ x[t,j])` for each pair from ② |
| Duration levels | `y[t,n] → y[t,n−1]` (unary: a step lasting level n also lasts every lower level) |
| Invariants | `AtMost(f[t+1, group], 1)`, plus `∨ f[t+1, group]` for exactly-one groups |
| Goal at T | `goal_T → ∧ f[T, goal] ∧ ¬f[T, goal_neg]` (behind an assumption literal) |

The sequential baseline (`--sequential`) replaces the slot and interference rules with `AtMost(all x[t], 1)`.

env2: 93 constraints per layer. Everything stays Boolean. The duration of a step is the highest `y` level that is
true, so costs become pseudo-Boolean sums.

## ⑤ Solving: `smt_planner.py` → `plan()`

1. **Least T.** Unroll layers on **one incremental `z3.Solver`** and check `goal_T` as an assumption for
   T = 0, 1, 2, … The first SAT gives T\*, and UNSAT at T\*−1 proves no shorter plan exists. Learned clauses carry
   over between horizons.
2. **Lexicographic costs at T\*.** For each cost in the objective's order:
   find a plan, assume `cost ≤ current − 1` (a fresh literal guarding `PbLe`), solve again, and repeat until UNSAT.
   Then fix `cost = best` and minimise the next one. (This replaced `z3.Optimize`, which did not finish on env3 in
   minutes.)
3. **Duration / energy objectives** (`--objective duration|energy`) can have a cheaper plan at T > T\*. A longer plan
   with an all-idle step is never cheaper than a shorter one, so beyond T\* only **busy** steps are allowed (each step
   runs an action). A better plan of length T costs at least T × (cheapest action), so the search stops once that
   reaches the best cost. Reaching that bound is what makes the result a proof. `--budget` caps this phase, and the
   stats say whether optimality was proved.

| Objective | Order |
|---|---|
| `steps` (default) | (T, D, E) |
| `duration` | (D, T, E) |
| `energy` | (E, T, D) |

## ⑥ Output of the planner

`plan()` returns `(plan, stats)`:

- `plan`: a list of joint steps; each is a list of 1–2 ground `Action`s.
- `stats`: atoms, actions, interfering pairs, invariants, the horizons tried `(T, sat, time)`, T\*, whether T\* and the
  tie-break costs were proved, SAT calls, time.

env2 (`python projects/z3_smt/run.py env2`):

```
  t  left                                   right                                  dur  energy
  0  σ2 (move-to left home-l pick-l)        σ2 (move-to right home-r pick-r)         2       4
  1  σ3 (grasp left p pick-l)               σ3 (grasp right q pick-r)                1       2
  2  σ2 (move-to left pick-l tray-l)        σ2 (move-to right pick-r tray-r)         2       4
  3  σ3 (release-into left p tray tray-l)   σ3 (release-into right q tray tray-r)    1       2
  4  σ2 (move-to left tray-l handle-l)      σ2 (move-to right tray-r handle-r)       2       4
  5  σ3 (grasp-handle left tray handle-l)   σ3 (grasp-handle right tray handle-r)    1       2
  6  σ4 (lift left right tray)                <both>                                 2       2
steps 7, duration 11, energy 20, all proved, 0.12 s, 11 SAT calls
```

Files written by `common/plan_cli.py` to `out/<task>__smt__<objective>[__seq]`:

- `.plan`: a sequential PDDL plan (one action per line, `; step t` comments), readable by VAL.
- `.json`: `cost`, `valid`, `errors`, `steps` (per-arm silo labels), `actions` (ground action names per step, which is
  what the MuJoCo executor reads), `stats`.

## ⑦ Validation: `common/joint.py` → `validate()`

The validator does not reuse the grounded model. It re-instantiates each action from the **lifted** schema, checks the
preconditions on the full state (including statics), and replays every step in **both orders** of its two actions.
Different results, a failed precondition, an arm used twice or an unmet goal are reported as errors.

## ⑧ Execution

`sim/scripts/run_pddl_plan.py env2 --viewer` reads `out/env2_tray_lift__smt__steps.json` and runs it with the skill
silos in MuJoCo (lockstep). [alphabi/exec/replan.py](../alphabi/exec/replan.py) wraps the same planner in
event-triggered replanning (`common/problem.py` `solve()`).

## Which script does what

| Step | What | Where |
|---|---|---|
| ① | Parse, ground, compile statics away | [common/pddl_ground.py](../common/pddl_ground.py) |
| ② | Arm slots, interference, silo labels, costs | [common/joint.py](../common/joint.py) |
| ③–⑤ | Invariants, encoding, horizon and cost search | [smt_planner.py](smt_planner.py) |
| ⑥–⑦ | Validation, output files, CLI | [common/joint.py](../common/joint.py), [common/plan_cli.py](../common/plan_cli.py), [run.py](run.py) |
| ⑧ | MuJoCo execution / replanning | `sim/scripts/run_pddl_plan.py`, [alphabi/exec/replan.py](../alphabi/exec/replan.py) |

---

## Results

| Task | Joint plan (Z3) | Proved | Oracle | One action per step |
|---|---|---|---|---|
| env1 long horizon (σ1–σ6, σ8, σ9) | 18 steps, D 31, E 50, 2.4 s | steps and duration | same, 192 s (756k states expanded) | 30 steps (not proved minimal) |
| env2 tray lift | 7 steps, D 11, E 20, 0.1 s | all | same, 0.01 s | 13 steps |
| env3 optimality | 12 steps, D 18, E 36, 2.8 s | steps and duration; energy only up to T=13 | same, 582 s (1.36M expanded) | 24 steps |

D = lockstep duration, E = energy, in the domain's cost units (≈0.5 s). Against CP-SAT on 71 tasks (alphabi domain):
Z3 solves 59/71, with the same T\* wherever both finish. It fails on rearrange tasks from 6–7 items and on 3 of 8
kitchen tasks, and is 3× slower at the median. See [cpsat/METHOD.md](../cpsat/METHOD.md#results) and
[alphabi/benchmark/out/summary.md](../alphabi/benchmark/out/summary.md).

## Limitations

- **Grounding blows up.** Formula size grows with (atoms + ground actions) × T. Moves dominate: `move-to(a, from,
  to)` is quadratic in regions. This is why CP-SAT on multi-valued variables scales further.
- **Lockstep.** Within a step, the shorter action waits for the longer one. True makespan needs durative actions.
- **Hand-written feasibility.** `reachable`, `push-path` and `handover-point` are facts in the problem file, not
  computed from geometry.
- **No arm–arm collisions** in shared regions (`mid`, `shelf`, the bin).
- **Energy proofs are weak.** A cheaper plan could be up to E/cmin steps long, which is too far to search.

## Reproduce

```bash
source ~/.venvs/armos_ws/bin/activate                   # z3-solver is installed here (also in ~/.venvs/cpsat)
python projects/z3_smt/run.py all --planner both -v     # SMT vs oracle on env1-3: MATCH / MISMATCH
python projects/z3_smt/run.py env3 --objective duration
python sim/scripts/run_pddl_plan.py env2 --viewer
```
