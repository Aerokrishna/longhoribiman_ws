# Bimanual silo planning by explicit search over joint states (Dijkstra oracle)

This note describes the planner in this directory: the state it searches over, how successors are generated, how
costs are ordered, and what it returns. It uses env2 (load a tray with both arms, then lift it) as the running
example. It is the brute-force reference among the three classical baselines of the alphabi planner. It shares the
grounded Boolean model with [Z3](../z3_smt/METHOD.md) and is compared with [CP-SAT](../cpsat/METHOD.md) through it.

## Summary

- **Exact dynamic programming over the reachable joint states.** Dijkstra (uniform-cost search) with a visited set.
  There is no heuristic and no approximation: the first goal state taken off the queue has the optimal cost.
- **State:** the set of true fluent atoms of the grounded PDDL task (a `frozenset` of atom ids). Static facts are
  compiled away by the grounder.
- **Edges:** every joint step A = (a_left, a_right) that is applicable and non-interfering, i.e. one action, or two
  actions on different arms that don't clash. Bimanual actions take both arms.
- **Cost:** the tuple (steps, duration, energy), compared lexicographically in the objective's order. Tuples add
  componentwise, so Dijkstra stays exact.
- **Role:** ground truth for small tasks, and a cross-check of the SMT optimum (`--planner both` prints MATCH /
  MISMATCH). It does not scale: env3 takes 2M states and 582 s, where Z3 needs 2.8 s.

## Pipeline

```
pddl/domains/bimanual_silos.pddl + pddl/tasks/env2_tray_lift.pddl
   │  ① parse + ground                           common/pddl_ground.py: load()
   ▼
Task: fluent atoms (ids), init, goal, ground actions (pre, pre_neg, add, del, arms, cost)
   │  ② interference table + precondition index  common/joint.py: interference(), oracle.py
   │  ③ Dijkstra over joint states                oracle.py: plan()
   ▼
Plan: list of joint steps (lists of ground actions)        ← the planner's output
   │  ④ validate (lifted, both orders per step)   common/joint.py: validate()
   │  ⑤ write .plan (VAL) + .json (silo labels)   common/plan_cli.py
   ▼
sim/scripts/run_pddl_plan.py --plan search_based/out/<task>__oracle__steps.json
```

---

## ① Input and state representation

The input and grounding are the same as for the Z3 planner ([z3_smt/METHOD.md ①](../z3_smt/METHOD.md)): a PDDL problem
over the 16-operator silo domain, grounded by `common/pddl_ground.py` into fluent atoms and ground actions. Static
facts (`reachable`, `handle-of`, `push-path`, …) and constant atoms are removed during grounding. They only decide
which ground actions exist.

**A search state is a `frozenset[int]` of the fluent atoms that are true.** env2 at the start:

```
{ hand-at(left, home-l), hand-at(right, home-r), handempty(left), handempty(right),
  free(left), free(right), at(p, pick-l), at(q, pick-r) }                        8 of 23 atoms true
goal: in(p, tray) ∧ in(q, tray) ∧ lifted(tray)                                   (a subset test)
```

The state is hashable, so it serves directly as the key of the visited set (`best`) and of the parent map.

## ② Applicable joint steps: `joint_actions(state)`

1. **Precondition index.** Each ground action is filed under one of its positive preconditions (`by_atom`). Only the
   actions filed under an atom of the current state are candidates. Each candidate is then checked in full:
   `pre ⊆ state` and `pre_neg ∩ state = ∅`.
2. **Interference table** (`joint.interference`, the same as Z3's). Two actions on different arms may share a step
   only if neither deletes what the other needs or adds, and neither adds what the other needs false. Then both
   orders give the same successor.
3. **Enumeration.** A recursion over the sorted applicable list builds every subset with disjoint arms and no clash:
   all single actions, plus all compatible pairs (a step can't hold more than two, since there are two slots).
   `--sequential` gives only the single actions.

| Task | Applicable at init | Joint steps at init | Fluent atoms |
|---|---|---|---|
| env2 tray lift | 6 | 15 | 23 |
| env1 long horizon | 15 | 71 | 81 |
| env3 optimality | 15 | 71 | 76 |

The pairs are what make the bimanual search large: the branching factor is roughly quadratic in the per-arm choices.

**Successor:** `next = (state − ∪ del) ∪ ∪ add` over the actions of the step. Non-interference rules out one action
deleting what the other adds, so this equals either sequential order.

## ③ Search: `oracle.py` → `plan()`

```
best[init] = (0,0,0);  queue = [(key(0,0,0), init)]
loop:
    pop the smallest key; skip it if stale (best[state] ≠ key)
    if goal ⊆ state and goal_neg ∩ state = ∅:  walk the parents back → plan;  stop
    for every joint step A in joint_actions(state):
        (d, e) = step_cost(A)                       duration = max action cost, energy = sum
        new = (T+1, D+d, E+e), reordered by the objective
        if next not in best or new < best[next]:  best[next] = new;  parent[next] = (state, A);  push
```

**Cost order per objective** (`ORDER`):

| Objective | Key compared |
|---|---|
| `steps` (default) | (T, D, E) |
| `duration` | (D, T, E) |
| `energy` | (E, T, D) |

**Why it is optimal.** All step costs are non-negative tuples, and adding a step never makes a key smaller in
lexicographic order. So Dijkstra's invariant holds: when a state is popped, its key is the cheapest way to reach it.
The goal test happens at pop time, so the first goal popped is a lexicographically optimal plan. Unlike Z3, which
proves each cost with a separate UNSAT call, the oracle gets the proof of all three costs together from the order in
which it expands states.

**Limits on the run:** `max_states` (default 5 M seen states) stops the search and returns no plan. `-v` prints
progress every 50k expansions.

**What it does not use:** no heuristic (it is not A\*), no invariants, no symmetry reduction, no partial-order
reduction. Every reachable state cheaper than the optimum is expanded.

## ④ Output

`plan()` returns `(plan, stats)`:

- `plan`: a list of joint steps; each is a list of 1–2 ground `Action`s. It has the same type as the Z3 planner's, so
  validation, printing and execution are shared.
- `stats`: `expanded` (states popped and expanded), `seen` (states in the visited set), `time`.

env2 (`python projects/search_based/run.py env2`):

```
[oracle, objective steps]  steps 7  duration 11  energy 20  time 0.01 s  valid yes
  expanded 199 joint states, saw 200
  0  σ2 (move-to left home-l pick-l)        σ2 (move-to right home-r pick-r)
  1  σ3 (grasp left p pick-l)               σ3 (grasp right q pick-r)
  …
  6  σ4 (lift left right tray)                <both>
```

Files written by `common/plan_cli.py` to `out/<task>__oracle__<objective>[__seq]`: a `.plan` (sequential PDDL, VAL
readable) and a `.json` (`cost`, `valid`, `errors`, per-arm silo labels in `steps`, ground action names in `actions`,
`stats`). Every plan is checked by `joint.validate`, which re-instantiates the lifted schemas and replays each step in
both orders.

## Which script does what

| Step | What | Where |
|---|---|---|
| ① | Parse, ground, compile statics away | [common/pddl_ground.py](../common/pddl_ground.py) |
| ② | Interference table, step cost | [common/joint.py](../common/joint.py) |
| ②–③ | Precondition index, joint-step enumeration, Dijkstra | [oracle.py](oracle.py) |
| ④ | Validation, output files, CLI | [common/joint.py](../common/joint.py), [common/plan_cli.py](../common/plan_cli.py), [run.py](run.py) |

---

## Results

| Task | Plan (T, D, E) | Expanded | Seen | Time | Z3 (same cost) |
|---|---|---|---|---|---|
| env2 tray lift | 7, 11, 20 | 199 | 200 | 0.01 s | 0.1 s |
| env1 long horizon | 18, 31, 50 | 755,963 | 808,064 | 192 s | 2.4 s |
| env3 optimality | 12, 18, 36 | 1,356,520 | 1,982,041 | 582 s | 2.8 s |

On all three tasks the oracle and Z3 return the same lexicographic optimum (MATCH). The generated alphabi tasks
(7+ items, 20+ steps) are out of reach, because the reachable state space grows exponentially with the number of
items.

## Limitations and possible extensions

- **Exponential state space.** Memory and time grow with every reachable state below the optimum, which is fine for
  ≤ 3 items and impractical beyond. An admissible heuristic (e.g. the number of unmet goal atoms divided by 2 arms)
  would turn it into A\* without losing optimality.
- **Same model limits as Z3:** lockstep steps, feasibility facts written by hand, no arm–arm collisions.
- **Deterministic.** It plans for a fixed model. Failures and duration noise are handled by the stage 4 search in
  [alphabi/stage4](../alphabi/stage4).

## Reproduce

```bash
source ~/.venvs/armos_ws/bin/activate
python projects/search_based/run.py env2                    # oracle only
python projects/search_based/run.py all --planner both -v   # oracle vs Z3 on env1-3 (≈ 15 min)
python sim/scripts/run_pddl_plan.py env1 --plan projects/search_based/out/env1_long_horizon__oracle__steps.json --viewer
```
