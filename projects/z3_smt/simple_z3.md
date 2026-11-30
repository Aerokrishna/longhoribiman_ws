# The SAT/Z3 planning formula on a tiny problem

One arm, one box, two regions: pick the box up at `start` and put it down at `target`.

This uses the **same domain** (`pddl/domains/bimanual_silos.pddl`), the **same grounder**
(`projects/common/pddl_ground.py`) and the **same encoder** (`projects/z3_smt/smt_planner.py`) as env1 and env2.
Every formula below is what the code really builds; only the names were made readable. The problem is small
enough to write the whole formula out.

---

---

## 1. The problem

```
   start            target
  [ box ]          [      ]
    ^
   arm1 (hand starts here, empty)
```

```lisp
(define (problem simple-pick-place)
  (:domain bimanual-silos)
  (:objects
    arm1 - arm
    box - item
    start target - region)
  (:init
    (hand-at arm1 start) (handempty arm1) (free arm1)
    (at box start) (clear target)
    (placeable start) (placeable target)
    (reachable arm1 start) (reachable arm1 target))
  (:goal (at box target)))
```

---

## 2. Grounding: static facts, atoms, ground actions

### Static facts (5)

| Static fact | Why static |
|---|---|
| `(placeable start)`, `(placeable target)` | no operator changes `placeable` |
| `(reachable arm1 start)`, `(reachable arm1 target)` | no operator changes `reachable` |
| `(free arm1)` | `free` only changes via `grasp-handle` / `release-tray-handle`; with no tray they don't exist, so `free` became a constant |

The last row shows a feature of the grounder: a fluent predicate becomes a constant when the actions that could
change it were pruned. That is why `move-to` below has no `free(arm1)` precondition (in env2 it does).

### Atoms (8): the state variables, with their value at time 0

| # | Atom | At start |
|---|---|---|
| 0 | `at(box,start)` | **true** |
| 1 | `at(box,target)` | false |
| 2 | `clear(start)` | false |
| 3 | `clear(target)` | **true** |
| 4 | `hand-at(arm1,start)` | **true** |
| 5 | `hand-at(arm1,target)` | false |
| 6 | `handempty(arm1)` | **true** |
| 7 | `holding(arm1,box)` | false |

### Ground actions (6)

| # | Ground action | Preconditions | Add | Delete | Cost |
|---|---|---|---|---|---|
| 0 | `move-to arm1 start target` | `hand-at(arm1,start)` | `hand-at(arm1,target)` | `hand-at(arm1,start)` | 2 |
| 1 | `move-to arm1 target start` | `hand-at(arm1,target)` | `hand-at(arm1,start)` | `hand-at(arm1,target)` | 2 |
| 2 | `grasp arm1 box start` | `at(box,start)`, `hand-at(arm1,start)`, `handempty(arm1)` | `holding(arm1,box)`, `clear(start)` | `at(box,start)`, `handempty(arm1)` | 1 |
| 3 | `grasp arm1 box target` | `at(box,target)`, `hand-at(arm1,target)`, `handempty(arm1)` | `holding(arm1,box)`, `clear(target)` | `at(box,target)`, `handempty(arm1)` | 1 |
| 4 | `release arm1 box start` | `clear(start)`, `hand-at(arm1,start)`, `holding(arm1,box)` | `at(box,start)`, `handempty(arm1)` | `clear(start)`, `holding(arm1,box)` | 1 |
| 5 | `release arm1 box target` | `clear(target)`, `hand-at(arm1,target)`, `holding(arm1,box)` | `at(box,target)`, `handempty(arm1)` | `clear(target)`, `holding(arm1,box)` | 1 |

Everything else in the 16-operator domain disappears: `lift` and `release-into` need a tray, `grasp-handle` needs
a `handle-of` fact, `push` needs `push-path`, `handover` needs two different arms, etc.

---

## 3. The variables

For horizon T:

| Variable | Meaning | How many |
|---|---|---|
| `X@t` for each atom X, t = 0..T | is atom X true at time t? | 8 × (T+1) |
| `DO[a]@t` for each action a, t = 0..T−1 | does action a run in step t? | 6 × T |
| `dur>=1@t`, `dur>=2@t`, t = 0..T−1 | does step t take at least 1 / 2 time units? | 2 × T |

At T = 3: 32 + 18 + 6 = **56 Boolean variables**.

---

## 4. The formula

It has three kinds of blocks: **INIT** (once), one **LAYER** per step (all from the same template), and one
**GOAL GUARD** per horizon tried.

### 4.1 INIT: time 0 is the initial scene (8 constraints, added once)

```
at(box,start)@0          Not(at(box,target)@0)
Not(clear(start)@0)      clear(target)@0
hand-at(arm1,start)@0    Not(hand-at(arm1,target)@0)
handempty(arm1)@0        Not(holding(arm1,box)@0)
```
Atoms not listed in `:init` are false (closed-world assumption).

### 4.2 LAYER t: the step from time t to time t+1 (28 constraints)

This one template is copied for t = 0, 1, 2, …; only the time indices change.

**(a) Action axioms (6).** If an action runs in step t, its preconditions hold at t and its effects hold at t+1.
```
DO[move-to arm1 start target]@t → hand-at(arm1,start)@t
                                  ∧ hand-at(arm1,target)@t+1 ∧ ¬hand-at(arm1,start)@t+1 ∧ dur>=2@t
DO[move-to arm1 target start]@t → hand-at(arm1,target)@t
                                  ∧ hand-at(arm1,start)@t+1 ∧ ¬hand-at(arm1,target)@t+1 ∧ dur>=2@t
DO[grasp arm1 box start]@t      → at(box,start)@t ∧ hand-at(arm1,start)@t ∧ handempty(arm1)@t
                                  ∧ holding(arm1,box)@t+1 ∧ clear(start)@t+1
                                  ∧ ¬at(box,start)@t+1 ∧ ¬handempty(arm1)@t+1 ∧ dur>=1@t
DO[grasp arm1 box target]@t     → at(box,target)@t ∧ hand-at(arm1,target)@t ∧ handempty(arm1)@t
                                  ∧ holding(arm1,box)@t+1 ∧ clear(target)@t+1
                                  ∧ ¬at(box,target)@t+1 ∧ ¬handempty(arm1)@t+1 ∧ dur>=1@t
DO[release arm1 box start]@t    → clear(start)@t ∧ hand-at(arm1,start)@t ∧ holding(arm1,box)@t
                                  ∧ at(box,start)@t+1 ∧ handempty(arm1)@t+1
                                  ∧ ¬clear(start)@t+1 ∧ ¬holding(arm1,box)@t+1 ∧ dur>=1@t
DO[release arm1 box target]@t   → clear(target)@t ∧ hand-at(arm1,target)@t ∧ holding(arm1,box)@t
                                  ∧ at(box,target)@t+1 ∧ handempty(arm1)@t+1
                                  ∧ ¬clear(target)@t+1 ∧ ¬holding(arm1,box)@t+1 ∧ dur>=1@t
```
The arrow goes one way only. An action may be false even if its preconditions hold (the arm can stay idle).

**(b) Duration chain (1).** A step that lasts at least 2 also lasts at least 1.
```
dur>=2@t → dur>=1@t
```

**(c) Frame axioms (16 = 2 per atom).** An atom can only become false if a deleting action runs, and only become
true if an adding action runs.
```
at(box,start)@t        ∧ ¬at(box,start)@t+1        → DO[grasp arm1 box start]@t
¬at(box,start)@t       ∧ at(box,start)@t+1         → DO[release arm1 box start]@t
at(box,target)@t       ∧ ¬at(box,target)@t+1       → DO[grasp arm1 box target]@t
¬at(box,target)@t      ∧ at(box,target)@t+1        → DO[release arm1 box target]@t
clear(start)@t         ∧ ¬clear(start)@t+1         → DO[release arm1 box start]@t
¬clear(start)@t        ∧ clear(start)@t+1          → DO[grasp arm1 box start]@t
clear(target)@t        ∧ ¬clear(target)@t+1        → DO[release arm1 box target]@t
¬clear(target)@t       ∧ clear(target)@t+1         → DO[grasp arm1 box target]@t
hand-at(arm1,start)@t  ∧ ¬hand-at(arm1,start)@t+1  → DO[move-to arm1 start target]@t
¬hand-at(arm1,start)@t ∧ hand-at(arm1,start)@t+1   → DO[move-to arm1 target start]@t
hand-at(arm1,target)@t ∧ ¬hand-at(arm1,target)@t+1 → DO[move-to arm1 target start]@t
¬hand-at(arm1,target)@t∧ hand-at(arm1,target)@t+1  → DO[move-to arm1 start target]@t
handempty(arm1)@t      ∧ ¬handempty(arm1)@t+1      → DO[grasp arm1 box start]@t ∨ DO[grasp arm1 box target]@t
¬handempty(arm1)@t     ∧ handempty(arm1)@t+1       → DO[release arm1 box start]@t ∨ DO[release arm1 box target]@t
holding(arm1,box)@t    ∧ ¬holding(arm1,box)@t+1    → DO[release arm1 box start]@t ∨ DO[release arm1 box target]@t
¬holding(arm1,box)@t   ∧ holding(arm1,box)@t+1     → DO[grasp arm1 box start]@t ∨ DO[grasp arm1 box target]@t
```
Without these, the solver could make `at(box,target)@1` true "for free" without any action.

**(d) Arm slot (1).** `arm1` does at most one action per step.
```
AtMost( DO[move-to arm1 start target]@t, DO[move-to arm1 target start]@t,
        DO[grasp arm1 box start]@t,      DO[grasp arm1 box target]@t,
        DO[release arm1 box start]@t,    DO[release arm1 box target]@t ,  1 )
```
With one arm this makes the plan purely sequential. In env2 there is one such constraint *per arm*, so a step
can hold one left action and one right action at the same time.

**(e) Invariants (2 groups → 4 constraints), at time t+1.** The code finds these automatically.
```
AtMost(at(box,start)@t+1, at(box,target)@t+1, holding(arm1,box)@t+1, 1)    the box is in exactly one place
Or    (at(box,start)@t+1, at(box,target)@t+1, holding(arm1,box)@t+1)
AtMost(hand-at(arm1,start)@t+1, hand-at(arm1,target)@t+1, 1)               the hand is at exactly one region
Or    (hand-at(arm1,start)@t+1, hand-at(arm1,target)@t+1)
```
They follow from (a) + (c) + INIT anyway. Stating them lets the solver throw out impossible states at once
instead of working that out every time.

Total per layer: 6 + 1 + 16 + 1 + 4 = **28 constraints**.

### 4.3 GOAL GUARD for horizon T (1 constraint)

```
goalT → at(box,target)@T
```
The solver is asked `check(goalT)`: "is everything satisfiable when `goalT` is assumed true?" If the answer is
UNSAT, the guard stays in the formula but does no harm: with `goalT` no longer assumed, the solver may set it
false. So nothing ever has to be removed.

---

## 5. Solving: grow T until SAT

The solver starts with INIT only. Each round adds one layer and one guard, then asks again from the **same
initial state**. All steps are decided together; there is no "choose step 0, then continue".

| T | What the solver holds | Variables | Constraints | Result |
|---|---|---|---|---|
| 0 | INIT, guard 0 | 8 | 8 + 1 | UNSAT |
| 1 | + LAYER 0, guard 1 | 24 | 36 + 2 | UNSAT |
| 2 | + LAYER 1, guard 2 | 40 | 64 + 3 | UNSAT |
| 3 | + LAYER 2, guard 3 | 56 | 92 + 4 | **SAT** |

**T = 0: UNSAT.** The guard needs `at(box,target)@0`, but INIT says `¬at(box,target)@0`.

**T = 1: UNSAT.** `at(box,target)@1` is true but `at(box,target)@0` is false, so the frame axiom forces
`DO[release arm1 box target]@0`. That action needs `holding(arm1,box)@0` and `hand-at(arm1,target)@0`, both false
in INIT. Contradiction.

**T = 2: UNSAT.** The box must be released at `target` in step 1 (same frame argument as above, one step later).
That needs `holding(arm1,box)@1` and `hand-at(arm1,target)@1`:
- `holding@1` is false at 0 and true at 1, so the frame axiom forces a grasp in step 0. Only
  `grasp arm1 box start` can run (the box is at start).
- `hand-at(arm1,target)@1` is false at 0 and true at 1, so the frame axiom forces `move-to arm1 start target`
  in step 0.

That is two actions in step 0, and the arm slot allows only one. UNSAT, so no 2-step plan exists.

**T = 3: SAT.** The solver returns a model. The values of the atoms at each time point:

| Time | True atoms |
|---|---|
| 0 | `at(box,start)`, `clear(target)`, `hand-at(arm1,start)`, `handempty(arm1)` |
| 1 | `holding(arm1,box)`, `clear(start)`, `clear(target)`, `hand-at(arm1,start)` |
| 2 | `holding(arm1,box)`, `clear(start)`, `clear(target)`, `hand-at(arm1,target)` |
| 3 | `at(box,target)`, `clear(start)`, `hand-at(arm1,target)`, `handempty(arm1)` |

and the `DO` variables that are true:

| Step | Action | Duration | Energy |
|---|---|---|---|
| 0 | `grasp arm1 box start` | 1 | 1 |
| 1 | `move-to arm1 start target` | 2 | 2 |
| 2 | `release arm1 box target` | 1 | 1 |

T\* = 3, and the UNSAT at T = 2 proves no shorter plan exists.

---

## 6. Where the order "grasp, then move, then release" comes from

Nobody wrote that order down. It is forced by the time indices, because step t's effects and step t+1's
preconditions are **the same variables** (the state at time t+1):

```
time 0 ── step 0 ──▶ time 1 ── step 1 ──▶ time 2 ── step 2 ──▶ time 3
 (INIT)   DO[..]@0    X@1      DO[..]@1    X@2      DO[..]@2    X@3 (goal)
```

Reading the T = 3 case backwards from the goal:

1. `at(box,target)@3` → frame → `DO[release arm1 box target]` happens at some step, say step 2.
2. That release needs `holding(arm1,box)@2` and `hand-at(arm1,target)@2`.
3. Getting both from INIT takes one grasp and one move, which need two different steps (one arm slot per step).
4. A move before the grasp would leave the hand at `target` with the box still at `start`, so the grasp could
   not happen. The only order left is grasp at step 0, move at step 1.

Once the solver finds the model, the plan is just the true `DO[...]@t` variables, sorted by t.

---

## 7. What changes with two arms (env2)

The formula has exactly the same shape. Only the sizes and two pieces differ:

| | This example | env2 |
|---|---|---|
| atoms / ground actions | 8 / 6 | 23 / 36 |
| constraints per layer | 28 | 93 |
| arm slots | 1 `AtMost` (sequential) | 2 `AtMost`, one per arm, so left and right act in parallel |
| bimanual actions | none | `lift`, `lower` appear in *both* slots, so they fill the whole step |
| interference pairs | none | none in env2 (the arms never touch the same atoms); env1 has some: two actions on different arms that conflict get `¬(DO[a]@t ∧ DO[b]@t)` |
| invariants | 2 groups | 4 groups |
| T\* | 3 | 7 |

---

## 8. Reproduce

```bash
cd projects
~/.venvs/armos_ws/bin/python - <<'EOF'
import sys; sys.path[:0] = ['common', 'z3_smt']
from pddl_ground import load
from smt_planner import plan
from joint import format_plan
task = load('../pddl/domains/bimanual_silos.pddl', '../pddl/examples/simple_pick_place.pddl')
p, stats = plan(task, verbose=True)
print(format_plan(task, p))
EOF
```
