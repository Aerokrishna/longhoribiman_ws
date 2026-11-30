# CP-SAT teacher

Code: [cpsat.py](../../cpsat.py). It uses the rules in [rules.py](../../rules.py) and the task from
[generator.py](../../generator.py) (see [1_task_generator.md](1_task_generator.md)).

The teacher takes a task and a start state and returns a plan with the **fewest joint steps**, and among those the
**fewest arm actions**. Each plan state labels the GNN's training data with the best next step.

## 1. Generic rules, task facts, teacher-only parts

The design splits into three layers:

| Layer | What it is | Changes per task? | Who uses it |
|---|---|---|---|
| **Generic rules** | 4 state variables, the derived properties (where, accessible, empty, reach, steady), the 10 actions with their preconditions and effects, the ordering rules (section 4) | never | teacher, legality check, GNN (through the graph) |
| **Task facts** (privileged) | region roles, capacities, slot order (`after`), which objects fit where (`accepts`), which joint gates which region (`gates`), reach tables, push paths | yes; written by the generator | teacher and legality check only; the GNN sees only their effect on the 3 flags (accessible, empty, reach) |
| **Teacher only** | the CP-SAT encoding, horizon, objective, solver-internal helper variables | never | teacher only |

A new task is only new facts and a new goal. No action, rule or ordering is written per task.

## 2. From the task JSON to the CP-SAT input

```
generator.build(family, seed) ──► Task ──task_to_json──► data/*.jsonl
                                    ▲
task_from_json(json) ───────────────┘
        │  Task.__post_init__ builds lookup tables
        ▼
cpsat.plan(T, budget, H0=12, idle0=None)
        │  1. rules.validate(T.init)            reject an invalid start state
        │  2. rules.actions(T)                  ground every action
        │  3. Encoding(T, H)                    variables + constraints for H steps
        │  4. solve; if infeasible, H += 8 (up to 68)
        ▼
plan = list of joint steps ──► replay() through rules.py ──► returned
```

**Input.** The full `Task`, including the privileged facts, plus:

- `H`: the horizon, the number of steps in the model (starts at 12),
- `idle0` (optional): an arm that is busy in the first step, used for the async labels.

Only the start state ever changes, by planning from `T.with_init(s)`. That is how any state, including a disturbed
one, gets labelled.

**Lookup tables** built by `Task.__post_init__` ([task.py](../../task.py)):

| Table | Meaning |
|---|---|
| `movable` | objects that are not fixed |
| `dynamic` | nodes on a movable object (they move with it) |
| `static` | nodes that never move |
| `carriers` | movable objects that own nodes (containers, two-arm objects, stack blocks, assembly parts with slots) |
| `gated_by` | region → the joints that must be open to use it |
| `dependents` | slot → the slots that must be filled after it |
| `articulated` | grasp points with a joint |

**Grounding** (`rules.actions`). Every instance of the 10 actions that is not ruled out from the start: wrong object
kind, or a static node the arm cannot reach. A 3-object task has about 46 grounded actions.

**Domains** (`Task.domain`). The places an object can be: every region it fits (`accepts`, never its own regions,
never a handover point or a joint pose), its initial place, and "in a hand" if it is a one-arm object.

**Model size.** A 3-object task at H = 15 has about 4,200 variables and 12,700 constraints.

## 3. State variables

The state is only four variables per time t = 0..H:

| Variable | Meaning |
|---|---|
| `loc[x,t]` | region of movable object x, or "in a hand / lifted" |
| `open[g,t]` | the joint of grasp point g is at its open pose |
| `hold[a,t]` | what arm a holds: a one-arm object, a grasp point, or nothing |
| `at[a,t]` | the node arm a is at, or nothing |

Plus two decision variables:

| Variable | Meaning |
|---|---|
| `x[k,t]` | grounded action k runs in step t |
| `z[t]` | the goal holds from time t onward |

The objective uses two counts: `steps` = Σ (1 − z[t]) (the number of steps before the goal holds), and `n_actions`
(arm actions; a carry or a handover counts as 2).

Everything else the rules need (where a nested object is, which arm carries it, whether a region is accessible) is a
function of these four. CP-SAT has no recursion, so `cpsat.py` stores those functions as solver-internal helper
variables. They add no information and are not part of the representation.

## 4. Where the order of actions comes from

No order or precedence is written anywhere, in the task or in the rules. The task gives facts; the rules below are
the same for every task. An action whose precondition is false must wait until another action's effect makes it
true, and that is the whole source of ordering.

1. **Accessibility.** A region can be put into or taken from only if:
   - every joint that gates it is at its open pose;
   - every slot listed before it is filled;
   - its owner, if a two-arm object, is standing (not lifted);
   - its owner, if it is a slot on a movable part, is steady (held, or standing in a fixed object);
   - the region its owner stands in is itself accessible (applied recursively).
2. **Blocking.** An object cannot be grasped while something stands on its top region or on a slot that depends on
   the slot it is in.
3. **Steadiness.** A screw joint can be turned only while its object is held steady by something other than the
   turning arm.
4. **Shut in.** Grasp points of an object that stands in an inaccessible region cannot be grasped or turned.
5. **Holding.** Nothing may move an object while an arm grips one of its grasp points, except a carry that arm takes
   part in.
6. **Persistence.** A state variable changes only through the effect of an action.
7. **Capacity.** A region that is full takes nothing more until something is removed.

## 5. Where preconditions and effects come from

They are **written by hand, twice**:

- [rules.py](../../rules.py): `_pre` holds the preconditions and `_effects` the effects (the "10 rules"). `check` adds
  "no object moves while the other arm holds a grasp point on it"; `apply` adds "a hand at a node that is carried
  away ends up at no node".
- [cpsat.py](../../cpsat.py) `_step` restates the same rules as implications on `x[k,t]`.

Two checks keep the copies in agreement:

- [tests/test_teacher.py](../../tests/test_teacher.py): in sampled states, the joint steps CP-SAT allows must be exactly
  those of `rules.legal`, with the same next states. CP-SAT's optimal length must equal breadth-first search
  ([search.py](../../search.py)) on small tasks.
- `replay()`: every returned plan is re-checked with `rules.check` in both orders of each step.

## 6. The 10 actions

| # | Action (parameters) | Preconditions | Effects |
|---|---|---|---|
| 1 | `move(arm, node)` | not already there; the arm does not hold a grasp point; the arm reaches the node | arm is at the node |
| 2a | `grasp(arm, object)` | hand empty; hand at the object's region; the region is accessible; nothing stacked on the object; no later slot filled on top of it | arm holds the object; the object is "in a hand" |
| 2b | `grasp(arm, grasp point)` | hand empty; hand at the grasp point (for a joint: at its current pose); the other arm does not hold it; its object is not shut in | arm holds the grasp point |
| 3 | `release(arm, region)` | holds an object; hand at the region; the object fits there; the region is accessible and not full | object is in the region; hand empty |
| 4 | `insert(arm, slot)` | as release, for a region with role `slot` (slot order is part of "accessible") | as release |
| 5 | `turn(arm, joint grasp point, pose)` | holds that grasp point; not already at that pose; its object not shut in; the arm reaches the pose; **screw joint**: its object is held steady by something other than this arm | joint is at the new pose; hand is at the pose |
| 6 | `letgo(arm)` | holds a grasp point; not while its two-arm object is lifted | hand empty |
| 7 | `carry(both arms, two-arm object, region)` | each arm holds a grasp point of the object; it is not already there; the target is not on the object itself; both arms reach the target; the target is accessible and not full | object is in the target region; its contents and grasp points go with it |
| 8 | `handover(giver, receiver, air point)` | giver holds an object; receiver's hand empty; both arms reach the point (checked when grounding) | receiver holds the object; giver's hand empty; both hands at the point |
| 9 | `push(arm, pushable object, region)` | hand empty; a push path from the object's region to the target; hand at the object; nobody holds the object's grasp points; the arm reaches the target; both regions accessible; the target is not full | object is in the target region; hand is at the target |
| 10 | `hold(arm)` | a label only: an arm that has no action but grips something | nothing |

Two rules apply to every action:

- **Nothing moves an object while the other arm holds a grasp point on it**, except a carry the arm takes part in.
- **A hand at a node that moves away ends up at no node** (it is "stale").

## 7. All the constraints

### A. Start state (`_init`)

At t = 0, each object's region, each joint's open/closed value, and each arm's `hold` and `at` equal `T.init`.

### B. State invariants at every time t (`_state`)

| # | Constraint |
|---|---|
| B1 | **Capacity**: the number of objects in a region is at most its capacity |
| B2 | **One hand per object**: a one-arm object is "in a hand" exactly when one arm holds it |
| B3 | **One hand per grasp point**: at most one arm holds any grasp point |
| B4 | **Hand position**: a hand's physical place follows from the node it is at; a hand is never at a node of something it carries itself |
| B5 | **No crossed hands**: the two hands are never each on an object the other carries |
| B6 | **Where objects are**: an object held in a hand is at the hand's place; on a fixed region, at that region; inside another object, wherever that object is. Nesting depth rules out an object inside itself |
| B7 | **Steady**: an object is steady if it stands in a fixed object or is held by an arm, directly or through what it stands in |
| B8 | **Accessible**: the accessibility rule of section 4 |

### C. Goal (`_goal`)

| # | Constraint |
|---|---|
| C1 | `z[t]` ⇒ every goal fact holds (object in its goal region; joint at its goal pose) |
| C2 | `z[t]` ⇒ `z[t+1]`: once reached, the goal stays |
| C3 | `z[H]` = 1: the goal holds at the end of the horizon |

### D. Transitions from t to t+1 (`_step`)

| # | Constraint |
|---|---|
| D1 | **Stop at the goal**: no action runs once `z[t]` holds |
| D2 | **Moved**: records which objects change place in this step |
| D3 | **Stale hand**: a hand at a node of an object that moves (not by a carry) ends up at no node |
| D4 | **No moving a held object**: if an arm holds a grasp point of an object and the object moves, the move must be a carry |
| D5 | **Action rules**: each action implies its preconditions and effects (section 6) |
| D6 | **Order-independent parallel actions**: any condition an action reads from the rest of the world must hold at t **and** t+1, so two actions in one step are valid in either order, as `rules.legal` requires |
| D7 | **One action per arm**: each arm takes part in at most one action per step (none in step 0 if it is `idle0`) |
| D8 | **Frame, hold**: an arm's `hold` is unchanged unless one of its actions changes it |
| D9 | **Frame, at**: an arm's `at` is unchanged unless one of its actions changes it or it is stale |
| D10 | **Frame, loc**: an object's region is unchanged unless an action moves it; at most one action moves an object per step |
| D11 | **Frame, joints**: a joint's open/closed value is unchanged unless a `turn` changes it |
| D12 | **Not shut in**: grasping or turning a grasp point requires its object not to stand in an inaccessible region, before and after the step |

### E. Objective and search (`plan`)

| # | Step |
|---|---|
| E1 | Reject an invalid start state (`rules.validate`); return an empty plan if the goal already holds |
| E2 | **Minimise joint steps**. If the model is infeasible, grow the horizon: H = 12, 20, 28, …, up to 68 |
| E3 | Fix steps = T\* (the optimum), hint the first solution, then **minimise arm actions** |
| E4 | `proved` is true only if both solves end OPTIMAL within the budget; data.py skips tasks that are not proved |
| E5 | **Replay** the plan through rules.py, adding the `hold` labels; raises an error if a step is illegal |

### F. All optimal first steps (`first_steps`)

Used for the labels. Steps = T\* and arm actions = the optimum are fixed. Then: solve, record the first joint step,
add a clause that forbids exactly that first step, and solve again. This repeats until the model is infeasible
(all found), k = 8 steps are found, or the budget runs out.

## 8. Which task fact feeds which constraint

| Task fact (from the generator) | Used for |
|---|---|
| object kind flags (one-arm, two-arm, pushable) | which actions exist (grasp only one-arm objects, carry needs a two-arm object with ≥ 2 grasp points, push only pushable objects); whether "in a hand" is in an object's domain |
| region owner | static vs moving nodes; where objects are (B6); nodes moving with their object; steady (B7) |
| region role | slot → `insert` instead of `release`; top → blocking (grasp); air → handover points; pose → turn targets |
| region capacity | B1; "not full" in release, carry and push |
| region after | accessibility (a slot needs earlier slots filled); blocking (grasp) |
| region accepts | object domains, and which release, carry and push actions exist |
| grasp joint and poses | `open[g,t]`, `turn` actions, goals on poses; screw → steadiness |
| grasp gates | accessibility (a region is usable only while its joint is open) |
| reach | prunes moves and releases to static nodes the arm cannot reach; reach preconditions |
| reach_on | reach of nodes on movable objects, depending on where the object stands |
| push_paths | which push actions exist; where a push may start |
| init | A (start state) |
| goal | C (goal) |

## 9. Why this representation rather than PDDL

1. **One domain for all tasks.** A PDDL domain is usually written per task family, with its own predicates and
   operators (`drawer-open`, `on-stack`, `inserted`). Here the 4 state variables, the derived properties and the
   10 actions are fixed; a drawer, a fridge, a jar, a tray and an assembly differ only in facts.
2. **Types by interaction, not by object class.** An object is described by how it can be handled (one-arm, two-arm,
   pushable, fixed) and by its joint type. New objects are new combinations of the same features, with no new
   predicate or operator.
3. **Ordering is never written down.** It comes from 7 generic rules (section 4). A PDDL domain often encodes
   task-specific ordering in operator preconditions.
4. **Recursive, nested world built in.** Where a nested object is, whether a region inside a container inside a
   drawer is accessible, and what moves with a carried object are generic functions. In PDDL they need derived
   predicates (axioms) and quantified conditional effects, which many planners support poorly or not at all.
5. **Two arms are first-class.** A joint step holds one action per arm, valid in either order; two-arm actions
   (carry, handover), "hold", and an arm that is busy (async) are part of the model. PDDL is sequential; temporal
   PDDL exists, but optimal temporal planners are weak.
6. **Any state is a valid start, including off-nominal ones.** A hand at no node, a two-arm object in the air, an
   arm still running its last action. `rules.validate` defines exactly which states are valid, so every disturbance
   produces a state the teacher can label.
7. **The teacher's objective fits the labels.** Proven step-optimal parallel plans, a tie-break on arm actions, and
   the list of **every** optimal first step. Standard PDDL planners return one plan.
8. **The state is already the GNN's graph.** `loc`, `hold`, `at` and the unmet goals are graph edges; accessible,
   empty and reach are node and edge flags. PDDL predicates of any arity do not map directly onto a fixed graph.
9. **Privileged and observable are separated.** The task facts are used only by the teacher and the legality check;
   the GNN sees only their effect on 3 flags. PDDL has no such split.

What PDDL still does better: the rules live in one declarative file (here they are written twice, in rules.py and
cpsat.py), and it is a standard language with off-the-shelf planners.

## 10. Example plan in words

Example task (generated `q-ra`, seed 12): put an item into a small container with a sliding lid, leave the lid
closed, and carry a two-arm box from box spot 1 to box spot 2. The teacher solves it in 15 joint steps:

| Step | Left arm | Right arm |
|---|---|---|
| 1 | move to the sliding lid (`c1-j`) | — |
| 2 | grasp the lid | — |
| 3 | turn the lid to open (`c1-j:open`) | move to the box's right handle (`b1-gr`) |
| 4 | let go of the lid | — |
| 5 | move to left surface 1 (`l1`) | — |
| 6 | grasp the item (`o1`) | — |
| 7 | move to the container interior (`c1-in`) | — |
| 8 | release the item into the container interior | grasp the box's right handle |
| 9 | move to the lid | hold |
| 10 | grasp the lid | hold |
| 11 | turn the lid to closed (`c1-j:closed`) | hold |
| 12 | let go of the lid | hold |
| 13 | move to the box's left handle (`b1-gl`) | hold |
| 14 | grasp the box's left handle | hold |
| 15 | carry the box to box spot 2 (`s2`), both arms | (carry) |

The release in step 8 comes after the open in step 3 only because of the accessibility rule. The right arm grasps
the box handle early (step 8) and holds it, because that costs no extra step: the left arm is busy anyway.

## Commands

```bash
PY=~/.venvs/cpsat/bin/python
$PY generator.py --family q-ra --seed 12 --show       # one task and its optimal plan
$PY tests/test_teacher.py                             # teacher vs rules.py and BFS (a few minutes)
```
