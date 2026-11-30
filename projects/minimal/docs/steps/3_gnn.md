# GNN: input, output, labelled data, loss

Code: [graph.py](../../graph.py) (input encoding), [train.py](../../train.py) (data, loss), [rules.py](../../rules.py)
(legal actions). The network itself ([net.py](../../net.py)) is not covered here.

## 1. What goes in

For one decision the GNN gets exactly three things:

| Input | Shape | Built by |
|---|---|---|
| **Node features** `x` | (N nodes, 16) | `graph.encode` |
| **Edges**, one list per relation | 12 lists of (source, target) pairs | `graph.encode` |
| **Candidate joint steps** (the legal actions), each as two slots | (C candidates, 2 arms, 4) | `rules.legal` or `rules.legal_one`, then `graph.slots` |

It gets nothing else: no task name, no object names or classes, no privileged task facts (roles, capacities, slot
order, which objects fit where, gates, reach tables, push paths), no time step, no history, no "steps to go". Which
arm is free (async) is not a feature either; it shows only through which candidates are offered.

When several decisions are batched, `train.collate` adds bookkeeping vectors (which graph each node and each
candidate belongs to, graph sizes). These carry no information about the scene.

## 2. Nodes

One node per thing in the task, in this order:

| Node type | Which | Count |
|---|---|---|
| arm | the left arm, the right arm | always 2 |
| object | every object: one-arm, two-arm, pushable, and fixed (a fixed drawer cabinet, a fixed assembly base, a fixture) | per task |
| region | every place an object can be: table surfaces, spots, container interiors, stack tops, assembly slots, the handover point in the air, the two poses (closed, open) of each joint | per task |
| grasp point | every handle or joint: handles of two-arm objects, lids, drawer and door handles, screw parts | per task |

## 3. Node features (16)

| Index | Feature | Set for | Changes during a task? |
|---|---|---|---|
| 0 | type: arm | arms | no |
| 1 | type: object | objects that own no region | no |
| 2 | type: region | regions | no |
| 3 | type: grasp point | grasp points | no |
| 4 | type: container | objects that own regions (containers, stack blocks, assembly bases, parts with a slot) | no |
| 5 | side: left | the left arm | no |
| 6 | side: right | the right arm | no |
| 7 | kind: one-arm | objects one hand can pick up | no |
| 8 | kind: two-arm | objects that need both arms (carried by two handles) | no |
| 9 | kind: pushable | objects that can be pushed | no |
| 10 | **accessible** | regions: something can be put into or taken from it now | **yes** |
| 11 | **empty** | regions: it has room for one more object now | **yes** |
| 12 | joint: prismatic | grasp points on a sliding joint (drawer) | no |
| 13 | joint: revolute | grasp points on a hinged joint (door, fridge) | no |
| 14 | joint: screw | grasp points on a screw joint (jar lid, screw part) | no |
| 15 | joint: none | plain handles (two-arm object handles) | no |

The kind flags (7–9) can be combined: a two-arm tray that can also be pushed has both 8 and 9. A fixed object has
all three at 0.

Only two features change during a task, **accessible** and **empty**. Both are computed by `rules.py` from the
privileged task facts (gates, slot order, capacity, …). This is how the privileged facts reach the GNN.

## 4. Relations (6, each also reversed: 12 edge types)

| Relation | Source → target | Meaning | Changes during a task? |
|---|---|---|---|
| **loc** | movable object → region | the object stands in that region | yes |
| | joint grasp point → pose region | the joint is at that pose (closed or open) | yes |
| **hold** | arm → object or grasp point | the arm holds it | yes |
| **at** | arm → region or grasp point | the hand is at that node | yes |
| **reach** | arm → node | the arm can reach that node **now** (computed by `rules.reach`; nodes on a movable object depend on where the object stands and on who carries it) | yes |
| **part** | region or grasp point → its object | the node belongs to that object and moves with it | no |
| **goal** | object → region, joint grasp point → pose region | the goal for it, present **only while not yet met** | yes |

Each relation is also added in reverse (region → object for loc, object → arm for hold, …), so a node can receive
messages along either direction. Edge types 0, 2, 4, 6, 8, 10 are forward; 1, 3, 5, 7, 9, 11 their reverses.

A movable object in a hand has no loc edge; its position shows through the hold edge. A hand at no node has no at
edge.

## 5. Legal actions as input

The GNN never invents an action. It scores a list of **candidate joint steps** that the rules allow:

| Situation | Candidates | Function |
|---|---|---|
| **Lockstep**: both arms are free | every legal joint step: one two-arm action (carry, handover), one single-arm action (the other arm idle, or `hold` if it grips something), or one action per arm that is valid in either order | `rules.legal` |
| **Async**: one arm is still running an action (already applied to the state) | the free arm's legal single actions, plus **wait** (no action; `hold` if it grips something) | `rules.legal_one` |

Each candidate is encoded as **two slots, one per arm** (left, right). A slot is four indices:

| Field | Meaning |
|---|---|
| kind | one of 12 slot kinds (below) |
| arm | node index of this arm |
| object | node index of the object or grasp point involved, or −1 |
| target | node index of the target node, or −1 |

The 12 slot kinds: idle, move, grasp, release, insert, turn, letgo, carry, handover (giver side), receive (receiver
side), push, hold.

Which node goes in the object field:

| Kind | object field | target field |
|---|---|---|
| move | — | the node moved to |
| grasp | the object or grasp point grasped | — |
| release, insert | the object held | the region |
| turn | the joint grasp point | the pose |
| letgo, hold | the grasp point or object held | — |
| carry | the two-arm object | the region (same in both slots) |
| handover / receive | the object handed over | the handover point (same in both slots) |
| push | the pushed object | the region |
| idle | — | — |

## 6. What comes out

| Output | Meaning | Used for |
|---|---|---|
| **One score per candidate** | softmax over the candidates gives a probability distribution over the legal joint steps | acting: the policy takes the highest-scoring candidate (greedy); training: the policy loss |
| **Value** (one number per state) | predicted remaining optimal steps, divided by 20 | training only (an auxiliary loss); not used for acting yet |

Because the softmax runs only over legal candidates, an illegal step never gets probability.

## 7. How the legal actions are computed (`rules.legal`)

`legal` is a hard mask on the GNN. The GNN only ranks what `legal` offers: `legal` decides what is possible, the GNN
chooses among it. It is built in four layers ([rules.py](../../rules.py)).

### Layer 1: grounding (`actions(T)`)

Computed once per task and cached; it does not look at the current state. It drops every action that can never be
legal in this task:

| Action | Grounded only if |
|---|---|
| move(arm, node) | the node is not a joint pose region, and the arm reaches it (or it is on a movable object: checked in layer 2) |
| grasp(arm, object) | the object is one-arm |
| grasp(arm, grasp point) | the arm reaches the grasp point (or it is on a movable object) |
| release / insert(arm, region) | some one-arm object fits the region (`accepts`), and the arm reaches it. A `slot` region gets insert, any other region gets release |
| turn(arm, joint, pose) | the grasp point has a joint, and the arm reaches that pose |
| letgo(arm) | the task has any grasp points |
| handover(giver, receiver, point) | the point is an `air` region, both arms reach it, and the task has one-arm objects |
| push(arm, object, region) | the object is pushable, the region is the target of a push path and the object fits it, and the arm reaches it |
| carry(both arms, object, region) | the object is two-arm with at least 2 grasp points, and it fits the region |

### Layer 2: preconditions in the current state (`check(T, s, x)`)

Each grounded action is tested against the current state.

**The derived properties the checks use** (all computed from the state and the task facts):

| Property | Meaning |
|---|---|
| reach now | static node: in the arm's reach table. Node on a movable object: looked up at the place the object stands now (`reach_on` table, else the reach of that place); false if the arm itself carries the object |
| accessible | every joint gating the region is open; earlier slots are filled; its owner is not a lifted two-arm object; a slot on a movable part needs the part steady; the place the owner stands in is accessible (recursive) |
| empty | the region holds fewer objects than its capacity |
| steady | the object is fixed, held by an arm, or stands in something steady |
| shut in | the object stands in a region that is not accessible |
| fits | the region accepts the object |

**Preconditions per action** (`_pre`; the same table as "6. The 10 actions" in
[2_cpsat_teacher.md](2_cpsat_teacher.md)):

| # | Action (parameters) | Preconditions |
|---|---|---|
| 1 | `move(arm, node)` | not already there; the arm does not hold a grasp point; the arm reaches the node now |
| 2a | `grasp(arm, object)` | hand empty; hand at the object's region; the region is accessible; nothing stacked on the object; no later slot filled on top of it |
| 2b | `grasp(arm, grasp point)` | hand empty; hand at the grasp point (for a joint: at its current pose); the other arm does not hold it; its object is not shut in |
| 3 | `release(arm, region)` | holds an object; hand at the region; the object fits there; the region is not on what the arm carries; the region is accessible and empty |
| 4 | `insert(arm, slot)` | as release, for a region with role `slot` (slot order is part of "accessible") |
| 5 | `turn(arm, joint grasp point, pose)` | holds that grasp point; not already at that pose; its object not shut in; the arm reaches the pose; **screw joint**: its object is steady without this arm |
| 6 | `letgo(arm)` | holds a grasp point; not while its two-arm object is lifted |
| 7 | `carry(both arms, two-arm object, region)` | each arm holds a grasp point of the object; it is not already there; the target is not on the object itself; both arms reach the target; the target is accessible and empty |
| 8 | `handover(giver, receiver, air point)` | giver holds an object; receiver's hand empty (reach of the point was checked in layer 1) |
| 9 | `push(arm, pushable object, region)` | hand empty; a push path from the object's region to the target; hand at the object; nobody holds the object's grasp points; the arm reaches the target; both regions accessible; the target is empty |
| 10 | `hold(arm)` | not tested: a label added in layer 3 |

**One extra check across both arms:** a move, push or handover is rejected if it would shift an object whose grasp
point the other arm holds.

### Layer 3: joint-step composition (`legal`)

From the actions that pass layer 2:

1. **Each action on its own.** The other arm gets `hold` if it grips something, otherwise it stays idle. This
   includes the two-arm actions (carry, handover).
2. **Every pair** (one left single-arm action, one right single-arm action) such that:
   - both are legal now;
   - each is still legal after the other has run;
   - both orders give the **same** next state.

   This is what "parallel" means: the two actions must not interfere.

### Layer 4: async variant (`legal_one(T, s, arm)`)

Used when one arm is still running an action. That action is already applied to `s`. The candidates are the free
arm's legal single actions (layers 1–2) plus **wait** (`hold` if it grips something, else idle).

**After the choice:** `apply` runs the effects and marks a hand "at no node" if the node it was at moved away.
`validate` (which states are valid) and `goal_holds` are separate and not part of `legal`.

Sizes in the example task (`q-ra`, seed 12): 53 legal steps at the start (13 single actions + 40 pairs), 5 at plan
step 7.

### How rigid it is

**Generic (not rigid):**

- No per-task code, no task names, no orderings. Everything is written over node types and task facts.
- A drawer, a jar, a tray and an assembly all pass through the same code; only the facts differ.
- It works from any valid state, including off-nominal ones: a hand at no node, a lifted object, a disturbed scene.

**Rigid, from most to least important:**

| Rigidity | Effect |
|---|---|
| **Relies on privileged facts at test time** (reach tables, `reach_on`, `accepts`, capacity, `after`, `gates`, push paths, roles) | The GNN never sees them, but `legal` uses them at every decision. In a real scene someone must supply them; today they are written by hand ([exec/envs.py](../../exec/envs.py)). This is the main practical limit, and the reason to compute them from geometry (IK for reach, etc.) |
| **Binary, discrete feasibility** | Reach and accessibility are yes/no per region. There are no continuous poses and no "possible but risky". An object must be in a region; one that lands between regions cannot be expressed |
| **Fixed vocabulary** (10 action kinds, hard-coded branches in `actions`, `_pre`, `_effects`) | A new action (pour, regrasp, brace) needs code in rules.py and cpsat.py, a new slot kind, and retraining |
| **Fixed rule types** (gating, slot order, stacking, screw steadiness, capacity, shut in, holding) | A new kind of dependency (for example "keep the lid held while the other arm inserts") needs a new rule |
| **Parallel = must not interfere** | Two actions in one step must give the same result in either order. Truly coupled simultaneous actions exist only as carry and handover |
| **Deterministic effects** | Legality assumes every action succeeds. A failure shows only as a new state at the next decision |
| **Async treats the running action as done** | `legal_one` can offer a step that physically clashes with the action still running. The sim executor ([exec/run_sim.py](../../exec/run_sim.py)) waits in that case; `legal` itself does not know. Known gap: closing a drawer while the other hand holds the lid of a jar inside it is allowed |

**What this means for the GNN:** it is only as general and as safe as `legal`. If `legal` wrongly allows an
infeasible step, the GNN may pick it; if it leaves out a feasible one, the GNN can never pick it. Within the
notation `legal` is generic; the rigidity is in the inputs it needs (hand-written facts, binary reach) and in the
closed vocabulary. Loosening it means computing the facts from the scene (reach from IK and collision checks,
accessible and empty from geometry), and later replacing the binary checks with a learned feasibility model
([gaps_classical_vs_learned.md](../../../../literature/ideas/gaps_classical_vs_learned.md) §1).

## 8. What one labelled example looks like

Labelled data is in `data/<split>.jsonl`, one line per task: the task (`task_json`), its name, family, seed,
categories, optimal steps `T`, arm actions `A`, and a list of `examples`. One example (the state above):

```json
{
  "t": 7,
  "state": {"at":   {"left": "c1-j:open", "right": "b1-gr"},
            "hold": {"left": "c1-j",      "right": "b1-gr"},
            "loc":  {"b1": "s2", "c1": "l2", "c1-j": "c1-j:open", "o1": "l1"}},
  "free": null,
  "complete": true,
  "labels": [[["hold", ["right"], null, null], ["letgo", ["left"], null, null]]],
  "ctg": 8
}
```

| Field | Meaning |
|---|---|
| `t` | step of the teacher's plan this state comes from (−1 for a DAgger state) |
| `state` | `at`, `hold`, `loc`: where each hand is, what it holds, where each object is and each joint's pose |
| `free` | `null`: lockstep (both arms choose). An arm name: async, only that arm chooses; the other arm's running action is already applied in `state` |
| `labels` | **every** optimal first joint step from this state (up to 8), found by the teacher's `first_steps` |
| `complete` | true if the label list is the full set (not cut at 8 or by the time budget) |
| `ctg` | cost to go: the optimal number of remaining joint steps (target of the value output) |

The task has 18 examples: 15 lockstep (one per plan step) and 3 async. About 65% of examples have one optimal step,
29% two, the rest three or more.

The graph and the candidates are not stored. They are rebuilt from `state` and `task_json` when the data is loaded
(`train._featurize_task`). Each candidate is then marked label / not label. A label that is not among the candidates
is dropped, and an example with no label left is skipped.

## 9. The loss

For one example with candidates C, scores s_c, label set Y\* (the optimal first steps) and value output v:

```
p(c)   = exp(s_c) / Σ_{c' ∈ C} exp(s_c')                    softmax over the legal candidates

L      = −log Σ_{y ∈ Y*} p(y)   +   0.5 · (v − ctg / 20)²
          └── policy loss ──┘        └─── value loss ───┘
```

The loss is averaged over a batch of 64 examples.

- **Policy loss**: the probability of picking *any* optimal step should be high. Summing over Y\* means the model
  is not forced to split its probability between equally good steps; it may put it all on one of them.
- **Value loss**: squared error between the predicted and the true remaining steps (scaled by 1/20), weight 0.5.

Example with several labels: the start state of the same task has 53 legal joint steps and 3 optimal ones. m2
gives "left arm moves to the lid" 0.9934, "both arms move to the box handles" 0.0045, "left arm to the lid, right
arm to the right handle" ≈ 0. Policy loss = −log(0.9934 + 0.0045 + 0.0000) = 0.002.

**Reported metric**: top-1 accuracy, i.e. the highest-scoring candidate is one of the optimal steps. It is reported
separately for lockstep and async examples.
