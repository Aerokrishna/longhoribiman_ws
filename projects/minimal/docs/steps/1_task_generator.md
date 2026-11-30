# Task generator

Code: [generator.py](../../generator.py) (uses [builder.py](../../builder.py), output type in [task.py](../../task.py)).

The generator writes symbolic tasks only: no PDDL and no MuJoCo scene.

## How it works

1. **Table** (`table()`): 1–3 surfaces on the left side (`l1…`, left arm only), 1–3 on the right (`r1…`, right arm
   only), 0–2 in the middle (`m1…`, both arms), and usually (85%) a handover point in the air, `mid`.
2. **Choose modules** (`compose()`): the family decides which modules go into the task. For example, `q-ra` means
   exactly one rearrangement module and one articulated module.
3. **Build each module** (`m_items`, `m_heavy`, `m_carry`, `m_container`, `m_stack`, `m_assembly`, `m_nested`).
   Each one adds its objects, regions and grasp points, sets where they start, and sets their goals.
4. **Size check** (`build()`): if the number of movable objects is outside the family's range (1–5 for training,
   6–8 for `mix-more`), it redraws.
5. **Randomness:** which arm reaches what, capacities, whether a joint starts open, slot order, and so on. The seed
   fixes all of it: `build(family, seed)` is deterministic.

## Modules, object kinds and names

Objects are never given real names like apple or banana; they are `o1`, `b1`, `c1`, and so on. Heavy, carry,
container, stack and assembly are types of **module** (small sub-task templates), not object types. An object itself
has only a **kind**: 1-arm, 2-arm, pushable, or fixed (all flags 0).

The name prefix tells you which module made the object:

| Module | Object kind (what the GNN sees) | Names |
|---|---|---|
| items | 1-arm | `o1`, `o2` |
| heavy | pushable only | `h1` |
| carry | 2-arm, with 2 grasp points | `b1` + `b1-gl`, `b1-gr` |
| container (joint × kind) | fixed / 1-arm / pushable / 2-arm, owns an interior region, optional joint | `c1` + `c1-in`, `c1-j` |
| stack | 1-arm blocks, each with a top region | `k1` + `k1-top` |
| assembly | base (fixed or 1-arm) with slots; parts are 1-arm | base `a1`, slots `a1-s1`, parts `p1`, sub-parts `q1`, fixture `f1` |
| nested | small screw-lid container placed inside a big fixed one | `c1`, `c2` |

The GNN also has a node-type flag, "container", for any object that owns regions. A drawer, fridge, jar, bin or tray
is a container with a different (joint, kind) pair:

| Familiar name | joint | kind |
|---|---|---|
| drawer | prismatic | fixed |
| fridge / chest / oven | revolute | fixed |
| jar | screw | 1 |
| bin | none | p |
| tray | none | 2 |

Four (joint, kind) pairs are held out of training (`HELD_OUT`) and used only in the `newtype` test split.

The GNN never sees names. In MuJoCo ([exec/envs.py](../../exec/envs.py)) the node names are the scene's (`banana`,
`drawer-h`), but they still reach the GNN only as features.

## Categories (`meta.categories`)

A label on the task taken from its modules. It is used only for the training mix and for per-category results; the
GNN never sees it.

| Category | Modules |
|---|---|
| **rearrangement** | items, heavy, carry, stack, and a container **without a joint** (bin, tray) |
| **articulated** | a container **with a joint** (drawer, door, jar…), and nested |
| **assembly** | assembly (slots, insertion) |

The family fixes which categories appear: `q-r` has only rearrangement, `q-ra` has rearrangement + articulated,
`q-ras` has all three, and so on. The training set uses the quota families `q-*`.

## Task fields

### regions: places an object can be

- **owner**: `null` for the table or free space; otherwise the object it belongs to (`c1-in` belongs to `c1`). If
  the owner moves, the region moves with it.
- **role**: `surface` (table spot), `interior` (inside a container), `top` (top of a stack block), `slot` (assembly
  slot), `air` (handover point `mid`), `pose` (the closed or open end of a joint).
- **capacity**: how many objects fit. Usually 1, `null` means unlimited, and container interiors have k or k+1.
- **after**: assembly only, the slots that must be filled before this one. This is the random insertion order.
- **accepts**: which objects fit here. `null` means any object (other than the region's own owner; `air` and `pose`
  regions take no object). The spots `s1` and `s2` accept only `b1`, and slot `a1-s2` accepts only its own part.

What varies: the number of table surfaces on each side (1–3), the middle surfaces (0–2), whether `mid` exists (85%),
capacities, and slot order.

### grasps: places a hand can hold

- **owner**: the object the grasp point belongs to.
- **joint**: `none` (a plain handle, like `b1-gl`), or `prismatic`, `revolute` or `screw` (an articulated joint).
- **poses**: articulated joints only, a pair of regions `<g>:closed` and `<g>:open`. Turning the joint moves it from
  one to the other.
- **gates**: the regions that are accessible only while this joint is open (`c1-j` gates `c1-in`).

What varies: the joint type, whether the joint starts open (15%), and whether a part has a screw to tighten.

### reach: which arm reaches which fixed node

`reach.left` and `reach.right` list the nodes that do not move: table regions and the nodes of fixed objects.

- `l*` → left arm only, `r*` → right arm only, `m*`, `mid` and the carry spots `s*` → both arms.
- For fixed containers and fixtures, the zone (L, R or M) is random, so the arm that can open a drawer differs
  between tasks. This is what forces handovers and splits the roles between the arms.

### reach_on: reach of nodes on a movable object

When an object moves, its nodes move with it. By default a node on a movable object takes the reach of the place
where the object stands. `reach_on` overrides that per place: `{node: {place: arms}}`.

- Example: `b1-gl: {s1: [left], s2: [left]}` means the left handle of `b1` is reachable only by the left arm, at
  either spot.
- For a 2-arm container, the interior at each spot gets a random zone, for example "only the right arm can load it
  at s2".

### init: start state

- `at`: where each hand is. At the start this is always `null` for both (the hand is at no node).
- `hold`: what each hand holds. At the start, `null` for both.
- `loc`: the region of each movable object, plus the current pose of each articulated grasp
  (`c1-j: c1-j:closed`).

What varies: which free surface each item starts on, whether one item starts inside a container (25%), the starting
arrangement of a stack, and the starting pose of a joint.

### goal: target `loc` for a subset of things

- Objects map to a region: `o1 → c1-in`, `b1 → s2`.
- Articulated grasps map to a pose: `c1-j → c1-j:closed` (the joint must end closed, 75% of the time).
- Anything not listed can end anywhere.

What varies: items go to the other side 75% of the time (which often needs a handover), movable containers sometimes
have to be moved, and stacks get a new arrangement.

### push_paths: allowed pushes

A list of pairs `(from region, to region)`, usually in both directions. Only pushable objects use them (heavy, a bin,
a 2-arm container that can also be pushed). An object can be pushed only along a listed path.

### meta

`family`, `seed`, `modules` (with their parameters), `categories`, `objects` (number of movable objects).

## Output format

The output is a `Task` object ([task.py](../../task.py)), saved as JSON with `task_to_json`.

**Example: `q-ra`, seed 12** (one carry module plus one container with a prismatic joint and kind 1-arm). The `//`
comments are added here and are not part of the JSON:

```json
{
 "name": "q-ra-12",
 "objects": {"b1": [false, true, false],          // [1-arm, 2-arm, pushable] → b1 is 2-arm
             "c1": [true, false, false],          // 1-arm container (a small box with a sliding lid)
             "o1": [true, false, false]},         // 1-arm item
 "regions": {
   "mid": {"owner": null, "role": "air", "capacity": null},        // handover point
   "l1": {...surface}, "l2": {...surface}, "r1": {...surface},
   "s1": {"role": "surface", "accepts": ["b1"]}, "s2": {...},      // spots for the 2-arm object
   "c1-in": {"owner": "c1", "role": "interior", "capacity": 1},
   "c1-j:closed": {"owner": "c1", "role": "pose"}, "c1-j:open": {...}},
 "grasps": {
   "b1-gl": {"owner": "b1", "joint": "none"}, "b1-gr": {"owner": "b1", "joint": "none"},
   "c1-j":  {"owner": "c1", "joint": "prismatic",
             "poses": ["c1-j:closed", "c1-j:open"], "gates": ["c1-in"]}},   // c1-in usable only when open
 "reach": {"left": ["l1","l2","mid","s1","s2"], "right": ["mid","r1","s1","s2"]},
 "reach_on": {"b1-gl": {"s1": ["left"], "s2": ["left"]},       // b1's left handle: left arm only
              "b1-gr": {"s1": ["right"], "s2": ["right"]}},
 "push_paths": [],
 "init": {"at": {"left": null, "right": null}, "hold": {"left": null, "right": null},
          "loc": {"b1": "s1", "c1": "l2", "c1-j": "c1-j:closed", "o1": "l1"}},
 "goal": {"b1": "s2", "c1-j": "c1-j:closed", "o1": "c1-in"},
 "meta": {"family": "q-ra", "seed": 12, "categories": ["articulated","rearrangement"], "objects": 3,
          "modules": [["carry", {}], ["container", {"joint":"prismatic","kind":"1","k":1}]]}
}
```

In words: put `o1` into `c1`, leave `c1` closed, and carry `b1` from `s1` to `s2`. The CP-SAT teacher solves it in
15 joint steps:

```
1  move(left, c1-j)                                9  move(left, c1-j)       + hold(right)
2  grasp(left, c1-j)                              10  grasp(left, c1-j)      + hold(right)
3  turn(left, c1-j:open) + move(right, b1-gr)     11  turn(left, c1-j:closed) + hold(right)
4  letgo(left)                                    12  letgo(left)            + hold(right)
5  move(left, l1)                                 13  move(left, b1-gl)      + hold(right)
6  grasp(left, o1)                                14  grasp(left, b1-gl)     + hold(right)
7  move(left, c1-in)                              15  carry(b1 → s2)   (both arms)
8  release(left, c1-in) + grasp(right, b1-gr)
```

## What reaches the GNN

Only `objects` (the kind flags), the graph structure (`owner` gives the part edges, grasp `joint` type) and the
state (`at`, `hold`, `loc`, unmet `goal`) go to the GNN directly. Region `role`, `capacity`, `after`, `accepts`,
`gates`, `reach`, `reach_on` and `push_paths` are hidden from it; it sees them only through the **accessible**,
**empty** and **reach** flags that [rules.py](../../rules.py) computes.

## Commands

```bash
PY=~/.venvs/cpsat/bin/python
$PY generator.py --family q-ra --seed 12 --show          # print one task and its optimal plan
$PY generator.py --report --per-family 20 -j 4           # solve samples of every family, print statistics
```
