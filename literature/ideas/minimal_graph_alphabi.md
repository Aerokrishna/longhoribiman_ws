# minimal_graph_alphabi: a minimal graph state for the GNN and the CP-SAT teacher

- CP-SAT is a **privileged teacher**: it plans with the full world state (object types, geometry, reach). Its state is encoded in the minimal graph below, and the GNN is trained to pick the teacher's next step from that graph alone.
- Scope: pick-and-place, articulated objects, two-arm carrying, handover, assembly by insertion. Out of scope: spring-loaded joints, tools, pouring, cooking-type tasks.
- Contributions: coordination (optimal order, role allocation), generalism (new objects = new combinations of the same features), online recovery (any perturbed state is a new graph; the teacher can label it), implicit behaviours (found later by search / RL over the same primitives).

## Nodes

| Type | What it is |
|---|---|
| arm | left or right arm |
| object | a thing that is moved, and holds nothing (item, pot, peg) |
| container object | **any object that other objects go in or on**: bin, tray, chest, fridge, drawer cabinet, bag, a block's top, an assembly part with slots |
| region | a place: table spot, the interior or slot of a container object, a handover point in free space, a joint end pose |
| grasp point | a handle or lid where the grasp location matters; small objects are held directly, without a grasp point |

## Node features (F = 16)

| Feature | Values | On |
|---|---|---|
| type | arm, object, region, grasp point, container object | all |
| arm side | left, right | arm |
| object kind | 1-arm, 2-arm, pushable (multi-hot: a box can be 1-arm and pushable; a fixed fridge is all 0) | object, container object |
| region | accessible (can be put into / taken from now), empty (has room) | region |
| grasp point | prismatic, revolute, screw, none | grasp point |

`accessible`, `empty` and `reach` are computed by the teacher from the privileged state during training (door open, tray on the table, earlier assembly parts in place, geometry), and by perception at test time.

## Relations (R = 12: six, each also reversed)

| Relation | From → to | Meaning |
|---|---|---|
| loc | object / container object / grasp point → region | where it is; no `loc` edge = held in the air |
| hold | arm → object / container object / grasp point | the arm holds it |
| at | arm → region / grasp point | where the hand is |
| reach | arm → region / **grasp point** | the arm can reach it (role allocation) |
| part | region / grasp point → its container object or object | belongs to |
| goal | object / container object / grasp point → region | where it must end |

Joint state uses regions, not features: an articulated grasp point has two region nodes, its open and closed end poses. `loc` says where the joint is now, `goal` where it must end ("close the fridge").

## Objects in this encoding

| Object | Encoding |
|---|---|
| item | object, 1-arm |
| heavy box | object, pushable |
| bin / basket | container object, pushable; interior region |
| tray | container object, 2-arm + pushable; two grasp points (none); spot regions on it |
| drawer | container object (fixed); grasp point prismatic with open / closed regions; interior region, accessible when open |
| fridge / chest / oven | as drawer, grasp point revolute |
| jar | container object, 1-arm; lid = grasp point screw with open / closed regions; interior accessible when open |
| block in a tower | container object, 1-arm; top region (empty = nothing on it) |
| assembly part | container object, 1-arm (or 2-arm); slot regions, each accessible once its earlier parts are in |
| nut / bolt | bolt = container object, 1-arm; nut = object with a screw grasp point (loose / tight regions) |

## Assembly conventions

- **Attachment = containment.** An inserted part has a `loc` edge to a slot region of the other part. Contents move with their container, so a joined sub-assembly moves as one body. No attachment relation is needed.
- **Stabilize = hold the owner.** A slot (or a screw grasp point) on a movable part is `accessible` only while an arm holds that part; on a fixed part it always is. Same rule as holding the jar while turning its lid.

## Rules (CP-SAT planning model)

State: `at(arm)`, `hold(arm)`, `loc(x)` for every object, container object and grasp point (none = in hand), and the flags `accessible(r)`, `empty(r)`, `reach(arm, n)`.

| # | Rule (silo) | Applies to | Precondition | Effect |
|---|---|---|---|---|
| 1 | move(a, n) σ1 | region, grasp point | reach(a, n); a holds no 2-arm object | at(a) ← n |
| 2 | grasp(a, x) σ3 | 1-arm object or container; grasp point | a holds nothing; a at x (or at loc(x)); loc(x) accessible; nothing stacked on x | hold(a) ← x; a loose object leaves its region |
| 3 | release(a, r) σ3 | region | a holds a 1-arm object o; a at r; accessible(r); empty(r); r not part of o | loc(o) ← r; hold(a) ← none |
| 4 | insert(a, r) σ7 | slot region | as release, plus: earlier slots of r's part are filled; r's part is fixed or held by the other arm | loc(o) ← r (o now moves with the part); hold(a) ← none |
| 5 | turn(a, g, p) σ8 | prismatic / revolute / screw grasp point | a holds g; p is g's other end pose; screw: g's owner is fixed or held by the other arm | loc(g) ← p; at(a) ← p; owner's interior accessible ↔ p is "open" |
| 6 | let go(a) σ3 | grasp point | a holds g; g's owner is not lifted | hold(a) ← none |
| 7 | carry(a, b, c, r) σ4 | 2-arm object or container | a and b each hold one of c's grasp points; reach(a, r) and reach(b, r); empty(r) | loc(c) ← r; contents move with c; reach recomputed |
| 8 | handover(a, b, o, h) σ5 | 1-arm object or container, free-space region | a holds o; b holds nothing; both reach h | hold(b) ← o; hold(a) ← none |
| 9 | push(a, x, r) σ9 | pushable object or container | a holds nothing; a at x; r empty and reachable along a push path | loc(x) ← r; contents move with x; reach recomputed |
| 10 | hold(a) σ6 | the arm itself | a holds something | nothing changes (keeps a part steady for rules 4 and 5) |

| Flag | Computed by the teacher as |
|---|---|
| accessible(r) | Depends on r's owner. Articulated: its grasp point is at the "open" pose. 2-arm: resting on a region. Assembly part: earlier slots filled, and the part fixed or held. Anything else: 1. |
| empty(r) | fewer objects at r than its capacity |
| reach(a, n) | kinematic reach from the current poses; a container's regions and grasp points are reached where the container stands; recomputed after a carry or push |

Privileged, used only by the teacher: capacities, slot order, which regions are tops / slots / interiors, push paths, geometry. The GNN sees only their effect on the three flags; the silo in each action candidate (σ3 vs σ7) tells it which kind of region it is dealing with.

## Input to the GNN (as implemented, `projects/minimal/graph.py`)

The network gets two things per decision: the graph of the current state, and the list of candidate steps to score.
It gets nothing else: no task name, no object class, no privileged fact.

**1. Graph**

Nodes: the 2 arms, every object, every region (pose regions of joints included), every grasp point.

| Node feature columns (16) | Set on | Changes during a task |
|---|---|---|
| 0–4 type: arm, object, region, grasp point, container object | all | no |
| 5–6 arm side: left, right | arms | no |
| 7–9 kind: 1-arm, 2-arm, pushable | objects, container objects | no |
| 10–11 accessible, empty | regions | **yes** |
| 12–15 joint: prismatic, revolute, screw, none | grasp points | no |

| Edge type (each also reversed: 12) | From → to | Changes during a task |
|---|---|---|
| loc | object → its region; articulated grasp point → its current pose region | yes |
| hold | arm → the object or grasp point in its hand | yes |
| at | arm → the node its hand is at | yes |
| reach | arm → every node it can reach now | yes |
| part | region / grasp point → the object it belongs to | no |
| goal | object / grasp point → its goal region | yes: present only while that goal is not met |

Absent edges carry meaning: no `loc` edge = in a hand (or a 2-arm object in the air); no `at` edge = the hand is at
no node (start of a task, or the object it was at was carried away); no `goal` edges at all = the task is done.

**2. Candidates**

- Normal decision: every legal joint step of the state (from `rules.legal`).
- One arm busy (async): the other arm's legal single actions, plus "wait". The busy arm's action is already applied
  to the state, so the graph shows the world as it will be when that action ends.

Each candidate is two slots, left arm and right arm. A slot is `(action, arm node, object node, target node)`:

| Action | Object pointer | Target pointer |
|---|---|---|
| idle | – | – |
| move | – | the node to go to |
| grasp | the object or grasp point | – |
| release / insert | the held object | the region |
| turn | the grasp point | the pose region |
| let go | the held grasp point | – |
| carry (both slots) | the 2-arm object | the region |
| handover (giver) / receive (receiver) | the object | the handover point |
| push | the object | the region |
| hold | what the hand grips | – |

**Output:** one score per candidate (softmax over the candidates; the top one is executed) and one value (remaining
steps).

Example, fridge task, door closed, right hand holds the bottle at the fridge interior, left hand holds the door
handle: the interior region has accessible = 0, empty = 1; edges hold(left → door), hold(right → bottle),
at(left → door), at(right → fridge-in), goal(bottle → fridge-in); the bottle has no loc edge. One candidate is
`[turn, left, door, door:open] ‖ [hold, right, bottle, –]`.

## Tasks

From [benchmark_tasks.md](benchmark_tasks.md): sets 1–2 (numbers, L-numbers) and set 3 (S-numbers).

### Rearrangement (7)

| # | Task | Encoding |
|---|---|---|
| 5 | Lift pot | 2-arm object, two grasp points |
| 9 | Transfer through a gate | handover forced by `reach` |
| 11 | Divide a block tower | blocks as containers with a top region |
| 13 | Two-arm transport | bins as containers, handover |
| 14 | Bulky objects into a bin | push + two-arm pick; the two-arm rotation is dropped |
| 15 | Drag tray to the edge, then lift | pushable 2-arm tray; grasp points reachable only at the edge |
| L20 | Set the table via a tray | load tray, slide to edge, joint lift, unload |

### Articulated pick-and-place (9)

| # | Task | Encoding |
|---|---|---|
| 1 | Hinge chest | fixed container, revolute lid, interior region |
| 2 | Bottle in fridge (no spring) | fixed container, revolute door |
| 3 | Item in drawer, role swap | prismatic grasp point; `reach` decides the roles |
| 6 | Tray out of oven | revolute door; tray pushed out of the interior, then two-arm lift |
| 17 | Close jar / turn valve | screw / revolute grasp point; the other arm holds the jar |
| L12 | Oven → counter → stove | 6 + 5; lid placed into the pot |
| L13 | Fridge restock from the far side | 2 + 13 |
| L15 | Pack a chest with many items | 1 with many items |
| L16 | Unscrew jar, fill, close | "fill" = place items into the jar |

### Assembly (11, using the assembly conventions)

| # | Task | Encoding |
|---|---|---|
| 18 | Insertion in the air | socket = container held in the air; peg inserted into it |
| 16 | Join blocks in the air, attach to a peg | block B held, A inserted into B's slot; the pair (B with A in it) placed on the peg |
| L1 | Fabrica Beam (5 parts) | parts as containers with slots; one arm holds the sub-assembly, the other inserts |
| L2 | Fabrica Gamepad (6 parts) | as L1; press fits are insertions |
| L4 | Fabrica Stool (9 parts) | as L1; roles swap by handover |
| L5 | Planetary gearbox from scratch | carrier with planet / sun / ring slots; one arm holds the carrier |
| L6 | Gearbox, resume from a partial state | L5 starting with some slots filled |
| L7 | Gearbox, wrong part placed | sun gear in a planet slot: the slot is full and not the gear's goal, so it is taken out first |
| L8 | Shoe shelf (4 boards, 11 joints) | one arm holds the board, the other inserts dowels; screws are screw grasp points |
| L9 | Chair (6 parts, 22 joints) | as L8 |
| L10 | Nut on bolt | one arm holds the bolt; the nut's screw grasp point goes from loose to tight |

Sim cost: Fabrica needs MuJoCo SDF or convex-decomposed collision, or slightly enlarged clearances. Gear teeth can be replaced by keyed cylinders. Shoe shelf and chair are the longest (22 and 40 stages).

### Implicit behaviours (11)

Each task has a forced variant (the obvious plan is infeasible) and an optional one (the obvious plan is slower). The teacher finds the strategy because the rules allow it (push then reach is recomputed; a hand can keep holding); the claim to test is that the policy uses it on tasks where it was never demonstrated.

| # | Behaviour | Encoding |
|---|---|---|
| S1 | Push the basket to the items | pushable container; its interior is reached where it stands |
| S2 | Slide a tray between the arms in phases | as S1 with a tray |
| S4 | Slide a flat book to the edge, then grasp | grasp point reachable only when the book is at the edge region |
| S7 | Swap two objects, no free spot | a hand is the buffer (hold while the other arm moves) |
| S8 | Reorder a 3-block tower, no free spot | as S7, blocks as containers |
| S9 | Cycle 3 objects through 3 slots | as S7 |
| S12 | Handover vs place-and-pick on a shared spot | both are legal; the cheaper one is chosen |
| S13 | Push neighbours aside instead of picking them | pushable objects, push paths |
| S14 | Push an obstacle away from a drawer | the obstacle's region blocks the drawer grasp point's `reach` |
| S19 | Carry a basket and hand it over | handover of a 1-arm container; contents move with it |
| S20 | Tray as a batch carrier | load, carry, unload instead of one-by-one handovers |

**Total: 38 tasks.**

**Not covered:** 4, 20, L18, S16–S18 (tools); 7, 12 (bridge), L17, S3 (simultaneous actions); 8 (pouring); 10, 19, L3, L14, L19, S10, S11 (orientation, handover pose); S5, S6 (pivoting); S15 (sweeping several objects); L11 (only geometry).
