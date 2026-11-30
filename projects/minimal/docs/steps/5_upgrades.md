# Upgrades

Grouped by need: **Must** (required for the paper's claims), **Should** (strengthens the paper), **Could** (makes
it better, future work). Background: [3_gnn.md](3_gnn.md) section 7 (rigidity of `legal`),
[4_motion.md](4_motion.md) (continuous parameters), [why_RAL.md](../../../../literature/ideas/why_RAL.md).

## Must

| # | Upgrade | What | Why |
|---|---|---|---|
| M1 | **IK feasibility** | Check every target pose of a primitive (pre-grasp, grasp, place, push start, turn path, carry path) with IK and collision checking before it is offered. Compute the **reach** flag from the same check instead of the hand-written reach tables | The paper claims motion planning and IK constraints; today reach is a table written by hand. A step that is symbolically legal but kinematically infeasible fails only at execution |
| M2 | **Task facts computed, not written** (rigidity of `legal`) | Derive the privileged facts that `legal` uses from the scene: reach from M1; `accepts` and capacity from object and region sizes; `gates` from the articulation model; push paths from free space on the table | `legal` needs these facts at every decision. Today they come from hand-written files ([exec/envs.py](../../exec/envs.py)), so every new scene needs a person to write them |
| M3 | **Scene → graph without a binding file** (perception) | Object poses and which region each object is in, from a perception pipeline (or, as a first step, read automatically from the sim scene), so a new scene needs no hand-made `bind.json` | A graph that "can come from a VLM" must be shown coming from somewhere other than hand annotation |

## Should

| # | Upgrade | What | Why |
|---|---|---|---|
| S1 | **Continuous parameters from perception** | Replace the binding file's hard-coded values: grasps from a grasp planner; articulation axis, pivot and range estimated from perception (drawer travel, door and lid angles, any rotation axis, not only vertical); placement poses sampled inside the region; push direction and distance from the object's geometry and free space | Each primitive's numbers are hand-authored per scene today (one grasp per object, fixed travel, fixed 90° lid). Reviewers will see this as the weak link |
| S2 | **Async clashes inside `legal_one`** | Reject a free-arm step that moves or relies on what the other arm's running action still uses (for example closing a drawer while the other hand holds a jar lid inside it) | Today the sim executor waits instead, and `legal` does not know. The known drawer/jar gap is a rule error |
| S3 | **One source for the rules** | Generate the CP-SAT encoding from `rules.py` (or write the rules once and compile both) | Adding a rule or primitive today means editing rules.py and cpsat.py and re-running the agreement test. This is the main cost of extending the vocabulary |
| S4 | **Show the vocabulary is extensible: one new primitive** | Add one new action end to end (rule, teacher, slot kind, data, retrain), for example pour, and report the cost | Answers "the vocabulary is closed" with evidence instead of a claim |
| S5 | **`blocked_by` relation** (why a region is inaccessible) | `accessible` returns its blockers; the graph gets an edge from each inaccessible region to what blocks it (a joint not open, an earlier slot not filled, a part nobody holds). Details below | The GNN sees `accessible = 0` but not why, so it cannot know what makes the region accessible. Today it relies on a generator pattern (one joint per container, gating that container's own interior) that breaks on new layouts |

## Could

| # | Upgrade | What | Why |
|---|---|---|---|
| C1 | **More primitive types** | pour, regrasp (hand to hand or on the table), wipe, fold, brace / support-hold (arm as a fixture), tool use (pull with a long object) | Covers tasks the 10 actions cannot express; the gaps in [gaps_classical_vs_learned.md](../../../../literature/ideas/gaps_classical_vs_learned.md) §3 |
| C2 | **More goal types** | "upright", "next to", "any 3 in the bin", relational goals between objects | Goals are only object → region and joint → pose today; new goal types need new graph edges |
| C3 | **Graded feasibility** | Replace the yes/no reach and accessible checks with a learned success probability per action and scene | Binary feasibility cannot say "possible but risky"; addresses open problem A2 (conditional feasibility) |
| C4 | **Continuous or soft regions** | Let an object be between regions, or represent its pose within a region | An object that lands between regions cannot be expressed today |
| C5 | **Duration-aware decisions** | Use primitive durations measured online in the scene for the async objective | Async shows no wall-clock gain today; the teacher counts steps, not time |
| C6 | **Learned low-level skills** | Learned controllers under each primitive instead of scripted ones | Robustness to friction, mass and pose noise; the primitives stay the same interface |

## Order

M1 → M2 (reach from M1) → M3 → S1. S2 and S3 are independent and small. S4 is easier after S3. S5 is independent
and should go in before the next retraining, since it changes the graph. The Could items are future work for the
paper.

## S5: `blocked_by`, why a region is inaccessible

### Problem

Gating, slot order and steadiness are generic rules (`rules.accessible`): no action order is written for any task.
But the facts they read are privileged (`Grasp.gates`, which pose is open, `Region.after`), and the graph shows only
their result, the `accessible` flag. `legal` uses these facts to filter: it stops a release into a closed drawer. It
does not say that turning the drawer handle is what opens it. Choosing `turn` as a subgoal, steps before the
place, is left to the GNN.

What the GNN sees for a drawer:

```
interior  --part-->  drawer          accessible = 0
handle    --part-->  drawer          joint = prismatic
handle    --loc--->  drawer-j:closed
drawer-j:closed, drawer-j:open  --part-->  drawer     (identical region nodes, no open/closed feature)
item      --goal-->  interior
```

There is no edge from the handle to the interior, no feature that says which pose is open, and nothing that says
why the flag is 0. The policy has learned a correlation instead: "goal region inaccessible + a jointed grasp point
on the same object → turn it". This holds only because the generator always builds one joint per container,
gating that container's own interior.

"Close after place" is not a rule either: it comes from the goal (`j: closed`) together with gating, since closing
makes the interior inaccessible. Without that goal the teacher leaves the drawer open.

| Cause of `accessible = 0` | Fix | Visible to the GNN today? |
|---|---|---|
| A gating joint is not at its open pose | `turn` that joint (a different action, on a different node) | No: inferred from part edges |
| An earlier slot is empty (`after`) | fill an accessible slot | Not needed: every accessible slot is a valid next choice |
| A slot on a movable part nobody holds | `hold` the part (grasp it and keep it) | No: inferred from part edges |
| The owner stands in an inaccessible region | fix that region first (recursive) | No |

### Change

1. **Rules.** `rules.blockers(T, s, r) -> list[node]`: the same checks as `accessible`, returning the cause of each
   failure instead of `False`. `accessible(r) = not blockers(r)`, so there is one source.
   - A gating joint not open → the joint's grasp point.
   - An earlier slot empty → that slot.
   - A slot on a part nobody holds → the part.
   - The owner stands in an inaccessible region → that region (whose own blockers form the chain).
2. **Graph.** A new relation `blocked_by`: inaccessible region → each of its blockers, plus its reverse. RELS
   goes from 6 to 7 (R from 12 to 14). Optionally, an `open` feature on pose regions (F from 16 to 17).
3. **Teacher, generator, labels.** No change: the edge is computed from state + Φ by the same rules. The teacher
   labels (`data/*.jsonl`) stay valid; only the graphs are re-encoded. Delete `data/cache_*.pkl` first:
   `train.samples` rebuilds the cache only when the `.jsonl` is newer, not when `graph.py` changes.
4. **Retrain.** The number of relation types changes, so the encoder's `W_r` changes shape. Retrain m0 → DAgger,
   or fine-tune from m2 with the new relation weights initialised to zero.

The GNN can then learn one generic subgoal, "act on the blocker of the region I need", instead of a pattern tied to
how the generator builds containers.

### Is it privileged?

Partly. Which joint gates which region is observable: a drawer front visibly gates its interior, so a VLM or the
articulation model (M2) can supply it. Slot order and steadiness come from the assembly model. Capacity, which stays
hidden, is not part of `blocked_by`. In the paper this narrows the "Information" argument (Method, Why a Learned
Policy): the policy sees why something is blocked, not the full Φ.

### Test: hand-written scenes (`tests/scenes.py`)

Run the current m2 and the retrained model on:

| Scene | What it breaks today |
|---|---|
| Cabinet with two doors, each gating its own shelf | part edges cannot say which door opens which shelf |
| Cabinet door in front of a drawer (the joint on one object gates a region on another) | the gating joint is not on the region's owner |
| Decorative hinge that gates nothing, next to a drawer | the correlation says "turn any joint on the object" |
| Jar on a tray, lid gated, tray must be carried | blocker chain through a carried container |

Expected: m2 fails or wastes turns on the first three, and the retrained model solves them at teacher length. Also
re-check validation accuracy and the held-out splits, which should be unchanged or better.

Add a generator option for these layouts (several joints per object, a joint gating a region of another object),
so that training does not reintroduce the one-joint-per-container shortcut.

## New tasks: what works now, what needs a small addition

### Shelf: works without retraining (decisions only)

A shelf is a **fixed object that owns regions with no joint**: one region per level, each with a capacity and with
reach per arm. Fixed containers without a joint are in training; several levels on one object are new, but each level
is just another region that belongs to the shelf.

m2 on hand-built shelf tasks, no retraining (decisions on the rules, not physics):

| Task | Teacher | m2 |
|---|---|---|
| 1 level, both arms reach it, 2 items | 4 steps | ✓ 4 steps |
| 2 levels, upper one right arm only, 3 items | 8 | ✓ 8 |
| 2 levels, each reached by only one arm, 4 items that all need handovers | 15 | ✓ 15 |

What is missing:

- **Execution**: no shelf scene or binding entries. The executor places objects top-down from 15 cm above, which
  would hit the board above a lower level; a shelf needs a front approach (like the drawer bar has). No collision
  avoidance (M1).
- **Order on a shelf** ("fill the back first", "take from the front first"): can be faked with assembly slots
  (`after`), but slots trigger the insert primitive. A proper fix is one small rule.

### Cupboard: works without retraining (decisions only)

A cupboard is a **fixed container with a revolute (hinged) joint** that gates its interior: the "door / fridge" type
the generator trains on (not held out).

| Task | Teacher | m2 |
|---|---|---|
| Handle left arm only, interior both arms, 2 items | 10 steps | ✓ 12 steps (one unnecessary handover) |
| Handle right arm only, interior left arm only, 2 items | 10 | ✓ 10 |
| 3 items, capacity 3 | 11 | ✓ 11 |
| Same with a sliding joint (drawer) | 10 | ✓ 10 |

What is missing:

- **Execution**: a cupboard door has a vertical hinge, which the executor's turn already supports (rotation about a
  vertical pivot; the radius is the distance from the handle to the hinge). Needed: a cupboard scene, binding entries
  (hinge pivot, opening angle, interior box), and a front approach for placing inside.
- **Self-closing doors**: the rules assume an opened door stays open. A door that must be held open while the other
  arm places needs a new rule (below).

### Already supported (no addition, already trained)

Stacking and unstacking blocks; bins and baskets; two-arm trays; drawers; doors and cupboards; jars (hold the jar
steady while turning the lid); peg-in-hole assembly with a slot order; pushing heavy objects; nested containers (jar
inside a fridge).

### Small additions: new facts or one new rule, then fine-tune from m2

| Task | What to add |
|---|---|
| Shelf with front / back order | an ordering rule on regions without the insert primitive (like slot `after`, but for release) |
| Self-closing door or lid ("hold it open") | rule: the region is accessible only while an arm holds the joint at its open pose. Forces true bimanual cooperation |
| Put a lid on a box / close with a loose lid | the box interior is accessible only while its top region is empty (the lid is a one-arm object) |
| Hang on a hook, put in a rack | only new region facts (role, capacity); probably no rule at all |

### Medium additions: a new action

Each needs a rule, the teacher encoding, a slot kind, a generator module, an executor skill, and retraining.

| Task | What it needs |
|---|---|
| **Pour** | a new state value (contents of a container); `pour(arm, source, target)`: holding the source, hand at the target, target accessible; optionally the other arm holds the target steady (bimanual). The executor can tilt with the existing rotate-about-a-pivot skill |
| Regrasp | grasp identity as state (which grasp the hand has), so the policy can switch grasps; needed when a handover or insertion requires a different grasp |
| Wipe / clean | a new goal type ("clean") and a state value per surface |
| Sort by type / "any 3 in the bin" | goals over sets, not one object to one region: a graph change |

### Out of scope for this representation

Cloth folding and other deformables, tool use that changes reach, and precise contact-rich assembly that needs
forces.

For any small or medium addition, retraining means fine-tuning m2 on the old data plus the new task data
(`train.py --init m2`).
