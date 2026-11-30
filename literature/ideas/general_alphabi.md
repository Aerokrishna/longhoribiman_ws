# general_alphabi: removing task-specific features, operators and runtime filters

Follow-up to [plan_alphabi.md](plan_alphabi.md) ("Input as implemented"). The trained policy (v1_r3) has three kinds of task-specific design:
- **Class features.** Node types and region kinds name object classes (drawer, tray, tray handle).
- **Operator slots.** The 12 slot kinds are the minimal model's operators, not the silos.
- **Patch filters.** A layer of runtime filters in `realtime_view` fixes cases the policy never saw: lockstep training, no disturbances in the data, no collision model.

Goal: everything task-specific comes from a property description of the scene (VLM or hand-written), and the rest is learned. Retraining is acceptable.

## 1. Node features: properties, not classes

The 7 types and 9 region kinds are replaced by the properties below. The state / goal flags (holds, in hand, in the air, has a goal, goal met, occupied, reachable now, goal is lifted) stay.

**Object properties**

| Feature | Values |
|---|---|
| graspable with one hand | 0/1 |
| needs two hands to lift | 0/1 |
| liftable | 0/1 (heavy = 0) |
| pushable | 0/1 |
| holds objects (is a place) | 0/1 |
| capacity | 1 / few / unlimited |
| items can be taken out | 0/1 (deep bin = 0) |
| articulation | none / prismatic / revolute / screw |
| joint value | normalised 0…1 |
| spring-loaded | 0/1 |
| later | size; pose relative to each arm base; category text embedding |

**Part / region roles** (on region nodes, linked to their object by `part`)

| Role | Replaces |
|---|---|
| support surface | surface, site |
| interior | drawer inside |
| opening | tray opening |
| handle | drawer handle, tray handle |
| free-space point | handover point |
| rest spot | spot |
| joint end pose | drawer open position |
| home | home |

Today's objects in the new encoding:

| Today | Object properties | Parts |
|---|---|---|
| drawer | articulated prismatic, joint value 0/1, spring optional | handle, interior (capacity 1), joint end pose |
| tray | needs two hands, liftable, holds objects | 2 handles, openings, rest spots |
| basket / bin | pushable, holds objects, capacity; takeable = 0 for a deep bin | the object is the place |
| heavy item | pushable, not liftable | — |
| item | graspable with one hand, liftable | — |

A new object is a new combination of properties, not a new column:
- fridge door: articulated revolute, spring-loaded;
- chest lid: articulated revolute, interior;
- jar lid: articulated screw.

## 2. Output slots: silo + role + pointers

```
slot = (silo ∈ {σ1…σ9, idle}, role ∈ {solo, leader, follower}, arm, object/part pointer, target pointer)
```

| Old slot kinds | New |
|---|---|
| move | σ1 |
| grasp, release, letgo | σ3; close vs open follows from the target (an object → close, a place → open) |
| joint-open, joint-closed | σ8; the target pointer is the joint end pose or the handle |
| carry-up, carry-to | σ4; target none or a rest spot |
| give, receive | σ5 with roles leader / follower |
| push | σ9 |

Scoring is unchanged: e = E_silo + E_role + A h_arm + O h_obj + T h_target, and the softmax is over legal candidates only.

## 3. Rules: one per silo, over properties

Replaces the class branches in `cpsat/model.py` (`check_act`, `accessible`, `actions`).

| Silo | Precondition | Effect |
|---|---|---|
| σ1 move | target reachable (later IK); hand empty or holding a liftable object | `ee ← target` |
| σ3 grasp o | hand empty; hand at a handle of o or at o's place; o graspable with one hand, or this arm's handle of a two-handed object; taking from a place: place accessible and items can be taken out | `hold ← o`; a loose object: `loc(o) ← hand` |
| σ3 release into p | holds o; p accessible; room left; p not part of o | `loc(o) ← p` |
| σ3 let go of a handle | owner not in the air | `hold ← none`; spring-loaded: `q ← closed` |
| σ8 joint | holds a handle of articulated o; not at target | `q(o) ← target`; `ee ←` joint end pose |
| σ4 carry | every arm holds a handle of o | o and everything it carries move |
| σ5 handover | leader holds o; follower empty; both at a free-space point | `hold` passes over |
| σ9 push | hand empty, at o; o pushable; target free and reachable | `loc(o) ← target` |

**Place p is accessible to arm a** if the hand is at one of p's access nodes, and p's owner is open (if articulated), and down (if it needs two hands). This one rule covers drawer insides, tray openings and baskets.

## 4. Legality layers

| Layer | Checks |
|---|---|
| L1 candidates | Which silo can act on which node: a fixed table of silos × part roles (graspable → σ3, handle → σ3 / σ8, place → σ3 release, pushable + free region → σ9, two handles → σ4). Replaces the per-task `actions()` pre-filter, which only drops statically unreachable tuples and is logically redundant |
| L2 preconditions | The rules of §3, plus IK reach of the actual grasp / place pose in the current state (object poses change) |
| L3 pairs | Order independence (current), plus arm–arm clearance of the two calls (end-pose capsules or swept volume along σ1). Replaces the crossing and sweep-conflict checks |

L1–L3 only remove physically impossible or unsafe steps. Preference stays learned. IK and clearance scores can also enter the graph as edge features.

## 5. Runtime: what replaces the layer-4 filters

| Filter (realtime_view) | Cause | Replacement |
|---|---|---|
| keep running actions; early start of the free arm's next step | lockstep joint-step training | asynchronous decisions (§6) |
| margin hysteresis; stopping moves | re-query on every event | a scored **continue** candidate per running call |
| only moves are stopped | — | kept, as a silo property: σ1 / σ2 can be interrupted; contact and coupled silos cannot |
| fail count ≥ 2; visited-state mask | BC only saw the teacher's states | DAgger under disturbances; node feature "last attempt on this object failed" |
| urgent | no motion in the state | training with slide disturbances; tracking stays in the silos |
| crossing; sweep conflict | no collision model | L3 clearance |
| stuck-arm and map checks | bookkeeping | L1 from the scene graph |
| owned objects / `merge` | self-caused vs external change | kept, generalised: an event is any difference between the observation and the **predicted effect of the running silos**; owned objects are compared against the prediction instead of skipped |

## 6. Asynchronous decisions

- **When:** the policy is queried when an arm becomes free, or on an event.
- **Input:** each arm node gets its running silo (one-hot or none), its progress 0…1 (measured online, not from a duration table), and edges to its object and target.
- **Candidates:**
  - one arm busy: the free arm's L1–L3-legal calls, checked as a pair against the running call; idle; continue / stop for an interruptible running call; rendezvous calls (σ5 / σ4 as follower: go to the meeting node and wait);
  - both arms free: joint steps as today.
- **Labels:**
  1. record states where an arm becomes free while the other is busy (asynchronous rollouts in MuJoCo, or in an abstract simulation with random progress);
  2. solve CP-SAT from each state with the constraint "the busy arm's first action is its running call";
  3. the free arm's part of the optimal first step is the label; ties among shortest plans go to the fewest idle arm-steps (no durations).
- **Optional later:** RL fine-tuning in sim with elapsed sim time as cost (times measured online).

## 7. Retraining order

| Step | Change | Test |
|---|---|---|
| 1 | Property features (§1) and silo slots (§2). `model.py` unchanged; its legal steps are re-encoded. Re-run BC on the existing data | closed loop matches today: env1 87.0 s, env2 81.8 s, env3 65.1 s; 382/382 on the test splits |
| 2 | Property rules (§3), then IK in L2 | old and new `Mo.legal` return the same set on every train / val state |
| 3 | Asynchronous input, candidates and labels (§6); continue candidate | idle time vs today's realtime_view (env1: 13 s waiting at the handover, 8.9 s holding the tray) |
| 4 | DAgger under the disturbance protocol ([benchmark_tasks.md](benchmark_tasks.md)); then delete layer 4 except the belief update | recovery rate on the disturbance protocol, with no runtime masks |
