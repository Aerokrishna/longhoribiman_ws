# alphabi plan: from a task-independent state to learned bimanual coordination

Four stages. Each stage builds on the previous one and has its own test. A stage is worth continuing only if it
passes its test. Existing code: [projects/alphabi](../../projects/alphabi) (BC, executor, stage 4 parts, benchmark; [METHOD.md](../../projects/alphabi/METHOD.md)),
[projects/common](../../projects/common) (grounder, domain, task generator), [projects/z3_smt](../../projects/z3_smt) (Z3 planner),
[projects/search_based](../../projects/search_based) (Dijkstra oracle), [projects/cpsat](../../projects/cpsat) (CP-SAT, stages 1–2). Silos: [problem_statement.tex](../../problem_statement.tex).

| Stage | Output | Question it answers |
|---|---|---|
| 1. State and action model | scene graph format + a minimal silo model on it (8 operators, 4 kinds of state variable) | Can every task be written in one format, with one action model, and no per-scene rules? |
| 2. Optimisation planner | optimal silo plans with arm roles and timing, on the minimal model | What is the best achievable plan, and how slow is it to compute? |
| 3. Behaviour cloning (BC) with a graph neural network (GNN) | a fast policy imitating the planner | Does a learned policy generalise to unseen tasks? |
| 4. Expert iteration with MCTS | a policy that improves on the planner | Can search find better coordination than the planner's model allows? |

---

## Why the model changes (2026-11-06)

The current PDDL domain ([pddl/domains/bimanual_silos.pddl](../../pddl/domains/bimanual_silos.pddl), 15 operators,
alphabi copy 16) has three problems that work against generalism:

1. **Too many operators.** STRIPS needs one fixed effect list per operator, so one silo splits by context: σ3
   alone is 9 operators (release on a surface, into a tray, into a container, handle variants, ...). Lift / lower
   are separate σ4 operators instead of one move with a target.
2. **Too many atoms.** The Z3 encoding has one Boolean per (predicate, arguments): `at(mug, A)` true and
   `at(mug, B)`, `at(mug, C)`, ... false. env4 already has 28 fluent atoms and 72 ground actions (50 are `move-to`).
3. **Scene-specific facts written by hand.** `reachable`, `push-path`, `handover-point`, `placeable` are
   written into each problem file and never change, even when a tray or basket moves.

The fix for each: effects become graph edits that work for every kind of place (1); multi-valued state
variables, one per object or arm (2); feasibility computed from the scene's geometry instead of written as
predicates (3).

---

## Stage 1: scene graph and minimal silo model

**Goal.** One format for every scene, with any number of objects and grasp points, and one action model on top of
it that never mentions a specific kind of object. A perception pipeline or a vision-language model (VLM) must be
able to fill in the graph. The planner (stage 2) and the network (stage 3) both read it.

### Scene graph

Three node types:
- **Arm:** base pose, end-effector pose, gripper state.
- **Object:** category name, pose, size, articulation (none / prismatic / revolute) and its joint value.
- **Place:** anything that can hold objects: a table slot, a tray, a basket, a drawer interior, an insertion site,
  a handover point in the air. A place can be part of an object (a tray is an object whose top is a place; a
  drawer's inside is a place). Grasp points and handles are parts as well, so their number varies freely.

Edges:
- **`loc`**: each object points to the node it rests in, on, or is held by (a place or an arm). This is the
  state. `part-of` links parts to their object.
- **Geometric relations** for the network: proximity, `blocks` (computed from poses).
- **Goal:** a set of `loc` edges (and joint values) that must hold, e.g. `loc(cup) = drawer/inside`,
  `q(drawer) = closed`. A VLM translates a language instruction into this set.

```json
{
  "arms":    [{"id": "left", "ee": "left/home", "gripper": "open"}, {"id": "right", "ee": "right/home"}],
  "objects": [
    {"id": "cup1", "category": "cup", "pose": [...], "size": [...],
     "parts": [{"id": "cup1/side", "kind": "grasp"}]},
    {"id": "drawer1", "category": "drawer", "joint": {"type": "prismatic", "value": 0.0},
     "parts": [{"id": "drawer1/handle", "kind": "handle"}, {"id": "drawer1/inside", "kind": "place"}]}
  ],
  "places":  [{"id": "table/s1", "pose": [...]}, {"id": "table/s2", "pose": [...]}],
  "loc":     {"cup1": "table/s1"},
  "goal":    {"loc": {"cup1": "drawer1/inside"}, "q": {"drawer1": "closed"}}
}
```

**Where each field comes from.** Poses and sizes: segmentation + depth, or a 6D pose estimator. Categories, part
kinds and the goal: the VLM. `loc`: from poses with geometric rules (support / containment), so the VLM doesn't have
to get it right. Category feature: a text embedding of the name, so a new category lands near similar known ones.
Table places: the surface parts plus a few sampled slots.

### State: four kinds of variable

| Variable | Values | Replaces (old predicates) |
|---|---|---|
| `loc(o)` | a place or `hand` (items); `down` / `up` (two-handed objects) | `at`, `in`, `lifted` |
| `hold(a)` | the object arm a grips, or none | `holding`, `gripping`, `handempty`, `free` |
| `ee(a)` | the node the hand is at | `hand-at` |
| `q(o)` | joint value, only for articulated objects | `closed`, `sealed` |

(Implemented in [projects/cpsat](../../projects/cpsat). `hold` was split out of `loc` so that gripping a handle,
which does not move the object, and carrying an item are the same variable.)

**Object kinds** (physical properties, the same in every scene, not per-scene rules): item (graspable or not:
heavy, container), two-handed (a tray: one hand on it anchors that arm; in the air only while both hands hold it),
articulated (a drawer; `spring`: shuts when let go), container / tray as places, optionally deep (items cannot be
taken back out).

**One generic rule for every action: moving a node moves its subtree.** A carried tray moves the mugs on it, a
pushed basket moves the bar inside it, opening a drawer moves its inside. No predicate is needed for this.

Derived, never stored:
- `empty(a)` ⇔ no o with `loc(o) = a`.
- `room(p)`: free space on / in place p, from its geometry (replaces `clear`, `placeable`).
- `accessible(n)`: no ancestor of n is a closed container (replaces `sealed`).

Computed from geometry, never written by hand:
- **`feasible(arm, silo, target | graph)`**: IK + collision on the current graph (replaces `reachable`,
  `push-path`, `handover-point`). Cached per scene, recomputed when something moves. Later a learned model
  (stage 4).

### Operators: one per silo (two for σ3)

| Silo | Operator | Pre (the same for every scene) | Effect |
|---|---|---|---|
| σ1 moveTo | `move(a, n)` | `feasible` | `ee(a) ← n`; what a holds moves with it. If it holds a handle, `q` changes along the joint (this replaces σ8 pull-open) |
| σ2 syncMoveTo | two σ1 in one step | both `feasible` | both `ee ← …` |
| σ3 grasp / release | `grasp(a, o)` | `ee(a) = o`, `empty(a)`, `accessible(o)` | `loc(o) ← a` (or `both` if the other arm holds it too) |
| | `release(a, p)` | `loc(o) = a`, `ee(a) = p`, `room(p)` | `loc(o) ← p`, for any place: table, tray, basket, drawer |
| σ4 spatialSync | `syncCarry(o, target)` | `loc(o) = both`, `feasible` | o (and its subtree) moves to target. Lift, lower and carry are targets, not operators |
| σ5 handover | `handover(o, g → r, n)` | `loc(o) = g`, `empty(r)`, n `feasible` for both | `loc(o) ← r` |
| σ6 hold | `hold(a, o)` | `loc(o) = a` | no state change: a timing constraint, o stays fixed while the other arm acts |
| σ7 insert | `insert(a, o, site)` | `loc(o) = a`, `ee(a) = site` | `loc(o) ← site` |
| σ9 push | `push(a, o, target)` | `empty(a)`, `ee(a) = o`, `feasible` | `loc(o) ← target` (subtree comes along) |

8 operators instead of 16, 4 kinds of state variable instead of 13 predicates. No operator mentions trays,
drawers, baskets or containers. Every precondition is 1–3 checks on the graph plus one `feasible` call.

**What this costs.** The symbolic model knows less. The self-closing drawer, "a lifted tray can't be released",
container-specific rules are gone. Their consequences now appear as execution surprises (observed ≠ predicted →
replan, as `replan.py` already does) or are learned from simulation (stage 4). Expect more plans to fail at
execution until feasibility is learned.

**Test.**
- Write env1–env5 as scene graphs. The minimal model must solve each of them; compare plan lengths with the
  current PDDL plans and list every difference with its cause (a removed rule, or a feasibility difference).
- Produce the graph automatically from the MuJoCo state (extends `state.py`) and compare with the hand-written one.
- Change `generator.py` to output scene graphs, so the stage 3 data uses this format.
- Optional: run the VLM on rendered frames; measure `loc` and goal precision / recall against MuJoCo ground truth.

---

## Stage 2: constrained optimisation planner on the minimal model

**Goal.** Given the scene graph and the goal, find the plan with the shortest makespan, including which arm does
what, when the arms act together, and which strategy to use (handover, shared surface or push). This planner is
also the source of labels for stage 3.

**Encoding (new).** Multi-valued, lifted. Per arm a and step t:
```
silo[a,t] ∈ {σ1, …, σ9, idle}    obj[a,t] ∈ objects    target[a,t] ∈ nodes
loc[o,t] ∈ nodes                 ee[a,t] ∈ nodes        q[o,t] ∈ joint values
```
- The decision variables are the same tuple the stage 3 policy outputs.
- Frame, per object: `loc[o,t+1] = loc[o,t]` unless an action at t names o or one of its ancestors. One equality
  per object instead of one clause per Boolean atom.
- Arm slots: one tuple per arm per step; a coupled silo (σ2, σ4, σ5) sets both arms' tuples.
- Interference: two arms may not name the same object in one step, except in a coupled silo.
- No grounding of every (operator, arguments) combination. env4: about 4 state + 6 decision variables per step,
  instead of 28 + 72 Booleans.
- `feasible` enters either as a lookup table computed before solving, or lazily: solve optimistically, check the
  chosen (arm, silo, target) with IK, add a "not this" cut on failure (the loop of Pan 2021).

**Options.**
- **Z3 with the new encoding.** Enum / integer sorts; reuses the incremental horizon search and lexicographic
  costs of `smt_planner.py`.
- **CP-SAT with the new encoding.** Native finite domains, usually stronger at optimisation; also the natural
  place to add asynchronous timing (interval variables, "start/end together" for coupled silos).
- **Current Boolean Z3 (have it).** Kept as the reference: the new encoding must find plans of the same length on
  env1–env5 and the generated tasks, except where the removed rules mattered.
- **DP or A\* over states.** Exact and simple; checks optimality on 3–4 item tasks.

**Recommendation.**
- Implement the multi-valued encoding in CP-SAT first (finite domains are native there); keep Z3 Boolean as the
  reference.
- Add asynchronous rescheduling later, in the same CP-SAT model: keep silo order and arms, optimise timing.
- Action costs: the calibrated MuJoCo durations (`out/durations.json`). Under failures, expected durations with
  retries (already in `abstract.py`).

**Test.**
- Same plan length as the Boolean Z3 planner on every task (or an explained difference), and matches DP on small
  tasks.
- Planning time against the number of items, for both encodings, up to the time-out. That curve shows where a
  learned policy has to be faster.

---

## Stage 3: behaviour cloning with a GNN

**Goal.** Test whether a learned policy generalises to unseen tasks. The stage 4 network has the same input and
architecture, so this result also holds for stage 4.

### What the policy learns

Four things, all from the planner's choices, none written as rules:
1. **Sequencing:** which object to deal with next (the precedence the planner resolved, e.g. open the drawer
   before placing the cup in it).
2. **Role allocation:** which arm does it, given where things are.
3. **Coordination mode:** both arms in parallel, one coupled silo (handover, sync carry), or one arm while the other
   holds or idles.
4. **Implicit feasibility:** the planner never labels an infeasible action, so the network learns to avoid them.
   It is a tendency, not a guarantee (see "Does it generalise").

### Input

The stage 1 scene graph, as a graph with typed nodes and typed edges.
- **Node features:** type (arm / object / place / part); category text embedding; pose relative to the robot base
  frame (position + orientation); size; joint type and value; for arms, gripper state and end-effector pose.
- **Edges:** `loc` (child → parent, both directions with different types), `part-of`, `ee` (arm → node), proximity
  (k nearest nodes, with relative pose as edge feature).
- **Goal:** extra edges of type `goal-loc` (object → goal place) and a goal value on articulated nodes. Satisfied
  goals are flagged, so the network sees what is left to do.
- **Optional:** `feasible` edges (arm → node) from the IK cache. Without them, the network must learn feasibility
  from poses; with them, it generalises more easily but depends on the IK check at test time. Train both and
  compare.
- **Asynchronous later:** each arm node also gets the silo it is running and the time left.

### Input as implemented (v0 → v1_r3)

The trained network uses a **symbolic** version of this graph: no poses, sizes, category embeddings or proximity
edges. Reachability comes from the hand-written `reach` facts, not from IK. Built by
[graph.py](../../projects/alphabi/bc/graph.py) from the CP-SAT minimal model, one graph per state.

**Nodes:** the 2 arms, every region a hand can be at, every object. Names never enter the features.

**Node features (29, binary):**

| Group | Size | Values |
|---|---|---|
| Type | 7 | arm, item, heavy, container, tray (two-handed), drawer, region |
| Region kind | 9 | home, surface, drawer inside, tray opening, drawer handle, tray handle, handover point (air), drawer open position, spot (where a tray can stand) |
| Arm side | 2 | left, right |
| State + goal | 11 | arm holds an item / a body; object in hand / in the air; has a goal / goal met; drawer open / must end closed; place occupied / reachable now; goal is "lifted" |

**Edges:** 8 relations, each also reversed as its own type (16 in total).

| Relation | From → to | Changes during the task |
|---|---|---|
| `loc` | object → place it is in or on | yes |
| `hold` | arm → object it grips | yes |
| `ee` | arm → region the hand is at | yes |
| `access` | region → container reached there (where the container stands now) | yes |
| `reach` | arm → region it can reach | no |
| `goal` | object → goal place | no |
| `part` | region → object it belongs to (opening, handle, inside) | no |
| `push` | region → region along a push path | no |

**Example: env2_bar_exchange, initial state** (17 nodes):

```
nodes  left, right (arm) · home-l, home-r (home) · la1 la2 lg1 lg2 rb1 rb2 rg1 rg2 (surface) · mid (air)
       a1 a2 b1 b2 (item, has-goal)
loc    a1→la1  a2→la2  b1→rb1  b2→rb2           (la1, la2, rb1, rb2 flagged occupied)
ee     left→home-l  right→home-r
reach  left→{home-l, la1, la2, lg1, lg2, mid}   right→{home-r, rb1, rb2, rg1, rg2, mid}
goal   a1→rg1  a2→rg2  b1→lg1  b2→lg2
```

Only `mid` is reachable by both arms, so every item has to be handed over there.

**How the policy reads it.** Five layers of relational message passing (hidden 128) give one embedding per node.
Every legal joint step is scored from its two slots (left, right), each embedded as
kind + arm + object + target node embedding, together with the mean-pooled graph embedding. The softmax is over the
legal steps only. A value head predicts the remaining optimal steps. Code: [net.py](../../projects/alphabi/bc/net.py).

**Gap to the planned input above:** poses, sizes, category embeddings, proximity edges and IK `feasible` edges are
still missing. The 11-09 pivot (learned conditional feasibility) would add them.

### Network

- Encoder: a relational graph network (message passing with edge types, 4–6 layers) or a transformer over node
  tokens with edge-type attention bias. Output: one embedding per node plus a pooled graph embedding. About
  100k–500k parameters, trainable on CPU.
- Permutation invariant: renumbering objects does not change the output, and any number of nodes works.

### Output: one joint step, decoded head by head

A joint step is either one coupled silo (both arms) or one action per arm (each may be idle). The heads are
**autoregressive**: each head sees the choices already made.

```
mode head        : {coupled, decoupled}                       softmax over 2
-- decoupled: for arm = left, then right (right conditioned on left's choice)
silo head        : {σ1, σ3-grasp, σ3-release, σ6, σ7, σ9, idle}   softmax over silos
object pointer   : attention score of the arm embedding against every object node   softmax over objects
target pointer   : score against every node                                          softmax over nodes
-- coupled: silo head over {σ2, σ4, σ5}, then object and target pointers for the pair
value head       : remaining makespan (regression)
```

- **Pointers instead of fixed outputs:** the object and target heads score the nodes that exist in this graph.
  The action space grows and shrinks with the scene, and no action list has to be enumerated.
- **Continuous θ** (exact grasp pose, exact place pose inside a place) is not predicted here. The target node fixes
  the region; the controller or a sampler picks θ. A θ head can come later (stage 4).

**Does each head give only one answer?** Each head gives a **probability distribution**, not one action. At test
time:
- **Greedy:** take the most likely value at each head. One joint step, the fastest option.
- **Top-k / beam:** keep the k best (silo, object, target) tuples by their product probability. If the best one
  fails `feasible` or the structural mask, take the next one without a new network call. This is also the MCTS
  prior in stage 4.
- The policy runs **closed loop**: after each step (or each event, once arms are asynchronous) the scene graph is
  updated from observation and the network is called again. It never commits to a whole sequence.

### Masks: the only preconditions kept

Structural checks that hold for every scene and cost one line on the graph:
- the object pointer may only point to object nodes, the target pointer to places (release, push) or objects /
  parts (move, grasp);
- `release`, `insert` and `handover` need the arm to hold something; `grasp` needs an empty arm;
- coupled silos need both arms free (or both on the same object for σ4).

These are the operator preconditions of stage 1 without `feasible`. Masked values get probability zero.
Everything scene-specific (reach, room, collisions) is left to the network and then checked by `feasible` on the
chosen tuple.

### Training

- **Data.** The generator makes many tasks per family as scene graphs. The stage 2 planner solves each. Every
  state along each optimal plan is one example.
- **Labels: a set, not one action.** Several first steps are often equally good. `first_steps(s, k)` gives all
  optimal first joint steps Y*(s). Loss: **−log Σ_{y ∈ Y*} p(y)**, so the network may put its mass on any of them.
  p(y) is the product of the head probabilities along y (teacher forcing on the earlier heads).
- **Value loss:** squared error between the value head and the planner's cost-to-go from s.
- **DAgger:** run the trained policy in the abstract simulator, label the states it reaches with the planner, add
  them to the data and retrain. This fixes compounding errors (the policy leaves the planner's distribution and has
  never seen how to recover).
- **Failure states:** the abstract simulator's failures (dropped handover, missed grasp, perturbations) produce
  states the optimal plans never visit. Labelling them with the planner teaches recovery.
- **Size:** start with ~2k tasks × ~10 states, grow until the held-out curves flatten.

### Does it generalise to any graph without preconditions?

Not to *any* graph. What to expect:
- **More objects, new layouts, new module combinations:** likely, if the local patterns (an arm near an object
  near a free place) were seen in training. Message passing works on local structure, not on the total count.
- **New categories:** partly, through the text embedding, if their geometry is close to known ones.
- **A new interaction type** (a module never seen, e.g. no drawer in training): expected to fail. The network
  cannot learn what opening something means without examples.
- **Infeasible actions:** it will sometimes choose them, more often on new scenes. That is why the masks stay, the
  chosen tuple is checked with `feasible`, top-k gives a fallback, and the closed loop replans after surprises.
- **Long horizons:** small mistakes compound. DAgger and the closed loop are the fix; the value head shows where
  the policy is lost (its predicted cost-to-go stops decreasing).

### Test splits

1. New seeds of the training families.
2. More items than in training (e.g. train with 5 items, test with 8–10).
3. Held-out combinations of known modules (e.g. train without `kitchen`, test on `kitchen`).
4. A held-out module (e.g. no `drawer` in training). Expected to fail; it shows the limit of generalisation.

**Baselines.** The stage 2 planner (optimal makespan); a random step among the masked choices (what the masks alone
achieve); greedy search on a relaxed-plan heuristic (whether the network learned more than a generic heuristic).

**Measures.** Success rate, makespan gap to the planner, infeasible choices per episode (how often `feasible`
rejected the top-1), dead ends, time per decision. Report each with and without DAgger, and with and without
`feasible` edges in the input.

**Pass condition.** High success on splits 1–3 and a small makespan gap on splits 1–2. If even split 3 fails with
DAgger, fix the representation or the network before stage 4. More training will not fix it.

---

## Stage 4: expert iteration with MCTS

**Goal.** Beat the planner. Two places where it can:
1. Better coordination under uncertainty.
2. Behaviours the planner's model leaves out, such as pushing a basket toward the other arm or holding an object
   steady for the other arm.

**Where it can win, and where it can't.**
- Deterministic tasks already in the planner's vocabulary: the planner is optimal, so search can at best match it.
  This matches the 11-03 result.
- Random failures and durations: the objective becomes expected makespan, and search with chance nodes is the
  right tool. The planner is no longer optimal here.
- New behaviours (enablers): search can only find side effects that its simulator models. Over symbolic effects
  it can only find the planner's plans again. With the stage 1 model, `feasible` is recomputed from geometry after
  every move, so a push that brings a basket into the other arm's reach is visible to search, as long as the
  simulator updates poses (a fast 2D quasi-static simulator, or a learned effect model).

**Method.**
- Start from the stage 3 network (policy and value). Don't train from scratch.
- **Search: Gumbel AlphaZero.** It improves the policy even with few simulations per decision (16–64), which matters
  on CPU. Use chance nodes for silo success or failure and for duration noise. The top-k tuples of the policy
  heads are the expanded children.
- **Decisions are event-driven:** a new decision whenever an arm becomes free. This handles asynchronous arms.
- **Reward:** negative makespan divided by the planner's makespan on the same task, so different tasks give rewards
  on the same scale. Add a penalty for failing the task.
- **Training loop:** run search on many tasks, then train the policy toward the search's action distribution and the
  value toward the episode returns. Repeat, and gradually add more items and harder families (curriculum).
- **Learned feasibility:** train a `feasible` head on the IK / simulator outcomes collected during search, so the
  policy stops depending on the IK cache.
- **Simpler alternative:** PPO with action masking in the same simulator. It is easier to set up, but weaker
  on long horizons. Use it only if search turns out too slow.

**Order of environments.**
1. Abstract simulator with failures and durations (exists; port to the stage 1 model).
2. Add geometry-dependent feasibility: cached IK checks, then a learned feasibility model.
3. MuJoCo for final checks only (about 1.5 s per decision is too slow for training).

**Comparisons.** Planner + replanning; the stage 3 policy alone; the stage 3 policy with search but no further
training; expert iteration. All on the same task seeds and failure settings.

**Measures.** Expected makespan, success rate, time per decision, and the stage 3 generalisation splits.

**Pass condition.** Lower expected makespan than planner + replanning on stochastic tasks, or equal makespan at far
lower decision time. For new behaviours: an enabler is used in scenes that need it and is not used where it isn't
needed.

---

## Order of work and decision points

1. Stage 1: scene graph format, the minimal silo model and `feasible` from IK; regenerate env1–env5 and the
   generated tasks through it. Small, and everything else depends on it.
2. Stage 2: multi-valued encoding in CP-SAT, checked against the Boolean Z3 planner and DP. Asynchronous timing
   later; it doesn't block stage 3.
3. Stage 3 BC. **Decision point:** if it doesn't generalise to held-out combinations, stop and fix the
   representation or the network.
4. Stage 4 on the stochastic abstract simulator first. Move to geometric feasibility only after search beats
   planner + replanning there.
