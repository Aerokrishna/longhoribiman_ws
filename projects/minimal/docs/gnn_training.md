# GNN training in `projects/minimal`

How the policy-value GNN is trained: what problem it solves, what the data looks like, what goes in, what comes
out, and the loss. Code: [task.py](../task.py), [rules.py](../rules.py), [cpsat.py](../cpsat.py), [data.py](../data.py),
[graph.py](../graph.py), [net.py](../net.py), [train.py](../train.py).

---

## 1. What we are trying to learn

### The bimanual problem

Two arms (`left`, `right`) work on a tabletop scene. The scene has:

- **objects**: 1-arm items (pick up with one hand), 2-arm objects (need both hands: carry), pushable objects
  (too heavy to lift, can be slid along a push path), and fixed objects (never move, e.g. a cabinet or an assembly
  base);
- **regions**: places an object can be, such as table spots, a drawer interior, an assembly slot, a stacking top,
  or a mid-air handover point;
- **grasp points** on objects: a plain handle, or an articulated joint (prismatic drawer, revolute door, screw
  lid) with a closed and an open pose.

Each arm reaches only part of the scene: some regions only the left arm reaches, some only the right, and some
both. Tasks mix three categories: **rearrangement** (move items, push heavy things, hand over), **articulated**
(open a drawer or jar, put something in, close it), and **assembly** (insert parts into slots in order).

A task is a start state and a goal (`object → region`, `articulated grasp point → pose`). A solution is a sequence
of **joint steps**. In each step, each arm does at most one primitive action, from 10 kinds of action (the "skill
silos"):

| action | arms | meaning |
|---|---|---|
| `move(a, n)` | 1 | move hand to a region / grasp point |
| `grasp(a, x)` | 1 | grasp an item, or a grasp point |
| `release(a, r)` / `insert(a, r)` | 1 | put the held item into a region / slot |
| `turn(a, g, pose)` | 1 | open or close an articulated joint |
| `letgo(a)` | 1 | let go of a grasp point |
| `push(a, x, r)` | 1 | slide a heavy object along a push path |
| `carry(both, x, r)` | 2 | both hands carry a 2-arm object |
| `handover(giver, receiver, pt)` | 2 | pass an item hand to hand at an air point |
| `hold(a)` | 1 | do nothing but keep gripping (filled in automatically) |

Two single-arm actions can share a joint step only if they don't interfere (either order gives the same result,
see `rules.legal`). The objective is the **fewest joint steps** (makespan), with the fewest arm actions as the
tie-break. Doing things in parallel is what makes a plan short. That is the bimanual part: deciding what each hand
does and when the two hands work in parallel or cooperate (handover, carry, steadying a jar while the other hand
unscrews it).

### The learning problem

CP-SAT ([cpsat.py](../cpsat.py)) solves these tasks optimally but slowly (seconds to a minute per task, and it gets
worse with more objects). We want a **fast reactive policy**:

$$\pi_\theta(\text{joint step} \mid \text{state},\ \text{goal})$$

The policy looks at the current scene and picks the next joint step. A greedy rollout of it should reach the goal
in (close to) the optimal number of steps. It should also work on states the teacher's plan never visited, such as
after a disturbance, or while one arm is still executing (async). It also predicts the **cost-to-go** (how many
optimal steps remain), for search and for MCTS later.

This is **behaviour cloning of an optimal planner**. The input is the scene as a graph (so it generalises to any
number of objects). The output is a ranking over the legal joint steps.

**What the network does not see.** CP-SAT sees the whole task, including privileged facts marked `[P]` in
[task.py](../task.py): region roles, capacities, slot order, which objects fit where, push paths, and reach tables.
The GNN gets only what a perception system could give: types, the `loc / hold / at` relations, the goal, and three
flags computed by the rules (`accessible`, `empty`, `reach`). It has to infer the rest from the goal and from which
actions are legal.

---

## 2. The data

### 2.1 How it is made (`data.py`, no graph involved)

```
generator.build(family, seed) ─► Task T
        │
        ▼
cpsat.plan(T)  ─► one optimal plan  y_0, y_1, …, y_{T-1}        (skip the task if not proved optimal)
        │
        ▼  walk along the plan: s_0 = T.init, s_{t+1} = apply_step(s_t, y_t)
for each s_t:
    lockstep example:  labels = cpsat.first_steps(T.with_init(s_t))   every optimal first joint step (≤ 8)
                       ctg    = remaining optimal steps
    async example (30% of states whose step has a single-arm action):
         pick one arm b's action from y_t, apply it as "already running"  → s'
         re-plan from s' with arm b forced idle in step 1 (idle0=b)
         labels = the free arm's best single actions (or wait),  ctg = that plan's length
        │
        ▼
data/train.jsonl   (one JSON line per task)
```

The plan only decides **which states get labelled**. The labels are **every** optimal next step from that state,
not just the one the plan used. DAgger ([dagger.py](../dagger.py)) adds more states: it rolls out the current
policy, sometimes perturbs the scene, and labels the states it reaches in the same way (`data/dagger{1,2}.jsonl`).

### 2.2 What a record looks like

A real task from `data/train.jsonl`, `q-rs-372` (rearrangement + assembly, 5 optimal steps):

- `p1`: a 1-arm peg on `l1` (only the **left** arm reaches `l1`), goal: slot `a1-s1` of the fixed base `a1`
- `h1`: a heavy, pushable box on `l3`, goal: `m2` (push path `l3 → m2`, left arm)
- `mid`: an air point both arms reach (for handovers)

The task part (abridged):

```json
{"task": "q-rs-372", "categories": ["assembly", "rearrangement"], "T": 5, "A": 8,
 "task_json": {
   "objects": {"h1": [false, false, true], "a1": [false, false, false], "p1": [true, false, false]},
   "regions": {"l1": {"owner": null, "role": "surface"}, "a1-s1": {"owner": "a1", "role": "slot", "accepts": ["p1"]},
               "mid": {"role": "air"}, "...": "..."},
   "reach": {"left": ["a1-s1","l1","l2","l3","m1","m2","mid"], "right": ["a1-s1","m1","m2","mid","r1","r2","r3"]},
   "push_paths": [["l3","m2"], ["m2","l3"]],
   "init": {"at": {"left": null, "right": null}, "hold": {"left": null, "right": null}, "loc": {"h1": "l3", "p1": "l1"}},
   "goal": {"h1": "m2", "p1": "a1-s1"}},
 "examples": [ ... ]}
```

(`objects` flags are `[one_arm, two_arm, pushable]`; all false means fixed.)

Its examples, one per line:

| t | free | state (short) | labels Y* | ctg |
|---|---|---|---|---|
| 0 | – | hands nowhere, peg on l1 | `{move(L,l1)}` | 5 |
| 0 | right | L already moving to l1 | `{}` (right waits) | 5 |
| 1 | – | L at l1 | `{grasp(L,p1)}` | 4 |
| 1 | right | L already grasped p1 | `{hold(L)}` (right waits, left keeps gripping) | 4 |
| 2 | – | L holds p1 | `{handover(L→R, mid)}` | 3 |
| 3 | – | R holds p1, both at mid | `{move(L,l3), move(R,a1-s1)}` | 2 |
| 4 | – | L at l3, R at slot | `{insert(R,a1-s1), push(L,h1,m2)}` | 1 |

This is the bimanual reasoning we want the network to pick up. The left arm could insert the peg itself, but it
also has to push the box. Handing the peg to the right arm lets both finish in parallel: 5 steps instead of 6.

Raw JSON of one example:

```json
{"t": 3, "free": null, "complete": true, "ctg": 2,
 "state":  {"at": {"left": "mid", "right": "mid"}, "hold": {"left": null, "right": "p1"}, "loc": {"h1": "l3", "p1": null}},
 "labels": [[["move", ["left"], null, "l3"], ["move", ["right"], null, "a1-s1"]]]}
```

Each label is a joint step, i.e. a list of `[kind, arms, obj, target]` actions. `complete` says whether the teacher
proved that this is *all* the optimal first steps (it can stop at k = 8 or at the time budget).

**Several correct answers.** Many states have more than one optimal next step. From `q-a-774` (articulated, t = 0),
four labels:

```
{move(L, c1-j), move(R, r3)}     {move(R, c1-j)}     {move(L, c1-in), move(R, c1-j)}     {move(L, c1-j)}
```

### 2.3 Size

| | tasks | examples | async | labels / example |
|---|---|---|---|---|
| `train.jsonl` | 5,969 | 90,491 | 18,727 | 1.40 on average |
| `val.jsonl` | 600 | 8,925 | 1,831 | |

Tasks have at most 5 movable objects in train/val. Optimal plans are 12 steps on average (30 at most). Graphs
have 7 to 31 nodes (median 18). States have 35 legal joint steps at the median, 49 on average, and up to about 255.
Test splits (`more`, `combo`, `newtype`, `nested`, `unlock`) are larger or of unseen types and are only used for
rollouts.

---

## 3. From a record to a training example (`train.py: _featurize_task`)

```python
T, s  = task_from_json(...), state_from_json(ex["state"])
cands = R.legal(T, s)            if ex["free"] is None     # all legal joint steps
        R.legal_one(T, s, free)  otherwise                 # the free arm's actions + wait
labels = {step_from_json(v) for v in ex["labels"]}
mask   = [y in labels for y in cands]                      # which candidates are correct
x, edges, slots = GR.featurize(GR.Static(T), s, cands)
```

Think of it as a multiple-choice question. The rules write the options (`cands`). The answer key comes by name from
the teacher (`labels`). `mask` marks which options are right. The answer key is stored by name, not as an index,
because the set of options is different for every state. Storing it by name also means the graph encoding can
change without re-running CP-SAT. The training log checks that every label is among the candidates:
`0 labels not among the candidates`.

At test time the same `R.legal` + `GR.featurize` build the input ([train.py: act](../train.py#L118)), so training and
deployment see the same kind of input.

---

## 4. Input of the GNN

One example = **a scene graph** + **a list of candidate joint steps**.

### 4.1 Nodes ([graph.py](../graph.py))

One node per arm (2), object, region and grasp point. `q-rs-372` has 15:
`left, right, h1, a1, p1, mid, m1, l1, l2, r1, r2, r3, l3, m2, a1-s1`.

Node features `x ∈ R^{N×16}`:

| columns | meaning | static? |
|---|---|---|
| 0–4 | type: arm, object, region, grasp point, container object (owns regions) | static |
| 5–6 | arm side: left, right | static |
| 7–9 | object kind: 1-arm, 2-arm, pushable (all 0 = fixed) | static |
| 10–11 | region flags: **accessible**, **empty** | change with the state |
| 12–15 | grasp-point joint: prismatic, revolute, screw, none | static |

### 4.2 Edges: 6 relations, each with a reverse edge (12 edge types)

| relation | from → to | changes with state |
|---|---|---|
| `loc` | object → region it stands in; articulated grasp point → its current pose | yes |
| `hold` | arm → object / grasp point it grips | yes |
| `at` | arm → region / grasp point the hand is at | yes |
| `reach` | arm → every node it can reach **now** | yes |
| `part` | region / grasp point → the object it belongs to | no |
| `goal` | object / grasp point → goal region / pose, **only while not yet met** | yes |

The goal is part of the graph, so the same network handles every goal. The unmet goal edges shrink as the task
progresses, which is a cheap progress signal.

Example: state `t = 0` of `q-rs-372` has `loc: 2, hold: 0, at: 0, reach: 14, part: 1, goal: 2` edges (and as many
reversed).

### 4.3 Candidate joint steps: two slots each

Each candidate becomes a `(2, 4)` integer array, one row for the left arm and one for the right:

```
row = (kind, arm node, object node, target node)      -1 = none
kind ∈ {idle, move, grasp, release, insert, turn, letgo, carry, handover, receive, push, hold}
```

- An arm without an action is `idle`. One that grips something but does nothing is `hold`.
- A handover gives the giver `handover` and the receiver `receive`.
- For `release / insert / letgo / hold` the object column is filled with what the hand holds, so the slot always
  names the object involved.

From `q-rs-372`, `t = 0` (63 candidates; node indices: left = 0, right = 1, mid = 5, l1 = 7):

```
{move(L, l1)}                 [[1, 0, -1, 7], [0, 1, -1, -1]]     left: move to l1, right: idle
{move(R, mid)}                [[0, 0, -1, -1], [1, 1, -1, 5]]
{move(L, l1), move(R, mid)}   [[1, 0, -1, 7], [1, 1, -1, 5]]
```

Slots point at graph nodes, so a candidate is scored using the node embeddings of the things it involves.

In a batch, graphs are concatenated (node indices offset), and `cand_graph` / `node_graph` record which example
each candidate and node belongs to.

---

## 5. The network ([net.py](../net.py))

hidden size H = 128, 5 layers, 1.37 M parameters.

**Encoder (relational message passing).**

$$h^{0}_v = W_{in}\,x_v$$

$$m_v = \sum_{r=1}^{12} \frac{1}{|N_r(v)|}\sum_{u \in N_r(v)} W^{\ell}_r\, h^{\ell}_u \qquad
h^{\ell+1}_v = \text{LayerNorm}\big(h^{\ell}_v + \text{MLP}^{\ell}([h^{\ell}_v,\ m_v])\big)$$

Each relation type has its own weights (sum over relations, mean within a relation). Graph embedding: $g =
\text{mean}_v\, h^{5}_v$.

**Policy head (scores candidates).** For each candidate c and each arm slot k ∈ {L, R}:

$$e_{c,k} = E_{\text{kind}} + A\,h_{\text{arm}} + O\,h_{\text{obj}} + T\,h_{\text{target}} \qquad (\text{missing node} \to 0)$$

$$\text{score}_c = \text{MLP}\big([e_{c,L},\ e_{c,R},\ g]\big) \in \mathbb{R}$$

Seeing both slots together lets the network judge the pair: whether these two actions *together* are a good use
of the two arms.

**Value head.** $\hat v = \text{MLP}(g)$, predicting cost-to-go / 20.

---

## 6. Output

For each example:

- **scores** $\in \mathbb{R}^{C}$: one per candidate. The policy is a softmax over *only this state's
  candidates*:

  $$p_\theta(c \mid s) = \frac{\exp(\text{score}_c)}{\sum_{c' \in \text{cands}(s)} \exp(\text{score}_{c'})}$$

  Illegal steps are never candidates, so they never get any probability.
- **value** $\hat v \in \mathbb{R}$: predicted remaining optimal steps, divided by 20.

When acting: `argmax` over the scores, then apply that joint step ([train.py: act](../train.py#L118)). In async mode
the candidates are the free arm's actions plus wait.

---

## 7. Loss ([train.py: losses](../train.py#L105))

**Policy loss: multi-label NLL (log of the summed probability of the optimal set).** With $Y^*(s)$ the optimal
candidates (the `mask`):

$$\mathcal{L}_\pi(s) = -\log \sum_{c \in Y^*(s)} p_\theta(c \mid s)
= \underbrace{\text{logsumexp}_{c \in \text{cands}}\ \text{score}_c}_{\text{all options}}
\;-\; \underbrace{\text{logsumexp}_{c \in Y^*}\ \text{score}_c}_{\text{correct options}}$$

It is zero once all probability goes to the optimal steps, however it is split among them. The network is never
pushed to prefer one optimal step over another, which a one-hot cross-entropy on "the step the plan took" would
do. Implemented as `seg_lse(scores) − seg_lse(scores masked to labels)` per example.

**Value loss: squared error on the scaled cost-to-go.**

$$\mathcal{L}_v(s) = \big(\hat v(s) - c^*(s)/20\big)^2$$

**Total.**

$$\mathcal{L} = \text{mean}_{\text{batch}}\ \mathcal{L}_\pi \;+\; 0.5\cdot \text{mean}_{\text{batch}}\ \mathcal{L}_v$$

Optimiser: AdamW (lr 1e-3, weight decay 1e-4), OneCycle schedule, batch 64, gradient clip 1.0, 30 epochs by default.

---

## 8. What is measured

| metric | meaning |
|---|---|
| `val_acc` (`_lockstep`, `_async`) | the top-scored candidate is one of the optimal steps |
| `val_value_mae_steps` | cost-to-go error, in steps |
| rollouts: `success` | greedy policy on the rules reaches the goal within 2T + 10 steps |
| rollouts: `optimal` | it does so in exactly the optimal T steps |
| rollouts: `extra_steps` | (steps / T − 1) on successful tasks |

Rollouts run on the rules only (no simulator), on `val` and on the held-out splits (more objects, more modules,
unseen container types, nesting). They test whether imitation one step at a time adds up to good closed-loop
plans.
