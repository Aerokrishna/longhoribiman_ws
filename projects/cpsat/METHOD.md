# Bimanual silo planning with CP-SAT on a minimal model

This note describes the current planner in this directory: what goes in, what each stage produces, which script does
it, and how a symbolic plan becomes robot motion. It uses env4 (put a bar into a basket) as the running example.
Background and motivation: [plan_alphabi.md](../../literature/ideas/plan_alphabi.md), stages 1–2. The other two
classical baselines: [Z3](../z3_smt/METHOD.md) and the [Dijkstra oracle](../search_based/METHOD.md), both on the Boolean PDDL model.

## Summary

- The task is described by **6 state variables** (env4), not by Boolean atoms: where each object is, what each
  hand holds, where each hand is, and joint states.
- The robot can do **8 operators**, one per skill silo (two for σ3), written once for every scene. env4 has 28
  lifted actions, against 72 ground actions in the old PDDL model.
- **CP-SAT** finds the plan with the fewest joint steps, then the shortest duration, then the least energy, and
  proves each optimal when it can.
- The planner outputs **symbolic joint steps with arm roles**. Poses are computed only at execution, from the live
  MuJoCo scene.
- On 71 tasks it gives the same optimal plans as the previous Z3 planner wherever Z3 finishes, solves all 71
  (Z3: 59), and is 3× faster at the median.

## Pipeline

```
pddl/tasks/env4_basket_push.pddl
   │  ① parse + convert                          model.py: convert()
   ▼
Model: state variables + static data + goal
   │  ② enumerate lifted actions                 planner.py: actions()
   │  ③ build the CP-SAT model (horizon H)       planner.py: Encoding
   │  ④ solve: fewest steps → duration → energy  planner.py: plan()
   ▼
Plan: joint steps of Act(kind, arms, obj, target)         ← the planner's output
   │  ⑤ check                                    model.py: simulate(), check.py: pddl_check()
   │  ⑥ translate to PDDL action names           check.py: to_pddl()  (called by alphabi/exec/view_cpsat.py)
   │  ⑦ symbols → poses → skills → MuJoCo        sim/scripts/run_pddl_plan.py, projects/alphabi/exec/replan.py
   ▼
robot motion
```

---

## ① Input and conversion: `model.py` → `convert()`

**Input today.** The hand-written PDDL problem file. The scene graph of plan_alphabi (perception → objects, parts,
relations) is not built yet; `convert()` builds from the PDDL file the same content the graph would provide.

The model has three parts.

**(a) State: four kinds of variable, one per object or arm.**

| Variable | Meaning | env4 initial value | Values it can take |
|---|---|---|---|
| `loc(x)` | where the bar is | `xr` | `b-l b-r bm md xr basket hand` |
| `loc(basket)` | where the basket stands | `b-r` | `b-l b-r bm md xr` (pushed only) |
| `hold(left)`, `hold(right)` | what each hand grips | none | none, `x` |
| `ee(left)`, `ee(right)` | where each hand is | `home-l`, `home-r` | the nodes the arm reaches |
| `q(d)` | joint state of an articulated object | (no drawer in env4) | `open`, `closed` |

There is no Boolean per (predicate, arguments): no `at(x, b-l) = false`. Items inside a container have
`loc = basket`, so they move with it when it is pushed.

**(b) Static data** (does not change during the task):

```
nodes        home-l home-r xr b-l bm b-r md mid
reach        left:  b-l bm home-l md mid
             right: b-r bm home-r md mid xr                      ← from (reachable …)
places       b-l b-r bm md xr: surface, capacity 1
             basket: container, any number, reached where the basket stands
object kinds x: graspable item; basket: container, pushable, not graspable
handover     mid                push paths   b-l → bm, b-r → bm
```

Object kinds are physical properties, the same in every scene: graspable or not (heavy, container); two-handed
(a tray: one hand on it anchors that arm, it is in the air only while both hands hold it); articulated with an
optional return spring (a self-closing drawer); a container or tray that is optionally a deep bin (items cannot be
taken back out).

`reach`, push paths and handover points still come from the problem's hand-written facts. They enter the planner
only as data; plan_alphabi replaces them with `feasible(arm, silo, target)` computed by IK on the scene graph.

**(c) Goal:** `loc(x) = basket`.

## ② Lifted actions: `planner.py` → `actions()`

| Silo | Operator | Precondition | Effect |
|---|---|---|---|
| σ1 moveTo | `move(a, n)` | n reachable; hand not anchored to a body | `ee(a) ← n`; a held item comes along |
| σ1 (was σ8) | `joint(a, d, open/closed)` | `hold(a) = d` | `q(d) ←` open/closed; hand moves with the handle |
| σ3 grasp | `grasp(a, o)` | hand empty; hand at o's place (open drawer, tray down, not a deep bin) | `hold(a) ← o`; `loc(o) ← hand` for an item |
| σ3 release | `release(a, p)` | holds an item; hand at p; p has room | `loc(item) ← p` for any place: surface, tray, basket, drawer |
| σ3 let go | `letgo(a)` | holds a tray / drawer handle; tray not in the air | hand empty; a spring drawer closes |
| σ4 spatialSync | `carry(o, up/down)` | both hands hold o | `loc(o) ←` up/down; lift and lower are targets |
| σ5 handover | `handover(g, n)` | g holds an item, other hand empty, both at n | the other hand holds it |
| σ9 push | `push(a, o, to)` | hand empty, at o, push path to `to`, `to` free | `loc(o) ← to`, `ee(a) ← to` |

σ2 (two moves in one step) and σ6 (a hand gripping a body while the other acts) are labels of plans, not operators.
Actions carry no "from" argument, since the state already says where things are. env4 has **28** lifted actions:
11 moves, 2 grasps, 10 releases, 2 handovers, 3 pushes. The old PDDL grounding has 72, 50 of them moves.

## ③ The CP-SAT model: `planner.py` → `Encoding`

CP-SAT does not search state by state. It is given a timeline of fixed length H with unknowns in every cell and a set
of rules, and fills the whole timeline at once.

**Unknowns** (H starts at 24 and grows if no plan fits):

```
time:          0         1        2     …     H
loc(x)        [xr]      [?]      [?]          [?]      one integer variable per time point
loc(basket)   [b-r]     [?]      [?]          [?]
hold(left)    [none]    [?]      …
ee(right)     [home-r]  [?]      …
step:               0         1     …     H-1
grasp(right, x)    [?]       [?]                       one true/false per lifted action per step
z[t]: the goal holds from time t on
```

**Rules generated from the operators**, e.g. for `grasp(right, x)` at step t:

```
grasp(right,x)@t  →  hold(right)@t = none
                     loc(x)@t ≠ hand
                     if loc(x)@t = p then ee(right)@t = p's access node
                     hold(right)@t+1 = x,  loc(x)@t+1 = hand
```

**General rules, the same for every task:**

- **Frame.** A variable keeps its value unless an action at that step changes it: one equality per variable per
  step.
- **Arms.** At most one action per arm per step; handover and carry take both arms.
- **No clashes.** An object is changed by at most one action per step; no reaching into a place whose owner moves or
  changes in the same step (a basket being pushed, a drawer being closed).
- **Capacity.** At most one object on a surface or in a drawer.
- **Physical invariants.** An item is "in hand" exactly when one hand holds it; a two-handed object is in the air
  only while both hands hold it.
- **Goal.** `z[t]` → goal at t; after the goal holds, every step is idle.

env4 at H = 6: 437 CP-SAT variables, 1,671 constraints (including the equality literals CP-SAT creates). The
planner actually builds H = 24 (see ④): 1,643 variables, 6,477 constraints.

**Integer variables and their equality literals.** `loc(x)@t` is one integer variable whose value is an index into
its value list (`b-l b-r bm md xr basket hand` → 0..6). Rules talk about single values, e.g. "`loc(x)@t = xr`", so
the `Var` class creates, on first use, a Boolean `loc[x,t]=xr` tied to the integer by two constraints:

```
loc[x,t] == idx(xr)   if  loc[x,t]=xr
loc[x,t] != idx(xr)   if  not loc[x,t]=xr
```

Only the values some rule mentions get a literal. This is why the model stays small: in the Boolean PDDL model every
(predicate, arguments) pair is a variable at every time point, whether or not a rule needs it.

## ④ Solving: `planner.py` → `plan()`

In short: **yes, it is `Minimize(objective)` on the whole model, then one `Solve`**, but done three times, once per
cost, each time fixing the previous optimum. There are three costs, compared in this order:

| Cost | What it measures | CP-SAT expression |
|---|---|---|
| **steps** | number of joint steps before the goal holds | `sum over t of (1 - z[t])` |
| **duration** | lockstep time: each step lasts as long as its longest action | `sum over t of dur[t]` |
| **energy** | total effort: every action counts, also the second arm's | `sum over t, k of cost(k) * x[k,t]` |

### Action costs

From `model.py` (`COST`), in units of 0.5 s, the same numbers as the PDDL domain's `(increase (total-cost) …)`:

| `move` | `joint` | `grasp` | `release` | `letgo` | `carry` | `handover` | `push` | `insert` |
|---|---|---|---|---|---|---|---|---|
| 2 | 2 | 1 | 1 | 1 | 2 | 3 | 3 | 2 |

A step with `move(left, …)` (2) and `grasp(right, …)` (1) has duration max(2, 1) = 2 and energy 2 + 1 = 3.

### How "fewest steps" becomes something to minimise

Unlike the Z3 planner (which tries T = 0, 1, 2, … until one is SAT), CP-SAT gets **one model with a fixed number of
slots H = 24** and is allowed to finish early. The flag `z[t]` = "the goal holds from time t on" does this:

```
z[t] → goal holds at t                       (goal values of loc / q at time t)
z[t] → z[t+1]                                once reached, it stays reached
z[H] = 1                                     the goal must hold by the last slot
z[t] → no action runs in step t              steps after the goal are idle
steps = (1 - z[0]) + (1 - z[1]) + … + (1 - z[H-1])
```

If the goal first holds at time 4, then z[0..3] = 0 and z[4..24] = 1, so steps = 4. Minimising `steps` therefore
means "reach the goal as early as possible inside the 24 slots". The idle tail is cut off when the plan is decoded.

### How duration is linear

`dur[t]` is an integer variable with one constraint per action:

```
dur[t] ≥ cost(k)    if x[k,t]                for every action k
```

So `dur[t]` is at least the longest action that runs in step t. Nothing pushes it up further, so when duration is
minimised it settles at exactly that maximum, and at 0 for idle steps. That gives "max per step" without a
non-linear `max`.

### The solve sequence

```python
H = 24
while True:
    enc = Encoding(M, H)                  # build every variable and constraint for H slots
    enc.m.Minimize(enc.steps)             # 1. fewest steps
    status = solver.Solve(enc.m)
    if status is OPTIMAL or FEASIBLE: break
    if status is INFEASIBLE: H += 16      # no plan fits in H slots: rebuild a bigger model from scratch
    else: give up                         # time ran out before any plan

T = objective value                       # T* (proved minimal if status was OPTIMAL)
enc.m.Add(enc.steps == T)                 # fix it
enc.hint(previous solution)               # warm start: the plan just found is a valid starting point
enc.m.Minimize(enc.duration)              # 2. least duration among T-step plans
D = Solve(...)
enc.m.Add(enc.duration == D)              # fix it
enc.hint(previous solution)
enc.m.Minimize(enc.energy)                # 3. least energy among T-step, D-duration plans
E = Solve(...)
```

All three solves share one time budget (`budget`, default 120 s). `Add(... == value)` makes the model stricter, so
each later solve searches only among the plans that are already optimal for the earlier costs.

**Why three solves and not one weighted sum.** A single objective such as
`1000·steps + 10·duration + energy` would give the same order if the weights are big enough. The three-solve form
needs no weights, and it gives each cost its own status, which is what `stats["proved"]` reports
(e.g. steps proved optimal, duration only feasible).

### What the solver returns

| Status | Meaning | What `plan()` does |
|---|---|---|
| `OPTIMAL` | a plan was found **and** no better value exists (proved) | keep it, mark this cost as proved |
| `FEASIBLE` | a plan was found, but the time ran out before the proof | keep the best plan found, mark the cost as not proved |
| `INFEASIBLE` | no plan fits in H slots at all (proved) | rebuild with H + 16 (up to 72) |
| `UNKNOWN` | time ran out before any plan was found | stop, no plan |

### What happens inside `Solve`

Nothing here is written by us. It is OR-Tools CP-SAT:

1. **Presolve** simplifies the model: fixed variables, implied equalities, removing redundant constraints.
2. **Search** assigns values and **propagates** their consequences. For example, `grasp(right, x)@1` forces
   `ee(right)@1 = xr`, so a step-0 action must move the right arm to `xr`. When it reaches a contradiction it
   **learns a clause** explaining why and backjumps, as a SAT solver does. Integer constraints (sums, ≤, ≠) are
   explained to the SAT part through literals such as `loc[x,t]=xr`.
3. **Optimising.** Each time a plan is found with objective value v, the solver adds "objective < v" and keeps
   searching. In parallel it computes **lower bounds**, e.g. from a linear relaxation of the model.
4. **Proof.** When the lower bound meets the best value found, that value is optimal: `OPTIMAL`. For steps this is
   the same kind of proof as Z3's "UNSAT at T\* − 1", obtained inside one call.

With `workers = 1` (the default) a single search runs. With more workers CP-SAT runs a portfolio of different
strategies in parallel, sharing learned clauses and bounds.

### env4, a real run (`plan(M, verbose=True)`, 1 worker)

```
H=24: OPTIMAL                 (0.23 s)   steps = 4, proved     model: 1,643 variables, 6,477 constraints
duration 6 (OPTIMAL)          (0.27 s)
energy 6 (OPTIMAL)            (0.32 s)

0: move(right, xr)            cost 2
1: grasp(right, x)            cost 1
2: move(right, b-r)           cost 2
3: release(right, basket)     cost 1      → duration 2+1+2+1 = 6, energy 6 (one arm, so equal)
```

### Compared with the Z3 planner

| | Z3 (`z3_smt/smt_planner.py`) | CP-SAT (`cpsat/planner.py`) |
|---|---|---|
| Variables | one Boolean per atom per time | one integer per object / arm per time, plus literals on demand |
| Steps | grow T = 0, 1, 2, … until SAT; one yes/no check per T | one model of H = 24 slots, `Minimize(steps)` via `z[t]` |
| Horizon too short | add one layer to the same solver (incremental) | rebuild the whole model with H + 16 |
| Duration / energy | repeated "cost ≤ best − 1" bounds behind assumptions until UNSAT | native `Minimize`, after fixing the previous cost |
| Optimality proof | UNSAT at T\* − 1, then UNSAT of each tighter bound | status `OPTIMAL` (lower bound = best value) |

The objective order (steps, then duration, then energy) matches the Z3 planner's `steps` objective, so the two can
be compared directly.

## ⑤ Output of the planner

A `Result` with:

- `plan`: a list of joint steps, each with one or two `Act(kind, arms, obj, target)`;
- `stats`: T\*, whether each objective was proved optimal, model size, time.

env4:

```
0: σ1 move(right, xr)
1: σ3 grasp(right, x)
2: σ1 move(right, b-r)
3: σ3 release(right, basket)
steps 4, duration 6, energy 6, all proved optimal, 0.2 s
```

This is all the planner produces: **which silo, which arm, which object, which target, in which step**. No poses,
trajectories or timings.

Every plan is checked twice: `model.simulate` replays it in the minimal model (both orders of each step), and
`check.pddl_check` translates it to the old PDDL domain and validates it there with `joint.validate`.

## ⑥–⑦ From symbols to motion (execution only)

[alphabi/exec/view_cpsat.py](../alphabi/exec/view_cpsat.py) plans in the `cpsat` venv and executes in the `armos_ws` venv (OR-Tools needs NumPy ≥ 2, ROS pinocchio
needs NumPy 1.x).

**⑥ Translation.** `check.to_pddl` turns each `Act` into the old PDDL action, filling in "from" arguments from the
plan's state, e.g. `release(right, basket)` → `(release-into-container right x basket b-r)`. It exists only so the
plan can reuse the existing executor.

**⑦ Execution.**

1. **Symbol → scene object.** The map file `sim/envs/optimality_benchmark/env4_basket_push.map.json` (written by
   `sim/tools/pddl_map.py`):
   ```
   xr      → site "xr" at (0.38, -0.52, 0.95), kind surface
   b-l     → site "b-l" at (0.60, 0.33, 0.95), push_to bm
   x       → body "x", bar, half-size (0.02, 0.10, 0.02), long axis y
   basket  → body "basket", container, half-size (0.13, 0.13, 0.035)
   ```
2. **Object → pose, when the step starts.** `Grounding` in `sim/scripts/run_pddl_plan.py` reads the live MuJoCo
   state and computes: a grasp pose from the object's shape (top-down on a cube, side grasp on a bar), a hover pose
   15 cm above it, a drop pose above a container's rim, a push start behind an object, a pre-grasp 10 cm in front of
   a drawer handle.
3. **Action → skill sequence.** Fixed per action, e.g. a move goes to the hover pose; `grasp` = slow descent →
   close → back up; `release` = slow descent → open → back up; `pull-open` = a fixed-distance move along the
   drawer's opening direction. The building blocks are the silo controllers in `sim/skills/silos.py`.
4. **Check.** After each step `projects/alphabi/exec/state.py` reads the symbolic state back (finger contacts, container
   bounding boxes, region sites) and compares it with the plan's prediction.

```bash
~/.venvs/armos_ws/bin/python projects/alphabi/exec/view_cpsat.py env2 --viewer
~/.venvs/armos_ws/bin/python projects/alphabi/exec/view_cpsat.py env4 --viewer --hold 2
```

## Which script does what

| Step | What | Where |
|---|---|---|
| Input | Task and scene facts (hand-written) | `pddl/tasks/*.pddl` |
| ① | State variables, static data, object kinds, goal | [model.py](model.py) `convert()` |
| ② | Lifted actions | [planner.py](planner.py) `actions()` |
| ③ | CP-SAT variables and constraints over the timeline | [planner.py](planner.py) `Encoding` |
| ④ | Solve: steps → duration → energy | [planner.py](planner.py) `plan()` |
| ⑤ | Check the plan | [model.py](model.py) `simulate()`, [check.py](check.py) `pddl_check()` |
| ⑥ | Translate to PDDL action names | [check.py](check.py) `to_pddl()`, [alphabi/exec/view_cpsat.py](../alphabi/exec/view_cpsat.py) |
| ⑦a | Symbol → MuJoCo site / body | `sim/envs/optimality_benchmark/*.map.json` (`sim/tools/pddl_map.py`) |
| ⑦b | Object → pose; action → skill sequence | `sim/scripts/run_pddl_plan.py` (`Grounding`, `Executor`), `projects/alphabi/exec/replan.py` (`AlphaExecutor`) |
| ⑦c | Motion | `sim/skills/silos.py`, `sim/skills/robot.py` |
| ⑦d | Read the state back | `projects/alphabi/exec/state.py` `observe()` |
| — | Benchmark against Z3 | [alphabi/benchmark/bench.py](../alphabi/benchmark/bench.py) |

---

## Results

### Benchmark against the Z3 planner

71 tasks, 180 s budget per job (killed at 240 s), one CPU thread unless noted. Z3 is the previous planner
(Boolean atoms over the 16-operator PDDL domain). cp1k is CP-SAT with the same rules as the PDDL domain; cp8 is
CP-SAT with 8 workers. Full table: [alphabi/benchmark/out/summary.md](../alphabi/benchmark/out/summary.md).

| Task set | Z3 | CP-SAT (cp1k) | CP-SAT, 8 workers |
|---|---|---|---|
| env1–5 | 5/5, median 0.2 s | 5/5, median 0.6 s | 5/5, median 0.7 s |
| 18 generated tasks | 18/18, median 37 s | 18/18, median 5 s | 18/18, median 4 s |
| 30 new generated tasks | 27/30, median 17 s | 30/30, median 6 s | 30/30, median 3.6 s |
| rearrange, 2–10 items | 9/18 (fails from 6–7 items) | 18/18 | 18/18 |

- **Same answers:** on all 59 tasks both solve, CP-SAT gives the same optimal step count and duration as Z3.
- **Every plan checked:** no simulator errors, and every cp1k plan is also valid in the old PDDL model.
- **Speed:** 3.1× faster at the median, up to 31×. Kitchen tasks (7 items): 8–11 s against 46–168 s, and Z3 fails 3
  of 8.
- **Size per step**, kitchen: 13 state variables + 80 lifted actions, against 137 atoms + ~505 ground actions.
- **Limits:** on the 4 largest tasks (8–10 items, 32–38 steps) CP-SAT finds a plan but cannot prove the step count
  optimal within 180 s. On the 5 env tasks Z3 is slightly faster (CP-SAT pays ~0.5 s for the 24-step start horizon).

**Dropping the deep-bin rule** (the cp1 variant) shortens 11 basket / kitchen plans by one step: one arm drops an
item into the basket and the other takes it back out. Valid in the minimal model, not physical. The rule is kept as
an object property (`keep_retrievable=True`).

### Execution in MuJoCo

| Env | Plan | MuJoCo |
|---|---|---|
| env2 tray lift | 7 steps | success |
| env3 optimality | 12 steps | success |
| env4 basket push | 4 steps | success |
| env5 basket relay | 4 steps | success |
| env1 long horizon | 18 steps | fails at the drawer |

**env1.** The CP-SAT plan has the same actions as Z3's, in another order: the drawer is opened last, after the heavy
box is pushed. Arriving at the handle from that side, the fixed-distance `pull-open` opens the drawer only 0.134 of
0.18 m, and the cube is not detected inside. Both planners assume an action's outcome does not depend on what the
arm did before; this run shows it can. Z3's order happened to work.

---

## Limitations and next steps

1. **No scene graph yet.** The input is the PDDL problem file. `convert()` should read the plan_alphabi scene graph
   instead.
2. **Feasibility is hand-written.** `reach`, push paths and handover points come from the problem file, so one set
   of facts describes two geometries (env4 and env5 differ only in where `b-l` is). Next: `feasible` from IK on the
   scene.
3. **Execution goes through PDDL and hard-coded rules.** Hover, approach and drop poses are a case analysis in the
   executor. Next: each silo computes its approach from the object frame and part kind, with success checked on the
   state (pull until the drawer is open, not a fixed distance).
4. **No replanning with CP-SAT yet.** `view_cpsat.py` runs open-loop. Z3 + replanning exists in
   `projects/alphabi/exec/replan.py`; the BC policy runs closed loop (`alphabi/exec/policy_direct.py`, model steps straight to the skill silos); the same loop with CP-SAT (replan from the observed state, ~0.3–2 s) is next.
5. **Lockstep.** Both arms start and end each step together. Asynchronous timing (interval variables) is the next
   extension of the same CP-SAT model.
6. **Large tasks.** Warm-start from a fast greedy plan or use large-neighbourhood search to prove optimality within
   the budget.

## Reproduce

```bash
source ~/.venvs/cpsat/bin/activate
python projects/alphabi/benchmark/bench.py make && python projects/alphabi/benchmark/bench.py run --budget 180 -j 4
python projects/alphabi/benchmark/bench.py report
~/.venvs/armos_ws/bin/python projects/alphabi/exec/view_cpsat.py env4 --viewer
```
