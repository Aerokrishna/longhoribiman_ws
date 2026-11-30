# Phase 1 — Are the skill silos enough?

**Question.** Can every task in the two bimanual benchmarks we use (RoboEval and PerAct²) be solved by composing a
small, fixed set of skill silos, without adding a task-specific skill? If yes, phase 2 builds on that set: a
high-level policy that chooses the skills, their order, arm roles and parallelism, and several controllers per silo.

**Answer: yes, for the 18 tasks in scope.** Every task was written as a hand-coded recipe built only from the
silos. The recipes succeed in **89 of 90 runs** (5 runs per task). The one failure is a wrong *arm-role choice*, not
a missing skill. Two silos were added during phase 1: σ8 (motion in the TCP frame, about a pivot) for hinges, valves
and flaps, and σ9 (push) for non-prehensile pushing. σ6 (hold) and σ7 (insert) were never needed as explicit steps.

The caveats are listed under [Limits of this result](#limits-of-this-result). The most important: the recipes are
hand-coded on privileged simulator state, each silo has one deterministic controller, several benchmark objects were
changed so a Panda can handle them, and 6 of the 11 PerAct² tasks run from a fixed initial state.

Code: [sim/](sim/) (scenes, skills, recipes; see [sim/README.md](sim/README.md)). Formulation:
[problem_statement.tex](problem_statement.tex). Day-by-day log: [memory/](memory/).

---

## 1. Setup

| | RoboEval | PerAct² (bimanual RLBench fork) |
|---|---|---|
| Source | [Robo-Eval/RoboEval](https://github.com/Robo-Eval/RoboEval), native MuJoCo | [markusgrotz/RLBench](https://github.com/markusgrotz/RLBench) CoppeliaSim scenes, converted to MJCF |
| Robot | armos dual Franka Panda, RoboEval layout | armos dual Panda, RLBench layout (bases on the table, facing each other) |
| Initial states | 100 sampled states per variant from RoboEval's own randomisation; the recipes use the hardest variant (`…PositionAndOrientation`) | RLBench variation 0; listed objects jittered ±2 cm / ±10° per run (some tasks have none, see the tables) |
| Success check | RoboEval's `_success` conditions | RLBench's success conditions; its proximity-sensor volumes were not exported, so they are approximated (see §5) |

Simulation: MuJoCo 3.10, 2 ms step. Both arms run armos Cartesian impedance control (stiffness 2000 N/m and
100 N·m/rad, damping 90 / 6). Object state comes straight from the simulator (no perception).

---

## 2. Skill silos and their inputs

Poses are TCP poses in the world frame (the TCP is the finger-pad centre; z = approach, y = finger-closing axis).
A goal can be a fixed pose or a function that reads the world state when the skill starts.

| Silo | Class | Arms | Required inputs | Optional inputs (default) | Ends when |
|---|---|---|---|---|---|
| σ1 moveTo | `MoveTo` | L / R | arm; goal pose, or joint angles `q` with `space="joint"` | `lin_vel` 0.2 m/s, `ang_vel` 0.8 rad/s, `joint_vel` 0.6 rad/s | path finished + 0.3 s settle |
| σ2 syncMoveTo | `SyncMoveTo` | LR | left goal pose, right goal pose | `lin_vel`, `ang_vel` | both arms arrive together (shared phase) + 0.3 s |
| σ3 grasp / release | `Grasp`, `Close`, `Open` | L / R | arm; value (0 closed, 1 open) | `seconds` (close 0.8, open 0.6); the command ramps over the first half | time elapsed |
| σ4 spatialSync | `SpatialSync` | LR | object motion: `delta` = (dp, drot) in the world frame, or an absolute `goal` pose | `tol` 5 mm / 0.02 rad | virtual object at the goal and at rest (20 s timeout) |
| σ5 handover | `Handover` | LR | giver, receiver, handover point, receiver's grasp pose | `approach` 0.10 m | fixed sub-sequence done: carry (σ1), receiver approaches and grasps (σ1, σ1, σ3), giver opens (σ3) and backs off (σ8) |
| σ6 hold | `Hold` | L / R | arm | `seconds` 0, `press` 0 m (into a surface along the approach axis) | time elapsed; the arm keeps holding |
| σ7 insert | `Insert` | L / R | arm, depth | `vel` 0.02 m/s | moved `depth` along the approach axis |
| σ8 tcpMove | `TcpMove`, `HingeTurn` | L / R | arm; translation `dp` and/or rotation `drot` in the TCP frame (`HingeTurn`: joint name + angle) | pivot in the TCP frame or the world, `lin_vel` 0.1, `ang_vel` 0.5 | motion finished + 0.3 s |
| σ9 push | `Push` | L / R / both | arm(s), world direction, maximum distance | stop condition on the object (`until`), `lin_vel` 0.06 m/s | `until` holds, or the full distance is covered |

**What each silo assumes** (unchecked preconditions):

| Silo | Assumes | Does not do |
|---|---|---|
| σ1, σ2 | goal reachable; straight-line path free of the table, objects and the other arm | collision avoidance, reachability check, arrival check |
| σ3 | hand already at the grasp pose; object under 8 cm wide; 100 N grip is enough | choose a grasp (the recipe gives the pose); check that the object is held |
| σ4 | both hands rigidly hold the same object; no slip | force control (no squeeze or push wrench) |
| σ5 | giver holds the object; the point is reachable by both arms | check that the receiver holds the object before the giver opens |
| σ6 | — | in practice implicit: an arm no skill is driving holds its last pose |
| σ7 | peg already aligned along the approach axis | compliant search; no task used it |
| σ8 | hinge or valve axis and pivot known (from the simulator model); rigid grasp | adapt to joint resistance |
| σ9 | hand(s) already at the contact side; pushing force comes from the impedance lag | watch the object's rotation or drift |

---

## 3. How the recipes are built: `Sequence`, `Parallel` and implicit holds

A recipe is a tree of silo instances built with three operators (not silos):

* **`Sequence(a, b, …)`**: run skills one after another. Every recipe is a `Sequence` at the top.
* **`Parallel(a, b)`**: run one skill per arm at the same time, finishing when both are done. Each branch can itself be
  a `Sequence`, so two arms can run independent chains concurrently.
* **`Guarded(skill, until)`**: stop a skill as soon as a world condition holds (σ9 is built on it).

Example (straighten_rope): each arm carries its own end of the rope, at the same time.

```python
Parallel(
    Sequence(pick("right", head), lift("right", 0.05), MoveTo("right", above_head_target), MoveTo("right", head_target)),
    Sequence(pick("left",  tail), lift("left",  0.05), MoveTo("left",  above_tail_target), MoveTo("left",  tail_target)),
)
```

Helpers such as `pick` (σ1 pre-grasp, σ1 in, σ3 close, σ1 lift), `release` (σ3 open, σ8 back off), `place`, `park`
(σ1 out of the other arm's way) and `HingeTurn` (σ8 about a joint axis) are just fixed compositions of silos.

**Concurrency in practice.** Three kinds of bimanual coordination appear:

1. **Joint LR silos** (σ2, σ4, σ5, σ9 "both"): one skill drives both arms, e.g. lift_pot = σ2 to the handles, σ3 ∥ σ3,
   σ4 lift.
2. **`Parallel` chains**: different single-arm skills at once (stack_two_blocks, rotate_valve, pack_box,
   straighten_rope). Elsewhere `Parallel` only opens or closes both grippers together.
3. **Implicit hold**: one arm keeps a pose while the other works, for example holding a drawer open
   (put_item_in_drawer_right) or a dustpan in place (sweep_to_dustpan). This is written as a plain `Sequence`: the
   holding arm is simply not driven. The formulation needs it as an explicit (σ6 ∥ σ…) step (§7).

| Task | Silo instances used | Total | `Parallel` blocks (branch contents) |
|---|---|---:|---|
| lift_pot | σ2×2 σ3×2 σ4×1 | 5 | σ3 ∥ σ3 |
| lift_tray | σ2×2 σ3×2 σ4×1 | 5 | σ3 ∥ σ3 |
| drag_over_and_lift_tray | σ1×3 σ2×2 σ3×4 σ4×1 σ8×1 | 11 | σ3 ∥ σ3 |
| cube_handover | σ1×3 σ3×1 σ5×1 | 5 | — |
| stack_two_blocks | σ1×11 σ3×4 σ8×2 | 17 | σ1+σ3 ∥ σ1+σ3 |
| rotate_valve | σ1×4 σ3×4 σ8×4 | 12 | σ1+σ3+σ8 ∥ σ1+σ3+σ8 |
| pack_box | σ1×4 σ3×2 σ8×2 | 8 | σ1+σ3+σ8 ∥ σ1+σ3+σ8 |
| bimanual_push_box | σ2×2 σ3×2 σ9×1 | 5 | σ3 ∥ σ3 |
| bimanual_dual_push_buttons | σ2×2 σ3×2 | 4 | σ3 ∥ σ3 |
| bimanual_put_bottle_in_fridge | σ1×8 σ3×5 σ8×3 | 16 | — |
| bimanual_handover_item | σ1×3 σ3×1 σ5×1 | 5 | — |
| bimanual_straighten_rope | σ1×10 σ3×2 | 12 | σ1+σ3 ∥ σ1+σ3 |
| bimanual_sweep_to_dustpan | σ1×9 σ3×4 σ9×1 | 14 | σ3 ∥ σ3 (plus an implicit hold of the dustpan) |
| bimanual_take_tray_out_of_oven | σ1×9 σ3×6 σ8×4 | 19 | — |
| coordinated_close_jar | σ1×11 σ3×6 σ8×3 | 20 | σ3 ∥ σ3 (plus an implicit hold of the jar) |
| coordinated_put_item_in_drawer_right | σ1×8 σ3×4 σ8×2 | 14 | — (implicit hold of the drawer) |
| coordinated_take_shoes_out_of_box | σ1×14 σ3×7 σ8×4 | 25 | — |
| bimanual_set_the_table | σ1×27 σ3×10 σ8×9 | 46 | — |

σ8 counts include the back-off after every release. Silo usage across all 18 recipes: σ3 in all 18, σ1 in 14,
σ8 in 10, σ2 in 5, σ4 in 3, σ5 in 2, σ9 in 2; σ6 and σ7 in none explicitly.

---

## 4. Results (5 runs per task, current simulator)

### RoboEval — 34 / 35

| Task | What the robot does | Randomised start | Result |
|---|---|---|---|
| lift_pot | grasp both handles, lift the pot | yes (sampled) | 5/5 |
| lift_tray | pinch both ends of the tray, lift | yes | 5/5 ¹ |
| drag_over_and_lift_tray | drag the tray over the gap between counters, then lift it with both arms | yes | 5/5 ¹ |
| cube_handover | pick the rod, hand it to the other arm | yes | **4/5** |
| stack_two_blocks | each arm picks a block; stack one on the other | yes | 5/5 |
| rotate_valve | each arm turns its valve | yes | 5/5 |
| pack_box | both arms swing the box flaps shut | yes | 5/5 |

¹ The tray's mass is set to 1.5 kg.

### PerAct² — 55 / 55

| Task | What the robot does | Randomised start | Result |
|---|---|---|---|
| bimanual_push_box | push a box onto a target with both hands (σ9) | yes | 5/5 ² |
| bimanual_dual_push_buttons | press two buttons together | no | 5/5 |
| bimanual_put_bottle_in_fridge | right opens the top door; left puts the bottle on the shelf | yes (bottle) | 5/5 |
| bimanual_handover_item | pick an item, hand it over | no | 5/5 |
| bimanual_straighten_rope | each arm carries one rope end to its target | no | 5/5 ² |
| bimanual_sweep_to_dustpan | right holds the dustpan; left sweeps the dirt in with the broom (σ9 with a tool) | no | 5/5 ² |
| bimanual_take_tray_out_of_oven | right opens the oven door; left pulls the tray out and puts it down | no | 5/5 |
| coordinated_close_jar | left holds the jar; right puts the lid on and twists it | yes (jar, lid) | 5/5 ² |
| coordinated_put_item_in_drawer_right | right opens the drawer and holds it; left puts the item in | yes (item) | 5/5 |
| coordinated_take_shoes_out_of_box | left opens the lid; each arm takes a shoe out | no | 5/5 |
| bimanual_set_the_table | plate, fork, knife, spoon and glass to their spots, split between the arms | yes (glass only) | 5/5 ² |

² The scene or object was changed (§5).

**Total: 89 / 90 runs.** For a task with no randomised start, its 5 runs are effectively one run.

---

## 5. Changes to the benchmarks

These changes make the tasks feasible for a simulated Panda with impedance control. They change the task, so they
are listed explicitly. The PerAct² ones are reproducible from `TWEAKS` in
[sim/tools/import_peract2.py](sim/tools/import_peract2.py).

| Task | Change | Why |
|---|---|---|
| lift_tray, drag_over_and_lift_tray | tray 1.5 kg | RoboEval derives the tray's mass from its mesh volume (34 kg / 24 kg), beyond two Pandas |
| bimanual_push_box | box 50 kg → 2 kg | 50 kg needs ~490 N; the impedance arms cannot push it |
| bimanual_straighten_rope | rope 1 cm → 2.4 cm thick | too thin to pinch reliably |
| coordinated_close_jar | one jar instead of two; the jar is a free body; jar and lid at 75% scale; lid 1 kg → 0.1 kg | the jar (9.1 cm) is wider than the Panda hand opens (8 cm) |
| bimanual_sweep_to_dustpan | the dustpan is a free body with simple collision shapes (floor, walls, handle) | RLBench's dustpan is static with no collision, so it cannot be held |
| bimanual_set_the_table | plate 0.3 kg, cutlery 0.04 kg, glass 0.25 kg (RLBench: 1 g, 1 g, 1.75 kg) | RLBench attaches grasped objects kinematically; 1 g objects bounce out of a physical gripper |
| all PerAct² | RLBench's room removed, floor and sky added; hinged and sliding parts do not collide with their housing | the parts sit flush in their housing, and the contact locked drawers and doors |
| all | σ3 ramps the gripper (~0.1 m/s); gripper damping lowered | a slamming, over-damped gripper chattered and knocked light objects away |

**Success-check approximations (PerAct²).** RLBench's proximity sensors were not exported:

* set_the_table: the sensor point must lie inside the object's footprint, with the object on the table.
* take_shoes_out_of_box: each shoe within 10 cm of the shared sensor.
* Other sensor checks: object centre within a few cm of the sensor point.
* "Nothing grasped" = neither hand holds the object with both fingers.

**Scope.** Removed by decision: RoboEval pick_single_book_from_table and stack_single_book_shelf; PerAct²
bimanual_lift_ball, bimanual_pick_plate, bimanual_put_item_in_drawer, bimanual_handover_item_easy, bimanual_lift_tray,
bimanual_pick_laptop, coordinated_lift_stick and handover_item_medium. Four single-arm PerAct² tasks
(left/right_open_drawer, unimanual_push_single_button_left/right) have scenes but no recipe, because they test no
bimanual coordination.

---

## 6. Failures

### Remaining failure

| Task | Run | What happened | Cause |
|---|---|---|---|
| cube_handover | sample #2 | the rod spawns on the left side of the table (y = +0.13); the recipe always picks it with the right arm; the right gripper closes on nothing, and nothing is handed over | **fixed arm-role assignment.** The skills are right, but the arm choice is wrong for this placement. Picking with the arm on the rod's side would fix it. That choice is exactly what the high-level policy has to make. |

### Failures found and fixed during phase 1

None of these needed a new skill. They fall into five groups, which are useful input for phase 2:

| Kind | Examples | What it means |
|---|---|---|
| Simulator / model bugs | drawers locked by flush contact with the cabinet; gripper chatter on light objects | fixed in the importer and the robot model |
| Object properties outside the robot's ability | 50 kg box, 9.1 cm jar, 1 g plate and cutlery, 1 cm rope, a dustpan with no collision | changed (§5); a real system needs feasibility preconditions (force, size, mass) |
| Wrong geometric assumptions in a recipe | fridge standing at 45° (the recipe assumed it faced −y, so it never opened the door); handle grasped 1 cm behind the bar; cutlery grasped at its bounding-box centre instead of its handle | grasp and target poses must come from object-relative frames (RLBench's waypoints worked well); σ3 does not choose grasps |
| No collision avoidance | hand knocking the dustpan's pole; arms colliding at a shared hand-over spot; hand pressing a knife through the table | fixed with via points, `park()` moves and height limits; a planner needs reachability and collision preconditions |
| Missing step | the oven recipe never opened the door | the recipe was incomplete, not the silo set |

---

## 7. Limits of this result

* **Hand-coded recipes on privileged state.** Every grasp pose, target and arm assignment was chosen by hand, using
  exact object poses, joint axes and RLBench's waypoints from the simulator. Phase 1 shows the silo set is
  *expressive* enough; it does not show that a policy can find these recipes.
* **One controller per silo.** Each silo has a single deterministic controller. The controller-library layer of the
  formulation is untested.
* **Little randomisation on PerAct².** 6 of its 11 tasks have no randomised start. RoboEval uses its own sampled
  initial states.
* **Modified tasks.** See §5.
* **Formulation gaps found** (to fix before phase 2):
  1. A recipe in `problem_statement.tex` is a flat sequence of (σ, arm ∈ {L, R, LR}, θ). It cannot express two arms
     doing different skills at once (the `Parallel` chains), or the implicit hold. Proposal: per-arm pairs per step,
     (σ_L, θ_L) ∥ (σ_R, θ_R), with idle / σ6 allowed and LR silos taking both slots.
  2. σ8 and σ9 are not yet in the write-up's silo table.
  3. σ3 is described as "sample a suitable grasp", but grasp choice currently lives in the recipe. Either σ3 gets a
     grasp sampler, or the grasp pose becomes part of θ, which the policy must produce.
  4. σ6 should be an explicit step, since several tasks depend on it.
  5. Preconditions need **reachability**, **collision-free paths**, and **feasibility** (object size versus hand
     opening, force budget).

## 8. Next (phase 2)

1. Fix the formulation gaps above.
2. High-level policy Π_H(recipe | s, g): choose silos, order, arm roles (cube_handover shows why) and parallel versus
   sequential, over σ1–σ9.
3. Several controllers per silo (e.g. stiff versus compliant σ4, σ8 with force feedback, a σ3 grasp sampler), plus the
   probabilistic controller selection.
4. More randomisation of the PerAct² initial states, so success rates are meaningful.

*Scores measured on 2026-10-26 with the current code in [sim/](sim/); reproduce any of them with
`python sim/scripts/run_tasks.py <task> -n 5`.*
