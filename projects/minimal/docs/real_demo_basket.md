# First real-robot demo: basket push, fill and two-arm carry with taught poses (2026-11-30)

**Goal.** Show m3d4 choosing the plan for one task on the two real FR3s, before any perception. Every place the robot
goes is a **taught pose**: there is no camera. This is a level 0 of [real_robot.md](real_robot.md). It uses the same
package names and the same decision loop, but replaces the perception and the sim executor with a taught-pose
table.

**Update (same day): implemented the simplest way, as `ros/gnn_demo_ros`** (see its README):
- **The plan is computed offline.** It is m3d4's 11-step lockstep plan, in `config/plan_basket.yaml`, with no
  handover.
- **The `calibrate` node** teaches the 14 poses in each arm's own base frame, so no `T_left_right` is needed: each arm
  carries by its own taught delta.
- **The `skills` node** compiles the plan into lines and gripper commands, and streams `PoseStamped` targets on
  placeholder topics.
- **Tested** on fake arms.

§5 below is the closed-loop design, kept for later.

## 1. The task

- **Start.** The basket is at `bk-home` on the left, where only the left arm reaches. The apple is at `l1` (left). The
  orange is at `r1` and the lemon at `r2` (right).
- **Goal.** All three fruits in the basket, and the basket at `bk-right`.
- **Grasps.** All top-down.

What the task forces:
- The right arm cannot reach the basket at home, so the left arm must **push** it to `bk-mid`, where both arms reach
  it.
- Both arms put their fruits in, then grasp the two handles and **carry** it.
- A carry needs both arms to reach the target, so `bk-right` is right of centre but **still in the left arm's
  reach**.
- There is **no push path** from `bk-mid` to `bk-right`; otherwise pushing would beat the carry. Physically,
  `bk-right` can be a low stand or a mat with a raised edge.

In the model (`tests/demo_basket.py: basket_task`):
- The basket is `"2p"`: a two-arm, pushable container with interior `bk-in` (capacity 3) and grasp points `bk-gl` /
  `bk-gr`.
- Reach of what is on the basket depends on where it stands:
  - at `bk-home`: `bk-gl` and `bk-in` by the left arm only; `bk-gr` by nobody;
  - at `bk-mid` and `bk-right`: `bk-gl` by the left arm, `bk-gr` by the right arm, `bk-in` by both.
- `bk-home ↔ bk-mid` is a push path.

## 2. Abstract smoke test: does m3d4 find the optimal plan?

`MINIMAL_BLOCKED=1 ~/.venvs/armos_ws/bin/python projects/minimal/tests/demo_basket.py --seeds 50`

The test runs five variants of the scene:

| Variant | What changes |
|---|---|
| base | as in §1 |
| +mid | adds a handover point |
| +spares | adds free spots `l2`, `r3`, `m1` |
| +mid+spares | both of the above |
| cap=None | basket with unlimited capacity |

**Optimum (CP-SAT, proved):** 11 joint steps and 20 arm actions, in every variant.

**Lockstep:** m3d4 reaches the goal in **11 joint steps, the optimal count**, in every variant and with every
decoding (greedy, mask, search). It uses **21 arm actions instead of 20**. The extra one is a no-op hover,
`move(left, bk-mid)`, in step 8. It runs in parallel with the right arm's release, so in lockstep it costs no time.

The m3d4 plan for the base variant (identical under greedy, mask and search):

| # | left | right |
|---|---|---|
| 1 | move bk-home (above the push start) | move r2 (lemon) |
| 2 | push basket → bk-mid | grasp lemon |
| 3 | (idle) | move bk-in (its drop point) |
| 4 | move l1 (apple) | release |
| 5 | grasp apple | move r1 (orange) |
| 6 | move bk-in (its drop point) | grasp orange |
| 7 | release | move bk-in |
| 8 | move bk-mid (hover over the basket; the redundant action) | release |
| 9 | move bk-gl | move bk-gr |
| 10 | grasp bk-gl | grasp bk-gr |
| 11 | carry basket → bk-right (both arms) | |

Then, outside the model: both arms let go, back out and go home.

**Async** (as in `run_realtime`; completion order randomised over 50 runs; not a timing model): 50/50 succeed in
every variant, with 46-50 distinct decision sequences. But the single-arm decisions produce poor actions:
- **Push oscillation** in 40-60% of runs. Deciding alone, the left arm pushes the basket back to `bk-home` and then
  to `bk-mid` again.
- Occasional `letgo` and regrasp of a handle, and handovers back and forth at `mid` (with `--decide mask`).

The cause is the training data: in every training scene, a two-arm container stands on spots that both arms reach,
so a pushable two-arm container that starts on a one-arm spot is out of distribution. The learned fix is to add this
scene type (a 2p container whose home only one arm reaches) to a DAgger round; no rule is needed.
→ **The demo runs in lockstep.**

**Operator disturbances** (lockstep). A fruit is taken out of the basket after each step and put back on its start
spot. Results:
- m3d4 finishes in 17 of 17 cases, 16 of them in the optimal number of steps. The exception: the apple taken out after
  both arms already hold the handles, 8 steps vs 6.
- Before the carry, the recovery plans use no new pose; they only add `letgo` (no pose) and one hover over the
  basket.
- After the carry, the fruit goes back into the basket at `bk-right`, which is a different physical pose. This is why
  §3 teaches the basket's poses in the basket frame.

## 3. Poses to teach

All poses are recorded by hand-guiding: free-drive, then a key in the teach tool. Each is the measured TCP pose
(`fr3_hand_tcp`) in **that arm's base frame**, plus the joint configuration.

**Derived poses (not taught):**
- every pre-pose and hover: target + 15 cm in z (`HOVER`, as in the sim);
- the push end;
- the carry delta;
- any basket-attached pose at any spot.

| # | Arm | Pose | Used by | Notes |
|---|---|---|---|---|
| 1 | L | `home` | start / end | joint configuration |
| 2 | L | `apple@l1` | move l1, grasp | top-down, fingers around the fruit's centre |
| 3 | L | `push_start@bk-home` | move bk-home, push | fingers closed, 2-3 cm outside the basket's outer (+y) wall, at about 1/3 of the wall height, on the line through the basket's centre |
| 4 | L | `bk_gl@bk-home` | basket pose at home | top-down pinch on the left handle with the basket at home (this pose is not used for a grasp) |
| 5 | L | `bk_gl@bk-mid` | move/grasp bk-gl | |
| 6 | L | `bk_gl@bk-right` | carry target, check | the basket put at `bk-right` by hand |
| 7 | L | `drop_L` | move/release bk-in | above the basket's left end, fruit bottom about 2 cm above the rim (basket at `bk-mid`) |
| 8 | R | `home` | start / end | joint configuration |
| 9 | R | `orange@r1` | move r1, grasp | |
| 10 | R | `lemon@r2` | move r2, grasp | |
| 11 | R | `bk_gr@bk-mid` | move/grasp bk-gr | |
| 12 | R | `bk_gr@bk-right` | carry target, check | |
| 13 | R | `drop_R1` | first release | above the basket's right end |
| 14 | R | `drop_R2` | second release | next to `drop_R1`, so the two fruits do not land on each other |
| 15 | both | 4 touch points | `T_left_right` | each arm touches the same 4 marked table points (Kabsch, residual < 3 mm; `measure_bases` of real_robot.md §3.1) |

**How the derived poses come out:**
- **Basket frame.** At each spot, the basket pose is the midpoint of the two handle grasps (expressed in the left base
  with `T_left_right`), with yaw along the line between them.
  - At `bk-home`, only the left handle is taught: the yaw is taken from `bk-mid`.
  - Drop and grasp poses are stored relative to the basket frame at `bk-mid`, and composed with the basket pose at the
    spot where it stands. So a disturbance after the carry (§2) needs no extra teaching.
- **Push.** Direction d = unit(basket_mid − basket_home). The end is push_start + (basket_mid − basket_home) + 1 cm,
  pushing into a stop (below), at 5 cm/s. Then up 15 cm and open.
- **Carry.** Lift 15 cm, translate by basket_right − basket_mid at that height, lower to 4 mm above the spot.
  - Both arms get the same world delta, on one clock (§5.3).
  - Check: `bk_gl@bk-right − bk_gl@bk-mid` must equal `bk_gr@bk-right − bk_gr@bk-mid` within about 5 mm; otherwise the
    bases are not where `T_left_right` says.
- **The redundant move in step 8** (`move(left, bk-mid)`, an empty hand to the basket's spot). In the sim this goes
  above the push start on the far side of the basket. Here it maps to the hover above `bk_gl` at `bk-mid`, so the
  next move only goes down.

**The props (they matter more than usual without a camera):**
- **A stop at `bk-mid`.** An L-shaped block, or two pegs, that the basket is pushed against. The push then ends at the
  taught pose, whatever the friction, and the basket is lifted over the stop in the carry. Without a stop, the
  push end is the largest open-loop error in the demo.
- **The basket.** Light (< 0.5 kg) and rigid, with two raised end handles or end walls that the Franka Hand can pinch
  top-down (≤ 3 cm thick). About 30-35 cm between the handles, so the two hands stay apart. Low walls (≤ 8 cm) and a
  smooth base for the push.
  - Steps 6-8 have both hands over the basket at once, one at each end. Orient the hands with their long axis along
    x (front-back), so they stay well apart in y.
- **Fruit.** A top-down pinch through the centre needs the fruit to be narrower than the 80 mm opening with margin, so
  use fruit of 5-6.5 cm (YCB plastic lemon, plum, peach, or a small apple).
- **Layout** (sim frame, bases at y = ±0.30 m; to be adapted to the cell):
  - `bk-home` at about (0.55, +0.55): about 1 m from the right base, so the right arm really cannot reach it.
  - `bk-mid` at (0.55, 0.00).
  - `bk-right` at about (0.55, −0.25): the left handle is then about 0.68 m from the left base.

## 4. Can the demo claim "m3d4 plans"? What it shows and what it does not

**What it shows.** m3d4 makes every decision on the real robot from the symbolic state, and finds the optimal step
count on a task that needs a push to enable a two-arm carry.

**What it does not show, without a camera:**
- **The state is the rules' prediction.** It is updated after each step. The only real observation is the gripper
  width, which catches a missed grasp: `hold` stays empty, and m3d4 then decides again, usually a retry.
- **Disturbances are typed by the operator**, for example `loc lemon r2` after taking the lemon out. m3d4 replans from
  that state (§2: 17 of 17 cases). This is the camera-free stand-in for E7's disturbances.

## 5. ROS 2 package in longhoribiman_ws, and the seam to armos

### 5.1 Layout (a subset of real_robot.md §2)

```
longhoribiman_ws/ros/
  m3d4_ros/ (ament_python)
    m3d4_ros/arms.py            ArmIO per arm: joint states, current pose, wrench in; pose/twist streaming to dls_ik;
                                franka_gripper move / grasp actions; stop_all()
    m3d4_ros/teach.py           CLI: walks through the table in §3 for a scene, records poses on a key, writes
                                config/taught/<scene>.yaml; the 4-point touch -> T_left_right
    m3d4_ros/taught_exec.py     TaughtExecutor: Act -> per-arm waypoint lists from the taught table (§5.2)
    m3d4_ros/orchestrator.py    node: lockstep loop (= exec/run_sim.run_env): m3d4 picks a joint step, TaughtExecutor
                                runs it, the state is updated by the rules plus the gripper check; terminal keys
    m3d4_ros/replay.py          tool: visit every taught pose (hover first), no objects, speed 0.3
    config/robots.yaml          namespaces left/right, speed factor, workspace boxes, gripper force, HOVER, push speed
    config/taught/basket_demo.yaml
    launch/demo.launch.py       orchestrator (the arms come from the armos launch, §5.4)
```

- **The task and the network.** The task comes from `projects/minimal/tests/demo_basket.py` (`basket_task`) and the
  network from `out/m3d4/model.pt`, imported through `LHB_ROOT`, as in real_robot.md.
- **The environment.** Run with `MINIMAL_BLOCKED=1` in `~/.venvs/armos_ws` (Humble, Python 3.10; torch and ortools
  are already there).
- **`m3d4_interfaces` waits until perception.** The demo publishes its decisions as `std_msgs/String` (JSON) on
  `/m3d4/decision` and needs no custom message.

### 5.2 TaughtExecutor: action → motion

| Act | Motion (per arm, from the taught table) |
|---|---|
| move(a, n), empty hand to an object | back out up to the hover height → over to the hover of `obj@spot` → slowly (8 cm/s) down to it |
| move(a, bk-gl / bk-gr) | the same, to the handle pose at the basket's current spot |
| move(a, bk-in), holding a fruit | → the hover of its drop pose → down to the drop pose |
| move(L, bk-home), empty hand | → the hover of `push_start` |
| move(a, bk-mid / bk-right), empty hand | → the hover of the arm's handle pose at that spot |
| grasp(a, fruit / handle) | `franka_gripper/grasp` (width 0, 20-40 N, eps 0.08); success if the measured width > 3 mm |
| release(a, bk-in) | `franka_gripper/move` to 0.08 m, then up to the hover |
| push(L, basket, bk-mid) | close → down to `push_start` → straight line to the push end at 5 cm/s → up 15 cm → open |
| carry(basket, bk-right) | §5.3 |
| letgo(a) | open, then up 15 cm (not in the plan; the epilogue does it) |

- **Lockstep.** Each joint step runs both arms' motions in parallel and waits until both are done, as `run_env` does.
- **Move then grasp.** A move ends at the grasp or drop pose, and the next act closes or opens the gripper there, as
  in the sim (`sim_exec.py` docstring).

### 5.3 How motions reach the arms (armos interface)

What armos provides today:
- **dls_ik.** One instance per arm in namespace `left` / `right`. Inputs: `dls_ik/target_pose` (PoseStamped) or
  `dls_ik/target_twist` (TwistStamped), with `frame_id` empty or `base`, **in that arm's base frame**. Output:
  `joint_velocity_controller/commands`.
  - It reads `franka_robot_state_broadcaster/measured_joint_states`.
  - Pose mode holds the last target. Twist mode stops after 0.2 s without a message. The C++ controller decays to zero
    after 0.5 s.
  - Defaults: 250 Hz, kp 2.0, `max_lin_vel` 0.1 m/s.
- **Gripper.** franka_gripper actions `<ns>/franka_gripper/move` and `.../grasp` (`franka_msgs`), called directly as
  in `demos/spiral_demo`.

How `ArmIO` uses them:
- **Waypoint following.** It interpolates each segment at 100 Hz (a trapezoidal profile at the configured speed) and
  publishes twist = v_ff + K·(p_ref − p_measured) to `dls_ik/target_twist`. This is rev. 4's velocity-mode choice: no
  lag behind the reference, and the arm stops 0.2 s after the stream stops.
  - Simpler first version: stream `target_pose` at the interpolated reference. The P-only lag at 5 cm/s is about
    2.5 cm, which is acceptable for a first replay test.
- **Measured pose.** From `franka_robot_state_broadcaster/current_pose`, or FK of the measured joints; already in the
  base frame.
- **Stopping.** `stop_all()` sends zero twists to both arms and cancels both gripper goals. It is called on Ctrl-C,
  the `s` key, stale states (> 0.1 s), a reflex or error on either arm, or a TCP leaving the workspace box.

**The carry: needs a decision.** Rev. 4 asks for armos' `BimanualSync` spatial mode *with* error correction, but:
- `armos_core/control/bimanual.py` still lists "the relative-pose correction and the internal (squeeze) force term"
  as **not included yet**;
- armos has **no bimanual ROS node** yet: `armos_control/bimanual.md` and `docs/thor_bimanual_plan.md` are designs
  only.

Two options:
- **(A) Implement the correction in armos first, then use it.** This is the rev. 4 decision. It is a separate armos
  work item and delays the demo.
- **(B) For this demo: a shared clock with no correction term.** The orchestrator computes one world reference for the
  basket (lift, translate, lower). Each tick it maps both grasp transforms (captured after both grippers close) to
  each arm's base frame through `T_left_right`, and streams both twists from the **same tick**.
  - Safety net: squeeze monitoring. Both arms' `external_wrench_in_base_frame` go into world; stop both if the
    internal force exceeds about 30 N.
  - Light basket, speed factor ≤ 0.5, pinch force about 20 N (some slip absorbs small errors).
  - This is in effect `BimanualSync` spatial mode without the missing term, so (B) can later be swapped for (A)
    without changing the orchestrator.
- **Recommendation: (B) for the first demo, (A) for E7.**

### 5.4 Work on the armos side (armos_ws, not here)

1. **Bringing up two arms.** `franka_custom_control/launch/cartesian_control.launch.py` takes the namespace only from
   the first entry of the robot config. A `dual_arm.launch.py` is needed (as in `docs/thor_bimanual_plan.md`):
   - two franka_ros2 instances in `left` / `right`, with `load_gripper:=true`, each with its own controller manager;
   - `joint_velocity_controller` active;
   - one `dls_ik` per namespace (dls_ik has no launch file yet);
   - `max_lin_vel` raised to 0.25, `joint_state_rate` raised from 30 Hz.
2. **No second publisher on dls_ik / crisp.** Close the Franka UI before running (crisp ignores `target_pose` when it
   has more than one publisher).
3. **Free-drive for teaching.** Use gravity compensation, as `demos/spiral_demo/forge_calibrate.py` does. `teach.py`
   follows that pattern: it records `current_pose` and the joints and writes yaml. While teaching, the velocity
   controller must be inactive, or receive no commands.
4. **(A) only:** the `BimanualSync` correction and a ROS wrapper.

## 6. Order of work

| Step | What | Done when |
|---|---|---|
| 0 | armos: dual-arm launch, dls_ik per arm, grippers (§5.4) | both arms jog via `dls_ik/target_pose`; both grippers move and grasp |
| 1 | `m3d4_ros` skeleton, `arms.py`, `replay.py` | one arm, then both, follow a 3-waypoint path, tracking error < 1 cm at speed 0.5 |
| 2 | Build the props (stop, basket, fruit); `teach.py`; `T_left_right` | 14 poses + 4 touches saved; Kabsch residual < 3 mm; carry-delta check (§3) within 5 mm |
| 3 | Replay of every taught pose, no objects | all reached via hovers, with no contact |
| 4 | Single acts with objects: 3 picks + drops, push into the stop, carry (still → lift 5 cm → full carry empty → full) | 10/10 each; push end within 1 cm of taught; squeeze < 30 N |
| 5 | **TaughtExecutor in MuJoCo first** (optional, recommended): the same `taught_exec.py`, with poses read from a sim version of the scene and `BimanualRobot` instead of `ArmIO` | 11-step episode succeeds in sim, so the executor bugs are found before the robot |
| 6 | m3d4 episode on the robot: `dry` (decisions only) → step-confirm (Enter per joint step) → continuous | goal reached; log of decisions, step times, events; video |
| 7 | Optional: an operator disturbance before the carry (take a fruit out, type `loc <fruit> <spot>`) | m3d4 replans and finishes |

## 7. Open questions

1. The carry: (A) or (B) (§5.3)?
2. Is the demo lockstep only (recommended, §2), or should the async push oscillation be fixed first? The fix is a
   DAgger round with 2p containers on one-arm spots (learned, no rules).
3. The props: is there a basket with pinchable end handles, and can a stop be fixed at `bk-mid`?
4. The real base spacing and table height. They set where `bk-home` must be so the right arm really cannot reach it.
