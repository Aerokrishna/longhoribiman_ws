# THOR.md: guide for Claude Code on the Jetson Thor (robot machine)

You are on the machine that drives the **two real Franka FR3 arms**. Your job here is to get the **m3d4 basket
demo** running on them, using the ROS 2 package `ros/gnn_demo_ros`. Read this whole file before changing anything.
Laptop-side background: `projects/minimal/docs/real_demo_basket.md`.

## 1. What the demo is

**Task.**
- **Start:** the basket is on the left, where only the left arm reaches. The apple is on the left; the orange and the
  lemon are on the right.
- **What the robot does:** the left arm **pushes** the basket to the centre. Both arms put their fruit in it. Both
  arms grasp its two handles and **carry** it to a spot on the right.
- **Grasps:** all top-down.

**How it is planned.**
- **m3d4** (our GNN policy over a symbolic scene graph) planned it **offline**, in lockstep.
- **The plan is 11 joint steps.** That equals the proved CP-SAT optimum, with no handover.
- **It is stored** in `ros/gnn_demo_ros/config/plan_basket.yaml`.

**How it runs on the robot.**
- **No GNN, no camera, no replanning.** The `skills` node runs the fixed plan with **taught poses** (14 TCP poses,
  taught by hand-guiding with the `calibrate` node).
- **Lockstep:** both arms do their part of a step, and the next step starts when both are done.

## 2. Repository map (what matters on the Thor)

| Path | What | On the Thor |
|---|---|---|
| `ros/gnn_demo_ros/` | the ROS 2 package (ament_python). Its `README.md` documents it | **build and run this** |
| `ros/gnn_demo_ros/config/topics.yaml` | topic names per arm: **placeholders** | **edit** |
| `ros/gnn_demo_ros/config/skills.yaml` | speeds, safety limits, **workspace boxes (placeholders)**, binding of plan nodes to poses | edit the boxes; tune speeds |
| `ros/gnn_demo_ros/config/teach_list.yaml` | the 14 poses and how to place the hand for each | read it to the user while teaching |
| `ros/gnn_demo_ros/config/taught_poses.yaml` | written by `calibrate` (does not exist until teaching) | commit it after teaching |
| `ros/gnn_demo_ros/config/plan_basket.yaml` | m3d4's plan | **never edit by hand** (§6) |
| `projects/minimal/` | the GNN stack: `task.py`, `rules.py` (symbolic model), `graph.py` and `net.py` (GNN), `cpsat.py` (optimal teacher), `tests/demo_basket.py` (this task + smoke test), `out/m3d4/model.pt` (the network) | only for `export_plan` |
| `projects/minimal/docs/` | design docs: `real_demo_basket.md` (this demo), `real_robot.md` (the later closed-loop design with camera) | read when needed |
| `sim/` | MuJoCo scenes and skills (the laptop's simulation) | not needed |
| `memory/` | the research log, one file per day (`README.md` has the index) | append a note for what you change (§8) |

**Not in git:**
- the training data and run outputs (`projects/*/data`, `projects/*/out`, except m3d4);
- the generated sim scenes (`sim/envs/gen`).

They stay on the laptop and the training server.

## 3. Interfaces to the arms (armos_ws)

The arm side comes from **armos_ws** (`github.com/Aerokrishna/ArmOS`), built on franka_ros2. What it offers, as
surveyed on the laptop on 2026-11-30 (**check on this machine**):

**dls_ik** (`armos_ros2/armos_control/velocity_control/dls_ik.py`). One instance per arm, in namespace `left` /
`right`; all its topics are relative.
- **Inputs:**
  - `dls_ik/target_pose` (`geometry_msgs/PoseStamped`) or `dls_ik/target_twist` (`TwistStamped`);
  - `frame_id` must be **empty or `base`**: targets are in **that arm's base frame**, and there is no world frame.
- **Reads:** `franka_robot_state_broadcaster/measured_joint_states`.
- **Output:** `joint_velocity_controller/commands`. The joint velocity controller must be active.
- **Parameters:** 250 Hz, `kp_lin` 2.0, `max_lin_vel` 0.1 m/s, `twist_timeout` 0.2 s, `state_timeout` 0.1 s.
- **Behaviour:** pose mode holds the last target.

**Gripper.** `franka_gripper` actions `<ns>/franka_gripper/move` and `<ns>/franka_gripper/grasp` (`franka_msgs`),
and `<ns>/franka_gripper/joint_states`. Our `gripper_backend: franka` uses exactly these.

**Measured TCP pose.** Likely `<ns>/franka_robot_state_broadcaster/current_pose` (`PoseStamped`). Confirm with
`ros2 topic list` / `ros2 topic info`. If no TCP pose topic exists, add a small FK publisher; ask the user first.

**Not there yet** (armos-side work, ask the user before doing it):
- A **dual-arm launch** (two franka_ros2 instances in `left` / `right` + one dls_ik each).
  `franka_custom_control/launch/cartesian_control.launch.py` takes the namespace only from the first robot-config
  entry. `docs/thor_bimanual_plan.md` in armos sketches `dual_arm.launch.py`. Robot IPs there: A `192.168.1.17`,
  B `192.168.1.14`.
- **Close the Franka Desk / UI** before running: crisp ignores `target_pose` when it has more than one publisher.

## 4. What to change here, in order

1. **Clone location.** Configs are found through `LHB_ROOT` (default `~/longhoribiman_ws`), so clone there or
   `export LHB_ROOT=<clone path>`. `ros/gnn_demo_ros/gnn_demo_ros/config.py: default_config_dir()` resolves
   `$LHB_ROOT/ros/gnn_demo_ros/config`.
2. **ROS distro.** The package uses only `rclpy`, `geometry_msgs`, `sensor_msgs`, `std_msgs`, numpy and PyYAML
   (plus `franka_msgs` for the franka gripper backend). It should run unchanged on Humble or Jazzy. Use whatever the
   armos stack on this machine uses: the plan assumes a **Humble container on Thor**, though Thor is native Jazzy.
   Build it in the same environment as armos.
3. **`config/topics.yaml`.** Replace every `PLACEHOLDER`; the comments give the likely real names. Set
   `gripper_backend: franka`. Then the nodes stop warning about placeholders.
4. **`config/skills.yaml`.**
   - Set `workspace` boxes per arm, from the real cell, in each base frame. z min is about the table top + 1-2 cm at
     the fingertips.
   - Keep `speed_factor` ≤ 0.5 at first.
   - `max_peak_speed` must stay below dls_ik's `max_lin_vel`. If the user raises `max_lin_vel`, raise
     `max_peak_speed` with it, and consider dls_ik `kp_lin`: the tracking lag is about peak speed / kp.
5. **Build:**
   ```bash
   cd $LHB_ROOT && python -m colcon build --base-paths ros --symlink-install --packages-select gnn_demo_ros
   source install/setup.bash && ros2 pkg executables gnn_demo_ros
   ```
   If setuptools fails with `canonicalize_version() got an unexpected keyword argument 'strip_trailing_zero'`, an
   old system `packaging` shadows the new one. On the laptop the fix was a `PYTHONPATH` prefix with setuptools'
   vendored copy: `PYTHONPATH=<venv>/lib/python3.X/site-packages/setuptools/_vendor:$PYTHONPATH`.
6. **Test without the arms first** (the same commands as the package README):
   ```bash
   python -m pytest ros/gnn_demo_ros/test -q
   ros2 run gnn_demo_ros fake_arms --ros-args -p topics_file:=topics_fake.yaml -p kp:=10.0 -p max_lin_vel:=0.6
   ros2 run gnn_demo_ros skills --ros-args -p topics_file:=topics_fake.yaml -p poses_file:=taught_poses_fake.yaml \
       -p confirm:=false -p speed_factor:=2.0 -p max_peak_speed:=0.4      # expect "plan done", exit 0
   ```

## 5. Bring-up on the real arms (with the user at the robot)

| Step | Command | Done when |
|---|---|---|
| 0 | armos: both arms up, dls_ik per arm, grippers | each arm moves 2 cm on a hand-published `dls_ik/target_pose`; both grippers move and grasp |
| 1 | `ros2 run gnn_demo_ros calibrate` | all 14 poses saved; no carry-delta warning. The arm in free-drive, nothing commanding it. Interactive: the user presses keys |
| 2 | `ros2 run gnn_demo_ros skills --ros-args -p mode:=dry` | prints every motion; no workspace error |
| 3 | `... -p mode:=replay -p speed_factor:=0.3` | every taught pose reached via its hover, no contact (no objects on the table) |
| 4 | `ros2 run gnn_demo_ros skills` (step mode: Enter before every joint step) | the basket demo completes with the props |
| 5 | `... -p confirm:=false` | continuous run, on video |

**Props (the user builds them):**
- a stop block at the centre spot that the basket is pushed against;
- a light, rigid basket with two end handles pinchable top-down;
- fruit of 5-6.5 cm (the Franka Hand opens 8 cm);
- the right arm must really not reach the basket's home spot.

## 6. Rules: what not to change

- **Never move the arms without the user present and confirming.**
  - `calibrate`, `replay` and step mode are interactive: run them in a terminal the user sees, not in the background.
  - Ctrl-C makes both arms hold their measured pose.
- **The plan file is m3d4's output.** Do not edit it or hand-write plans.
  - To change the task or the scene, change `projects/minimal/tests/demo_basket.py` (`basket_task`), then regenerate:
    `MINIMAL_BLOCKED=1 python -m gnn_demo_ros.export_plan` from `ros/gnn_demo_ros`. This needs torch + ortools +
    `out/m3d4/model.pt`, so it may be easier on the laptop.
  - m3d4 needs `MINIMAL_BLOCKED=1`.
- **Lockstep only.** In async mode, m3d4 pushes the basket back and forth on this scene (a known training gap).
- **Coordination is learned, not hard-coded.** Do not add executor rules, new symbolic actions or hand-written
  preferences to the GNN stack to make the arms behave (the user's standing rule for the research).
- **Skills:**
  - **No impedance control**: everything goes through dls_ik on joint velocity.
  - **The carry:** both arms in three synchronous phases (lift, over, lower), each arm by its own taught delta
    `handle_right − handle_mid`. No arm-to-arm calibration is needed.
  - **Keep this carry design** unless the user decides otherwise. The alternative is armos' `BimanualSync` with
    error correction, which is not implemented yet.
- **No collision avoidance or motion planning.** The user keeps the workspace safe. The hands work at opposite ends of
  the basket.

## 7. Where the skill logic lives (if it must change)

| File | What |
|---|---|
| `gnn_demo_ros/skills.py` | `Compiler`: plan act → `Line` / `Grip` primitives per arm; `goto` = up, over, hover, approach; push; carry phases. Pure Python, unit-tested (`test/test_skills.py`) |
| `gnn_demo_ros/skills_node.py` | executor: min-jerk streaming at `rate` Hz, settle per line, the stops (tracking error, stale state, failed grasp, workspace), modes dry / replay / run |
| `gnn_demo_ros/arm_io.py` | per-arm ROS I/O: `PoseStamped` out and in; gripper backends `topic` / `franka` |
| `gnn_demo_ros/calibrate_node.py` | teaching (Enter = record, o/c = gripper, s skip, b back, q quit) |
| `gnn_demo_ros/fake_arms_node.py` | stand-in arms for tests |

If the real arm interface turns out to be twist-only, or needs a feed-forward, change `ArmIO.send` and the streaming
in `skills_node.run_phases`, not `skills.py`. Keep `pytest` and the fake run passing.

## 8. Recording what you do

- **Commits.** Commit Thor-specific changes (topics, boxes, taught poses, launch files) on a branch **`thor`** and
  push it, so the laptop side can review and merge. Never commit credentials.
- **Research log.** Append a short dated note to `memory/<YYYY-MM-DD>.md` (sections Progress / Next steps) about what
  changed on the robot side and what was measured: tracking error, push end error, squeeze or slip in the carry, step
  times. Add an index line in `memory/README.md` if you create a new day file.
