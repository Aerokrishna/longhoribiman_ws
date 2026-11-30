# gnn_demo_ros: m3d4's basket plan on the two real FR3s (taught poses, no camera)

The plan is made **offline**. m3d4 is rolled out in lockstep on the symbolic task once; the plan has 11 joint steps,
the CP-SAT optimum. The robot side then only runs that fixed plan with **taught poses**. There is no camera, no
torch and no replanning on the robot. Background: `projects/minimal/docs/real_demo_basket.md`.

| Executable | What |
|---|---|
| `export_plan` | offline, on the laptop: m3d4 → `config/plan_basket.yaml` (already exported and checked in) |
| `calibrate` | **node**: teach the 14 poses by hand-guiding → `config/taught_poses.yaml` |
| `skills` | **node**: runs the plan; publishes target poses and gripper commands per arm (lockstep) |
| `fake_arms` | test stand-in for both arms + dls_ik + grippers (`config/topics_fake.yaml`) |
| `fake_poses` | writes `config/taught_poses_fake.yaml` from the sim layout (for the fake test) |

## Files (config/)

| File | What |
|---|---|
| `plan_basket.yaml` | the plan: one line per act, `[kind, arms, obj, target]`; the acts of a step run together |
| `teach_list.yaml` | the poses to teach, in order, with how to place the hand |
| `taught_poses.yaml` | written by `calibrate`: per arm, name → position + quaternion in **that arm's base frame** |
| `skills.yaml` | speeds, safety limits, workspace boxes, and the **binding** of plan nodes to taught poses |
| `topics.yaml` | topic names per arm. **Placeholders** (`PLACEHOLDER`): fill in before the real run |

## How the plan becomes motion (`skills.py`)

| Act | Motion |
|---|---|
| `move(a, n)` | up to a safe height → over to the hover (pose + 15 cm) → slowly down to the pose. The binding's `mode: hover` stops above the pose instead. |
| `grasp(a, x)` | gripper grasp, checked on the width |
| `release(a, bk-in)` | gripper open |
| `push(a, basket, bk-mid)` | close → down to `push_start` → straight to `push_end` → up → open |
| `carry(basket, bk-right)` | lift, translate, lower; both arms in 3 phases of equal duration. Each arm moves by its own taught delta `handle_right − handle_mid`, so no arm-to-arm calibration is needed. |
| after the plan | both open, go up, go home |

- **Lockstep.** Both arms' parts of a joint step run in parallel, and the next step starts when both are done.
- **Streaming.** Lines are streamed as interpolated `PoseStamped` targets at 100 Hz (min-jerk). Each line waits
  until the measured TCP is within 5 mm of its end.
- **Stops** (both arms hold their measured pose):
  - tracking error > 10 cm;
  - a stale current pose;
  - a failed grasp;
  - a target outside the workspace box (checked for the whole plan before anything moves);
  - Ctrl-C.

## Build

```bash
conda deactivate; source /opt/ros/humble/setup.bash; source ~/franka_ros2_ws/install/setup.bash
source ~/.venvs/armos_ws/bin/activate
cd ~/longhoribiman_ws
PYTHONPATH=$HOME/.venvs/armos_ws/lib/python3.10/site-packages/setuptools/_vendor:$PYTHONPATH \
    python -m colcon build --base-paths ros --symlink-install --packages-select gnn_demo_ros
source install/setup.bash
```
- **Why the `PYTHONPATH` prefix.** Under the ROS environment, the system `packaging` 21.3 shadows the newer one, and
  the venv's setuptools 78 fails with `canonicalize_version() ... strip_trailing_zero`. The prefix puts setuptools'
  own vendored `packaging` 24.2 first, for the build only.
- **When to rebuild.** With `--symlink-install`, edits to Python files and configs need no rebuild; new files or
  entry points do.

## Test without the robot

```bash
ros2 run gnn_demo_ros fake_arms --ros-args -p topics_file:=topics_fake.yaml -p kp:=10.0 -p max_lin_vel:=0.6   # terminal 1
ros2 run gnn_demo_ros skills --ros-args -p topics_file:=topics_fake.yaml -p poses_file:=taught_poses_fake.yaml \
    -p confirm:=false -p speed_factor:=2.0 -p max_peak_speed:=0.4                                         # terminal 2
python -m pytest ros/gnn_demo_ros/test -q                                     # compiler only, no ROS
```
- **Tested 2026-11-30.** The whole plan (home, 11 steps, the epilogue) runs on `fake_arms` in about 52 s at this test
  speed. `calibrate` was tested with scripted keys.
- **Tracking lag.** The fake arm, like dls_ik in pose mode, is a P controller, so it lags the streamed reference by
  v/kp. The real defaults (dls_ik kp 2, `max_peak_speed` 0.09 m/s) give a lag of about 4.5 cm, inside `max_track_err`
  (10 cm). Faster settings on the robot need a higher dls_ik `kp_lin` or `max_lin_vel`.

## On the robot

1. **Fill in `topics.yaml`.** Set the target pose and current pose topics, and the gripper backend (`franka` uses
   the `franka_gripper` move / grasp actions). Then set the workspace boxes in `skills.yaml`.
2. **Teach.** Run `ros2 run gnn_demo_ros calibrate`, with the arm in free-drive and nothing commanding it. Re-teach
   single poses with `-p only:="left/push_start,left/push_end"`. It warns if the two arms' carry deltas differ by more
   than 5 mm.
3. **Dry run.** `ros2 run gnn_demo_ros skills --ros-args -p mode:=dry` prints every motion and checks the boxes. It
   sends nothing.
4. **Replay.** `... -p mode:=replay` visits each taught pose through its hover, one pose at a time, with no objects.
5. **The demo.** `ros2 run gnn_demo_ros skills`: step mode, Enter before every joint step. Add `-p confirm:=false`
   to run continuously.

Run the nodes with `ros2 run`, not a launch file, because they read the terminal.
