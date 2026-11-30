# m3d4 on the real dual FR3: plan (2026-11-25, rev. 4)

**Goal.** Run the same closed loop as in simulation on two real FR3s:
- m3d4 decides online whenever an arm is free;
- the sim skills execute in real time;
- recovery comes from re-observing the scene;
- the scene graph comes from one RealSense camera.

There are no collision avoidance, no motion planning and no calibration node for now: the user keeps the workspace
safe. Everything runs on one Jetson Thor. This is phase 3 level 1 of [ral_plan.md](ral_plan.md) plus the robot side;
E7 needs it. **Not coded yet.** A camera-free first demo with taught poses comes before this:
[real_demo_basket.md](real_demo_basket.md).

Decisions so far (user, 2026-11-25):
- The ROS 2 package lives in **longhoribiman_ws**. There is no `armos_perception`: vision → scene graph lives in this
  package.
- Grasp points and fixtures are found from **ArUco markers**; objects come from a **SAM pipeline**.
- **One Jetson Thor** runs both FR3s, the camera, perception and m3d4.
- armos_ws provides only the arm level: franka_ros2, `joint_velocity_controller`, and `dls_ik` (target pose or twist →
  joint velocities).

Answers (user, rev. 3):
- **ROS:** Thor runs native Jazzy, but **plan for Humble for now** (armos_ws and franka_ros2 2.7.1 are Humble).
- **Camera:** a RealSense "D35", taken here as the **D435** (to confirm).
- **World frame:** a fixed **world ArUco board** on the table, plus a one-off base measurement by touching the board
  (§3.1).
- **Robots:** both FR3s on **Thor's two Ethernet ports**, with the default Franka Hand on both arms.
- **Operator interface:** the terminal.
- **Messages:** a new `m3d4_interfaces` package.
- **The two-arm tray carry stays in** (§5.1), on joint velocity with the bimanual controller (rev. 4, no impedance).
- **Arm layout:** check against the sim layout (§3.2).

## 1. The seam (unchanged from rev. 1)

The skills and the real-time loop touch the world through only two objects. The real system replaces those two, and
the rest stays: `run_realtime`, `Executor`, `observe`, the skills (σ1-σ9) and m3d4 with its decoding.
- **`robot`** (`BimanualRobot`):
  - `tcp`, `command`, `gripper`, `grip_cmd`, `target`, `t`, `dt`, `step`, `holding`;
  - one `robot.d` access, the shoulder position in `silos._SyncMove`.
- **`sc`** (`Scene`): `pose(body)`, `site(name)`, `qpos(joint)`, `touching(arm, body)`, `weld`.

The replacements:
- `RosBimanualRobot` streams the skills' setpoints as twists to dls_ik and drives `franka_gripper`.
- `RealScene` takes poses from the perception nodes.

## 2. Packages in longhoribiman_ws

```
longhoribiman_ws/ros/                       colcon: python -m colcon build --base-paths ros --symlink-install
  m3d4_interfaces/   (ament_cmake)          messages only (ROS cannot generate messages from an ament_python package)
    msg/ObjectPose.msg                      name, pose (world), confidence, visible, mask_area, stamp
    msg/MarkerPose.msg                      marker id, name (fixture / grasp point), pose (world)
    msg/SceneState.msg                      header, objects[], markers[], joints[] (name, value: drawer opening, ...)
    msg/SymbolicState.msg                   loc (object -> region), hold (arm -> object), extra; the rules' State
    msg/Decision.msg                        stamp, arms, acts, candidates + scores, decision time
    srv/RunEpisode.srv                      scene, speed, dry -> success, status, log path
  m3d4_ros/          (ament_python)
    m3d4_ros/markers_node.py                ArUco -> fixture and grasp-point poses
    m3d4_ros/objects_node.py                SAM pipeline -> YCB object poses
    m3d4_ros/scene_graph_node.py            markers + objects -> SceneState + SymbolicState (+ RViz, overlay)
    m3d4_ros/orchestrator_node.py           run_realtime with RosBimanualRobot + RealScene, m3d4
    m3d4_ros/graph_check.py                 tool: perceived graph vs operator labels (gate before motion)
    m3d4_ros/ros_robot.py                   RosBimanualRobot (the robot seam)
    m3d4_ros/real_scene.py                  RealScene (the scene seam)
    m3d4_ros/export_fixtures.py             one-off: marker / site offsets from the scene's MJCF
    config/cell.yaml                        world board → sim world; both arm bases in world (from measure_bases)
    m3d4_ros/measure_bases.py               one-off script: TCP touches board points -> base poses in cell.yaml
    config/markers.yaml                     ArUco dictionary, size, id -> fixture / grasp point + offset
    config/perception.yaml                  SAM / detector settings, rates, filters
    config/robots.yaml                      namespaces, speed, workspace boxes, gripper force
    launch/robots.launch.py                 franka_ros2 (both arms) + one dls_ik per arm (from armos_ws)
    launch/perception.launch.py             realsense2_camera + markers + objects + scene_graph (one container)
    launch/real.launch.py                   both of the above + orchestrator
```

- **Imports.** The nodes import `projects/minimal` (`rules`, `task`, `net`, `exec/sim_exec`, `exec/run_sim`) and
  `sim/skills` through `LHB_ROOT`, as `sim_exec.py` already does. This avoids packaging the research code.
- **Two packages, not one.** Custom messages need ament_cmake. The other option is to put the messages in
  `armos_interfaces` (see Q9).

## 3. Nodes

```
 realsense2_camera ─ color, aligned depth, camera_info ─┬─► markers_node ── /m3d4/markers ─┐
   (D4xx, 848x480 @ 30)                                 └─► objects_node ── /m3d4/objects ─┤
                                                                                           ▼
                        franka gripper widths ─────────────────────────────►  scene_graph_node
                                                                              /m3d4/scene (SceneState)
                                                                              /m3d4/state (SymbolicState)
                                                                              /m3d4/viz   (MarkerArray, overlay)
                                                                                           │
 left/  franka_ros2 ── measured_joint_states, gripper ──┐                                  ▼
 right/ franka_ros2 ── measured_joint_states, gripper ──┼──────────────────────►  orchestrator_node
 left/  dls_ik  ◄── dls_ik/target_twist ────────────────┤                          (m3d4 + run_realtime,
 right/ dls_ik  ◄── dls_ik/target_twist ────────────────┤                           RosBimanualRobot,
 left/right franka_gripper ◄── move / grasp actions ────┘                           RealScene)
                                                                                  /m3d4/decision, ~/run_episode
```

| Node | In | Out | Rate | Notes |
|---|---|---|---|---|
| `realsense2_camera` (stock) | | color, aligned depth, camera_info | 30 Hz | `align_depth.enable`, depth filters (spatial, temporal, hole filling) |
| `markers_node` | color, camera_info | `/m3d4/markers`, TF world → camera | 30 Hz | cv2.aruco. The camera pose is estimated **live from the world board** (§3.1). Fixture markers use `solvePnP`, one board per fixture where possible. Each marker or board maps to a fixture body plus a fixed offset (`markers.yaml`). |
| `objects_node` | color, depth | `/m3d4/objects` | 5-10 Hz | The SAM pipeline (§4). One instance per YCB class in level 1. |
| `scene_graph_node` | markers, objects, gripper widths, the task (parameter: the scene name) | `/m3d4/scene`, `/m3d4/state`, `/m3d4/viz` | 10 Hz | Filters and holds poses. The symbolic state is the existing `observe()` on a `RealScene` built on these messages, so the graph logic is the sim's. |
| `orchestrator_node` | `/m3d4/scene`, the robot states | twists, gripper actions, `/m3d4/decision` | 100 Hz skill tick | `run_realtime` in a worker thread, rclpy in a background thread. `~/run_episode` service; `~/stop` stops both arms at once. |
| `graph_check` (tool) | `/m3d4/state` | report | on demand | operator labels vs perceived graph (§6) |

### 3.1 World board and arm bases (no calibration node)

- **World board.** A ChArUco or GridBoard of about 20 × 15 cm (4-5 cm markers) is fixed flat on the table where
  neither arm works, for example at the far edge.
  - `markers_node` estimates T_cam_board every frame (median over the last 0.5 s), so a bumped camera is
    re-registered automatically.
  - A frame where the board is occluded keeps the last estimate.
- **World = sim world.** `cell.yaml` holds the board's pose in the **sim's** world frame (where the board would sit in
  the MJCF). Fixed sim points, such as the handover point `mid` and table spots, are then valid on the real cell
  without conversion, and real poses can be replayed in the sim.
- **Arm bases (`measure_bases.py`).**
  1. In hand-guiding mode, touch 4 marked points on the board with each arm's TCP: a pointed tool tip, or the closed
     fingertips, with `tcp_offset` known.
  2. Take FK at each touch and solve Kabsch for T_world_base of that arm. Write it to `cell.yaml`, with the residual.
  3. Accept if the residual is < 3 mm. Re-run only if a robot moves.
  - This also gives the arm-to-arm transform the two-arm carry needs.

### 3.2 Real layout vs the sim layout

All generated scenes and env1-6 use `dual_panda_raised.xml`. In the sim's world frame (x forward, z up):

| | sim |
|---|---|
| left base | (0, +0.30, 0.75) m, facing +x |
| right base | (0, -0.30, 0.75) m, facing +x (bases 0.60 m apart) |
| table | top at z = 0.95 m (**0.20 m above the bases**), x 0.25-1.12 m (near edge 25 cm in front of the bases), y ±0.75 m |
| reach (generated scenes) | 0.28-0.78 m horizontally from the base, on the arm's own side or in a middle band (`scenegen.py` `REACH_MIN/MAX`) |
| reach (env1-6) | hand-written in `exec/envs.py` |

What to check on the real cell (measure with a tape, then confirm with `measure_bases.py`):
- **Base spacing (0.60 m) and both arms facing the same way.** A different spacing changes which regions each arm
  reaches and the middle band, so it changes the task's `reach`.
- **Table height relative to the bases (+0.20 m).** If the real table is lower, the fixed hover and approach heights
  still work, but `q_home` and the joint-limit margins change.
- **The table edge 0.25 m in front of the bases.**

Suggestion: build the cell to match the sim (pedestals or a table height that gives +0.20 m, bases 0.60 m apart). If
it can't match, set the measured base poses in a copy of the robot MJCF, rebuild the chosen scenes, and recompute
their `reach` with scenegen's rule. m3d4 needs no retraining, since reach is an input to the graph. Then re-check the
CP-SAT plan on the new layout in the sim before the real run.

### 3.3 Fixture markers

**Grasp points as ArUco.** Every place the executor grasps or places relative to a fixture gets a marker:
- the drawer handle, the tray end walls, the jar lid;
- the basket, shelf and socket regions;
- the handover points stay fixed in world.

`export_fixtures.py` reads the scene's MJCF once and writes every site of the body that carries a marker in the marker
frame. So `site(name)` = marker pose · offset, and all the executor's geometry carries over. The real fixtures must
match the MJCF dimensions, or the MJCF is edited to match them. The drawer opening = the drawer-front marker's offset
from the cabinet marker along the drawer axis.

**Objects are not marked.** Their grasp is computed from the pose, as in sim (`Scene.grasp`: fruit top-down through
the centre, the banana near its end, and so on).

## 4. The SAM pipeline (`objects_node`)

1. **Detect** (every N frames, or when tracking is lost): Grounding DINO with the task's object names as text prompts
   ("apple . banana . mustard bottle ."). The names come from the scene's `Task`, so the prompts follow the task.
   Gives boxes and labels.
2. **Segment and track:** SAM 2 with the boxes as prompts. SAM 2's video predictor then carries the masks from frame
   to frame. This gives stable identities between detections and survives brief occlusion by an arm.
3. **Pose:** the aligned depth under the eroded mask goes to points in the camera frame, then in world (`cell.yaml`).
   Remove the table plane (RANSAC once, or z > table + 5 mm).
   - x, y = the centroid of the points;
   - z = the bottom (the sim's object origin is at `rest` above the surface);
   - yaw = the main axis of the footprint (PCA) for elongated objects (banana, peg, spatula); none for round ones.
4. **Check:** reject masks whose area or depth spread is implausible for that class. A small DINOv2 or CLIP
   classifier on the crop is a second vote on the label, against Grounding DINO mixing up similar YCB objects.
5. **Publish:** name, pose, confidence, visible. An object inside a closed gripper is reported `visible=false`;
   `RealScene` then takes it as the TCP plus the grasp offset recorded at grasp time.

On Thor:
- Run Grounding DINO and SAM 2 through TensorRT (fp16).
- Target 10 Hz for tracking; detection can run at 1-2 Hz.
- 5 Hz is enough for m3d4. It decides only when an arm is free, and the fast watchdog (object lost from the hand)
  uses the gripper width, not the camera.

Alternatives if Grounding DINO mixes up the YCB classes:
- SAM 2 automatic masks plus DINOv2 template matching (CNOS style, about 10 reference images per object);
- or a YOLO-seg fine-tuned on our objects as the detector, with SAM 2 kept for masks.

## 5. The robot side (`ros_robot.py`, `real_scene.py`, unchanged from rev. 1 in substance)

| `RosBimanualRobot` | |
|---|---|
| `tcp(arm)` | FK of `measured_joint_states` (Pinocchio, `fr3_hand_tcp`, the same model as dls_ik), mapped to world with the base pose in `cell.yaml`. Then the sim's finger-pad offset `tcp_offset` (measured once). |
| `command(arm, p, R)` | Stores the setpoint. Each tick: twist = v_ff + K·(setpoint − measured), clamped, in the base frame, sent to `<arm>/dls_ik/target_twist`. Velocity mode, because pose mode (P only) would lag 10 cm at 0.2 m/s, and because dls_ik stops the arm 0.2 s after the last twist. |
| `gripper(arm, v)` | One `franka_gripper` action per open or close (`grasp` with 40 N, eps 0.08; `move` to 0.08 m), not one per tick. |
| `gripper_done(arm)`, `shoulder(arm)` | New in both robot classes. `Grasp` waits for `gripper_done`; `_SyncMove` uses `shoulder`. |
| `holding(arm)` | Gripper width > 3 mm and the grasp succeeded. |
| safety | Workspace box per arm, with z ≥ table + 2 cm. Stale joint states (> 0.1 s) or an error on either FR3 stops **both** arms. Speed factor 0.5 to start. dls_ik `max_lin_vel` 0.1 → 0.25. |

| `RealScene` | |
|---|---|
| `pose(body)` | the object from `/m3d4/scene`, or the fixture marker; a hidden object in a hand = TCP · grasp offset |
| `site(name)` | marker pose · the exported offset; fixed sites from the MJCF |
| `qpos(joint)` | drawer opening from the markers |
| `touching(arm, body)` | `holding(arm)` and the object is within 6 cm of the TCP or hidden |
| `weld` / `welded` | nothing / the peg is within 1.5 cm of the socket axis and below its rim |
| `speed(o)` | from the pose history (`adopt()` uses sim velocities today) |

Changes to existing code:
- `exec/run_sim.py`: `run_realtime(..., backend=None)` takes `make_robot` and `make_scene`; `adopt` calls
  `sc.speed`.
- `sim/skills/robot.py`, `silos.py`: `shoulder`, `gripper_done`, a speed factor.

The sim results must not change; check a few sim episodes against the current logs.

Leave out of the first demo:
- **peg insertion** at the sim's clearance: use a 3-5 mm socket.

### 5.1 The two-arm tray carry (kept, joint velocity throughout)

**Decided (user, rev. 4).** No impedance and no controller switch. Every skill, the carry included, runs on
`joint_velocity_controller` through dls_ik. The carry uses the **bimanual controller with its error correction**,
the same `BimanualSync` spatial mode that σ4 (`SpatialSync`) already uses in the sim.

How it works:
- **On entry.** After both grippers report closed, `engage_object` captures each hand's grasp transform from the
  measured TCPs. A constant error in a base pose then cancels.
- **Every tick.** `BimanualSync.step` gives both arms' targets, from the virtual object pose and the grasp
  transforms. `RosBimanualRobot` turns each target into a twist (feed-forward + correction on the measured pose) for
  that arm's dls_ik. Both twists come from the same tick, so the arms stay on one clock.
- **Wrenches.** On the real robot, pass the measured `external_wrench_in_base_frame` of both arms (in world) as
  `ee_wrenches`, so the controller's correction acts on real forces. In the sim, σ4 passes zero wrenches with every
  axis in pose mode.

**To check.** The `armos_core/control/bimanual.py` on this laptop still lists "the relative-pose correction and the
internal (squeeze) force term" as **not included yet** (its docstring). Is the error-correcting version in another
branch or on another machine? `RosBimanualRobot` and σ4 must use that version, and the sim should be rerun with it
on the tray scenes so sim and real behave the same.

**Safety net only.** Log the squeeze (the internal part of both wrenches) during every carry. Hold both arms if it
exceeds a threshold, set after the first runs; about 30 N to start. Carry slowly at first (speed factor 0.5 or less)
with a light tray.

**Bring-up of the carry, step by step:**
1. Both arms hold the empty tray, standing still, and read the squeeze.
2. Lift 5 cm.
3. The full carry, then with a load.

Start with copies of existing sim scenes:
1. fruit packing or shelving;
2. the drawer;
3. **the tray** (fruit into the tray, both arms carry it: env1 / env6 style);
4. one scene with live disturbances.

## 6. Checking the scene graph before the robot moves

`ros2 run m3d4_ros graph_check --scene X`:
1. The operator lays out the objects 20 times per task and types the true state each time.
2. The tool compares it with `/m3d4/state`.

It reports detection rate, region accuracy, the share of exact states, and flicker over 30 s of a still scene.
**Gate:** at least 95% exact states and no flicker.

Then `real.launch.py dry:=true`: m3d4 decides on the live graph, the arms don't move, and the operator does the acts
by hand.

## 7. Two FR3s on one Jetson Thor: suggestions

**Software stack.**
- **The ROS version: Humble is assumed for now (user, rev. 3); Thor is native Jazzy.**
  - Thor ships with JetPack 7 (Ubuntu 24.04), whose native ROS 2 is **Jazzy**.
  - armos_ws and our franka_ros2 (2.7.1) are **Humble**, with a Python 3.10 venv.
  - Option A, recommended: a **Humble container on Thor** (an NVIDIA L4T / Isaac ROS base image, `--network host
    --privileged --ipc host`, the RT kernel stays on the host). The armos_ws builds unchanged, and perception (torch,
    TensorRT) runs in the same or a second container.
  - Option B: port to Jazzy natively. This needs a franka_ros2 / libfranka release that supports Jazzy, plus
    rebuilding armos_ws on Python 3.12.
- **libfranka 0.15+ / franka_ros2 2.x for the FR3.** Both arms need the same system version, and libfranka must match
  it; check this on both controllers.
- **Real-time kernel.** libfranka's 1 kHz loop needs PREEMPT_RT; check that JetPack 7 provides an RT kernel for Thor.
  - Set `nvpmodel` MAXN and `jetson_clocks`, and the CPU governor to performance.
  - The franka control threads need SCHED_FIFO (`rtprio 99`, `memlock unlimited` in `/etc/security/limits.conf` for
    the user).

**Networking.**
- **Use Thor's two Ethernet ports, one per robot**, with a direct cable and no switch in between. Use separate subnets (for example
  172.16.0.x and 172.16.1.x) and turn off power saving and interrupt coalescing on those NICs.
  - A shared switch works, but adds jitter for both FCI connections.
- **DDS:** CycloneDDS, localhost only (`ROS_LOCALHOST_ONLY=1`, or an interface whitelist), so ROS traffic never goes
  out on the robot NICs.

**Processes and CPU.**
- **Two franka_ros2 instances in namespaces `left` / `right`.** franka_bringup's `franka.config.yaml` already supports
  several robots, each with its own `controller_manager` (ROBOT1, ROBOT2 blocks).
  - Two controller managers keep the failures apart. One shared controller manager is needed only for a future 1 kHz
    C++ bimanual controller.
  - Raise `joint_state_rate` from 30 Hz: dls_ik's `state_timeout` is 0.1 s and it runs at 250 Hz.
- **CPU isolation.** Pin each `ros2_control_node` to its own isolated cores (`isolcpus` / `taskset`, for example 2
  cores per robot). The camera, perception, orchestrator and the two dls_ik nodes run on the other cores; perception
  inference uses the GPU.
- **dls_ik is a Python node at 250 Hz per arm.** It is fine as two separate processes. If jitter shows up, move the
  DLS law into a C++ ros2_control controller (the joint velocity controller plugin in franka_custom_control).
- **Images stay in one process.** Run `realsense2_camera`, `markers_node` and `objects_node` in one component
  container (intra-process, zero copy), or use Isaac ROS NITROS. Only small messages leave the container.

**Failures and safety.**
- **A reflex or error on one FR3 stops both.** The orchestrator watches both robots' state and both controllers'
  status, and on an error sends zero twists to both and cancels the gripper actions. Recovery
  (`franka_msgs/action/ErrorRecovery`) is manual at first: an operator key.
- **One clock.** Everything runs on one machine, so there is no time sync between robots and camera. Use the system
  clock (`use_sim_time` false) everywhere.
- **The RealSense on Thor:** librealsense with the RSUSB backend (no kernel patches) is the usual route on Jetson;
  check JetPack 7 support. The camera needs a USB 3 port.

## 8. Bring-up order

| Step | What | Done when |
|---|---|---|
| 0 | Thor: RT kernel, the Humble container (or Jazzy), both FR3s connected, franka_ros2 for both arms, both dls_ik | both arms jog through `dls_ik/target_pose`; `ros2 control` shows both controller managers; no communication-constraint violations in 10 min |
| 1 | `RosBimanualRobot`, one arm then both, no objects | tracking error < 1 cm at speed 0.5 |
| 2 | `cell.yaml` by hand (the camera and both bases in world, Q3) | both TCPs touch the same marker corner within 1 cm of where the markers node puts it |
| 3 | Perception + `graph_check` | the gate in §6 |
| 4 | Single acts: grasp/release, push, drawer, handover; then the tray carry in the stages of §5.1 | 10/10 each; squeeze < 30 N throughout the carry |
| 5 | m3d4 episodes, 2-3 tasks × N trials | success, steps, decision time, logs |
| 6 | Live disturbances | recovery on video |

## 9. Open questions

Answered in rev. 3:
- ROS (Humble);
- the world frame (board);
- networking (both Ethernet ports);
- the gripper (Franka Hand);
- the operator interface (terminal);
- messages (`m3d4_interfaces`);
- the tray (kept).

Still open:
1. **The camera model:** the D435 (minimum range 0.3 m, colour up to 1920x1080) is assumed. Where is it mounted? It
   must see both workspaces, the world board and the fixture markers, about 1 m above and in front of the table.
2. **Markers on small parts.** On a handle or a tray wall, 4-5 cm markers may not fit. Alternatives, best first:
   - **(a) Put the marker anywhere rigid on the fixture, not on the grasp point:** a larger marker or a small board on
     a flat face (the drawer front beside the handle, the tray floor or the top of an end wall, the basket rim, the
     shelf's top edge), and the grasp point = marker pose · the MJCF offset. This is already how `site()` works, so
     it costs nothing. Several markers per fixture keep the pose while an arm covers one. **Recommended.**
   - (b) Small markers (2-3 cm) on the parts themselves, with the colour stream at 1280x720 or 1920x1080. Workable,
     but the pose is noisier, especially the rotation.
   - (c) No markers: model-based pose (FoundationPose with the fixture's mesh, from the MJCF), seeded by a SAM mask.
     Feasible on Thor, but more work and more failure modes.
   - (d) Depth fitting: fit a box or plane to the fixture's SAM mask (the tray is a box). Good enough for the tray,
     weak for handles.
3. **The real layout vs the sim** (§3.2): measure base spacing, table height relative to the bases, and the table
   edge.
4. **The bimanual controller version** with the relative-pose correction and squeeze term: where is it (§5.1)?
