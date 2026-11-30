# sim — bimanual MuJoCo environments and skill silos

MuJoCo scenes of the RoboEval and PerAct² (bimanual RLBench) benchmark tasks on the armos dual Franka Panda, and
the skill silos with hardcoded task recipes built from them. Math and control come from armos
(`~/armos_ws`, `armos_core` / `armos_sim`); run everything in the armos venv:

```bash
source ~/.venvs/armos_ws/bin/activate      # mujoco 3.10, armos_core, armos_sim
python sim/scripts/visualize_envs.py --list
python sim/scripts/visualize_envs.py --env roboeval/lift_pot      # N/B next/prev, R reset, S sample a variant
python sim/scripts/visualize_envs.py --snapshot /tmp/envs         # headless PNGs
python sim/tools/check_envs.py                                    # every scene compiles and is at rest
python sim/scripts/run_tasks.py --list
python sim/scripts/run_tasks.py lift_pot -n 5                     # recipe, 5 iterations, success check
python sim/scripts/run_tasks.py lift_pot -n 1 --viewer
python sim/tools/pddl_map.py                                      # symbol map of the optimality_benchmark scenes
python sim/scripts/run_pddl_plan.py env1 --viewer                 # run a joint PDDL plan (projects/z3_smt) on its scene
```

## Layout

```
assets/robots/franka_panda/   dual_panda.xml (RoboEval layout: bases at (0, +-0.3, 0.6), facing +x),
                              dual_panda_peract2.xml (RLBench layout: bases on the table, facing each other),
                              meshes copied from armos_sim/assets/franka_emika_panda
assets/props/<prop>/          RoboEval prop meshes and textures (de-duplicated)
assets/props/peract2/<task>/  PerAct² meshes (from CoppeliaSim)
envs/roboeval/<task>.xml|yaml 7 scenes (pick_single_book_from_table and stack_single_book_shelf dropped); init_states/<Variant>.npz = 100 sampled initial states per variant;
                              index.json maps variants to scenes
envs/peract2/<task>.xml|yaml  15 scenes (7 benchmark + 8 extra tasks of the fork; dropped tasks: DROPPED in import_peract2.py;
                              recipes for all but the 4 single-arm ones)
skills/robot.py               BimanualRobot: one env driven by armos CyRoSimulator, CARTESIAN_IMPEDANCE per arm
skills/silos.py               the skill silos (below)
skills/tasks/                 hardcoded recipes + success checks: roboeval.py, peract2.py
envs/optimality_benchmark/    5 hand-written scenes for the PDDL tasks in ../pddl/tasks, arms on raised pedestals
                              (assets/robots/franka_panda/dual_panda_raised.xml: bases at z = 0.75 instead of 0.6; one site per PDDL region, one
                              body per item / tray, same names), <env>.map.json = their symbol map (tools/pddl_map.py)
scripts/                      visualize_envs.py, run_tasks.py, run_pddl_plan.py
tools/                        importers (import_roboeval.py, peract2_dump.py + import_peract2.py) check_envs.py, and
                              pddl_map.py (PDDL symbols -> scene sites / bodies)
```

Each `.yaml` follows armos' `dual_franka.yaml` schema, so `CyRoSimulator(config_path=...)` loads any scene.
Scenes keep a keyframe `init` (robot home, prop joints); cameras are not included.

## Skill silos (`skills/silos.py`)

| silo | class | controller (deterministic) | inputs |
|---|---|---|---|
| σ1 moveTo | `MoveTo` | straight line in Cartesian space (armos `BimanualSync`, one arm) or joint space (`JOINT_IMPEDANCE`); no collision avoidance | arm, goal pose or `q`, speed |
| σ2 syncMoveTo | `SyncMoveTo` | armos `BimanualSync` "temporal": one shared phase, both arms arrive together | left goal, right goal |
| σ3 grasp | `Grasp` / `Open` / `Close` | gripper 1 = open, 0 = closed; the command ramps over half the duration (~0.1 m/s fingers) | arm, value |
| σ4 spatialSync | `SpatialSync` | armos `BimanualSync` "spatial", all object axes in pose mode, zero wrenches: hands keep their grasp transforms | object delta or goal pose |
| σ5 handover | `Handover` | hand-coded σ1/σ3/σ8 sequence, the same for every task | giver, receiver, handover point, receiver grasp |
| σ6 hold | `Hold` | freeze the arm's pose (optional press along TCP z) | arm |
| σ7 insert | `Insert` | slow motion along TCP z | arm, depth |
| σ8 tcpMove | `TcpMove` | translate / rotate in the TCP frame, optionally about a pivot (hinges, valves) | arm, dp, drot, pivot |
| σ9 push | `Push` | non-prehensile: one arm (or both on one phase, as σ2) moves along a world direction, commanded past the contact, and stops when a condition on the object holds | arm (L / R / both), direction, distance, until |

`Guarded(skill, until)` stops a motion when a world condition holds (σ9 is built on it).
`Sequence` / `Parallel` compose skills (one skill per arm in `Parallel`). Two simulation settings in `robot.py`:
gripper stiffness ×100 (the closed hand saturates its 100 N tendon force) with its damping only ×10 (×100 clamps the
force and the fingers chatter on light objects), and torsional friction on the finger pads.

## Importers

* RoboEval builds scenes at runtime (mojo/dm_control). `tools/import_roboeval.py` (needs a RoboEval venv, see its
  docstring) builds each task, exports the MJCF, removes RoboEval's robot, includes the armos dual Panda and samples
  100 initial states per variant.
* PerAct² scenes are CoppeliaSim `.ttm` files. `tools/peract2_dump.py` reads them through a headless CoppeliaSim 4.10
  (ZMQ remote API) into `tools/peract2_dump/`; `tools/import_peract2.py` turns the dump into MJCF (no CoppeliaSim
  needed). Known gaps: the dense plate visual mesh is skipped (the plate's collision shape is in geom group 3),
  RLBench's proximity-sensor volumes are not available (success checks use distances to their sites), body inertias
  are floored at half a solid box (some RLBench inertias are far too small), and initial states are not randomised
  (the task runner jitters free objects instead). The importer drops RLBench's room (walls, roof) and black floor
  mesh and adds RoboEval's checker floor and sky; parts jointed to the static world (drawers, doors, lids, trays,
  buttons) do not collide with the world's geoms (they sit flush in their housing, and those contacts lock the joint).
  Per-task changes (`TWEAKS` in the importer): push_box's box 50 kg -> 2 kg; straighten_rope 2.4 cm thick (was 1 cm);
  close_jar has one jar, a free body, jar and lid at 75% scale (the jar was wider than the hand opens); the sweep's
  dustpan is a free body with primitive collision (floor, walls, handle). A body whose visual mesh was not dumped
  shows its collision shape (set_the_table's plate).

## PDDL plans on the optimality benchmark

The joint-action planner in [../projects/z3_smt](../projects/z3_smt) plans the tasks in [../pddl/tasks](../pddl/tasks);
`scripts/run_pddl_plan.py` runs its plans here (`--plan` runs another planner's plan JSON). `tools/pddl_map.py` binds
each PDDL region to the site of the same name and gives it a kind taken from the problem's static facts (surface,
opening, handle, air, hole, spot, home). It binds each item to its body and classifies it as a cube, a bar (long
along x or y: held at one end, so two hands fit for a handover) or a peg (long along z: held from the top).
The executor builds each joint step from the silos when the step starts:

- move-to: σ1, or σ2 when both arms move in the same step. An empty hand going where the other hand is (or goes)
  waits 15 cm higher: the symbolic model lets two hands share a region.
- grasp / release / stack: σ1 down, σ3, σ1 up (release into a container: the first free point near the opening)
- insert: σ1 down to just above the hole, σ7 Insert, σ3 open, σ1 up
- lift: σ4; carry / carry-onto: σ4 to over the target spot; lower: σ4 down to the spot (a table spot or a tower top)
- handover: σ5
- pull-open: σ8; push: σ9
- an idle arm that grips something: σ6

After each step it compares the observed holding / gripping / at / in / lifted / closed / tray-at facts with the
plan's symbolic state.

| Scene | Task | Silos | Plan (fewest joint steps) |
|---|---|---|---|
| `env1_long_horizon` | bar h handed over (σ5); cube d into a self-closing drawer the other arm pulls open and holds (σ8, σ6); heavy box k pushed into a zone (σ9); cubes p, q into the tray, which both arms lift, carry from spot-l (left) to spot-r (right) and set down | all but σ7 | Z3, 20 steps |
| `env4_towers_bridge` | each arm stacks a three-block tower (`stack` keeps the order), then both carry a plank onto the two tops (`carry-onto`) | σ1–σ4 | Z3, 17 steps |
| `env5_insert_lid` | four pegs into the four holes of a fixed board (σ7, no holding needed), then both carry a lid onto the peg tops | σ1–σ4, σ7 | Z3, 13 steps |

On 2026-11-09 all five ran with every step matching the plan and the goal reached. env2_bar_exchange and
env3_optimality were deleted on 2026-11-12 (replaced by sim/envs/ycb_benchmark). The
earlier scenes (env1 with the tray lifted in place, env2 tray lift, env3 with five items, env4 basket push, env5
basket relay) are in `envs/optimality_benchmark/archive/` with their tasks in `pddl/tasks/archive/`; `projects/maple`
still uses the archived env5.
