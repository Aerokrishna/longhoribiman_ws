# Commands

## GNN policy on the YCB scenes (models m2, m3d2)

```bash
cd ~/longhoribiman_ws
source ~/.venvs/armos_ws/bin/activate
```

Scenes in `sim/envs/ycb_benchmark` (built by `sim/tools/build_ycb_envs.py`), tasks in `projects/minimal/exec/envs.py`,
runner `projects/minimal/exec/run_sim.py`. Default: real time, each arm asks the GNN again as soon as it is free
(`--lockstep`: both arms start and end every joint step together). Moves are Cartesian paths; there is no collision
avoidance between the arms (the shared-workspace rules and the motion planning were removed on 2026-11-17, see
projects/minimal/docs/recent_changes.md).

```bash
# env1: drawer + tray: banana handover, strawberry into the drawer, sugar box pushed, lemon into the tray, tray carried
python projects/minimal/exec/run_sim.py env1 --decide search --viewer
# env2: rearrangement, six YCB objects + tray, one handover (banana)
python projects/minimal/exec/run_sim.py env2 --decide search --viewer
# env3: strawberry into the jar, lid shut, jar into the drawer (right arm), drawer shut
python projects/minimal/exec/run_sim.py env3 --plan --viewer
# env4: assembly: one arm holds the socket, the other inserts the peg (twice), each assembly put down on its spot
python projects/minimal/exec/run_sim.py env4 --decide search --viewer
# env5: cupboard with a sliding top board (left arm only) over two compartments (each arm reaches its own side):
#       lemon, plum in on their side; strawberry, tennis ball across via m1 / m2; peach out to r2; board shut at the end
python projects/minimal/exec/run_sim.py env5 --decide search --viewer
# the overnight model m3d2 (graph with the blocked relation: needs MINIMAL_BLOCKED=1)
MINIMAL_BLOCKED=1 python projects/minimal/exec/run_sim.py env5 --run m3d2 --decide search --viewer
```

Times of 2026-11-17 evening (search, real time, no disturbances, headless, sim seconds; env1 / env2 after the
banana grasp, tray drop and handle-grasp fixes):

| | m2 | m3d2 |
|---|---|---|
| env1 | 74.1 | 78.2 |
| env2 | 75.6 | 77.3 |
| env3 | FAIL (lid closed with the jar in the drawer: springs back) | FAIL (same) |
| env4 | 46.5 | 49.4 |
| env5 | FAIL (a grasp at m1 / m2 blocked by the other hand) | 94.1 |

Stored CP-SAT plans (`--plan`): env4 44.9 s SUCCESS; env5 FAIL (the right hand stays at m1 where it released the
ball, the left cannot grasp it).

Options: `--lockstep`; `--run m1` (another model in projects/minimal/out/); `--plan` (the stored CP-SAT plan instead
of the GNN, to check the scene and the executor); `all` instead of the env name (all scenes, headless);
`--decide greedy|mask|search` (below); real time only: `--conflict moves|strict`, `--early`, `--perturb`,
`--no-preempt`, `--debug` (below).

### Real-time options

- `--conflict moves` (default): a free arm's action waits for the other arm's running action only if one of them
  moves what the other moves or uses (e.g. a release into the drawer waits while the drawer is turned). `strict` is
  the old rule (any shared object), which also made the two grasps of the tray handles and the two releases into
  the tray run one after the other: env1 88.1 -> 86.7 s, env2 84.6 -> 81.2 s, env4 unchanged.
- `--early` (off): a free arm the network keeps waiting starts its part of the next joint step. On env2 it starts
  the left arm 3.5 s sooner, but the right arm is on the critical path, so the run gets slower (83.7 s).
- `--debug`: at every event, print the hands' measured / commanded poses and the node's position.

### Disturbances (`--perturb`, real time, env1 / env2 / env5; projects/minimal/exec/disturb.py)

`drop-move` (the carried object falls halfway to its target), `drop-place` (it falls 12 cm before its goal),
`displace` (while an arm reaches for it, the object is moved to the other arm's side); `all` = the three in one run.
The object's resting place becomes a new region (`p1`, `p2`, ...; reached by the arm(s) on that side) and the policy
goes on from there.

```bash
python projects/minimal/exec/run_sim.py env5 --decide search --perturb all --viewer
python projects/minimal/exec/run_sim.py env1 --decide search --perturb drop-move --viewer
```

A running action is preempted as soon as its assumption breaks (checked every 0.05 s): a carrying move whose object
has been out of the hand (no finger contact) for 0.15 s, a move / grasp whose object moved more than 4 cm. The hand
stops where it is (at no node) and the policy decides from the new state (`--no-preempt`: noticed only when the
action ends).

The disturbance times measured earlier on 2026-11-17 (all SUCCESS with m2) used the shared-workspace rules that are
removed now; after the removal env2 `--perturb all` fails at 20 s (the right hand pushes the tray off spot-l).

### Masking + prior-guided search (`--decide search`)

The best runtime variant on the unlock / held-out sets (tests/eval_large.py mode `search`, tests/prior_search.py):
at each joint decision a breadth-first search to depth 3 over the top 3 prior steps per node, with an exact goal
check; states already visited in the episode are pruned; with no goal within depth 3 it takes the top prior step not
yet visited (masking). No value head. In real-time mode a single free arm's step uses masking only (the search is
over joint steps). `--decide mask` is masking alone; `greedy` is the default. On env1, env2 and env4 it takes the
same steps as greedy (these tasks are in the training distribution); it matters on the unlock / held-out sets.

```bash
python projects/minimal/exec/run_sim.py env2 --decide search --viewer
python projects/minimal/exec/run_sim.py env2 --decide search --lockstep --viewer
```

### Drawer running example of the paper (`drawer`, scene env5_drawer_example), state after two joint steps

```bash
python projects/minimal/exec/snapshot_drawer.py --viewer       # -> figures/drawer_two_steps.png
```

env3 (jar into the drawer): its stored CP-SAT plan now succeeds (`--plan`, 63.5 s); the policy has not been tried.

## Older runners (projects/alphabi, optimality_benchmark scenes; the old env2 / env3 were deleted on 2026-11-12)

Environment (every command below):

```bash
cd ~/longhoribiman_ws
source ~/.venvs/armos_ws/bin/activate
```

All GNN (BC policy) runs use the real-time runner `realtime_view.py`. It has a 10 Hz monitor, moves that track
moving objects, preemption, and independent arms (an arm that finishes gets its next action at once). With
`--viewer` the simulation runs at wall-clock speed. Useful options:
- `--lockstep`: both arms start and end each joint step together.
- `--hold 2`: pauses 2 s after a perturbation so you can see it.

## No disturbance (env1)

```bash
python projects/alphabi/exec/realtime_view.py env1 --viewer
```

## Handover fails: bar dropped at the handover point, tray nudged before the pick-up

```bash
python projects/alphabi/exec/realtime_view.py env1 --viewer --hold 2 --perturb hand-at,right,mid:drop:h --perturb hand-at,right,handle-r:nudge:tray:0.03,-0.02,8
```

## Red block rolls out of its region

```bash
python projects/alphabi/exec/realtime_view.py env1 --viewer --slide "move(left, pick-l)|p|0,0.08|2"
```

## Red block nudged within its region: the arm follows it

```bash
python projects/alphabi/exec/realtime_view.py env1 --viewer --slide "move(left, pick-l)|p|0,0.025|1.5"
```

## Bar slips out of the hand while it is being carried (online switch 1.7 s after the slip)

```bash
python projects/alphabi/exec/realtime_view.py env1 --viewer --disturb "slip|h|0.30"
```

## Lockstep, for comparison (both arms wait for each other every step)

```bash
python projects/alphabi/exec/realtime_view.py env1 --viewer --lockstep
```

## Planners, not the GNN (for comparison; these do not run in realtime_view)

```bash
# Z3 planner with replanning, same handover failure
python projects/alphabi/exec/replan.py env1 --viewer --hold 2 --perturb hand-at,right,mid:drop:h --perturb hand-at,right,handle-r:nudge:tray:0.03,-0.02,8
# CP-SAT optimal plans
python projects/alphabi/exec/view_cpsat.py env1 --viewer --plan projects/alphabi/exec/out/view/env1_long_horizon.json
# Z3 optimal plans on env4 / env5 (towers and bridge, insertion and lid; the GNN's model does not cover these yet)
python sim/scripts/run_pddl_plan.py env4 --viewer
python sim/scripts/run_pddl_plan.py env5 --viewer
```
