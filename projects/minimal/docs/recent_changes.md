# Recent changes (2026-11-17): YCB executor and runner

What is in the code now, after the clean-up of 2026-11-17 evening (user: keep the async behaviour and env5, remove
the shared-workspace padding, the motion planning and the executor fixes made for m3d2). Code: exec/run_sim.py
(runner), exec/sim_exec.py (executor), exec/disturb.py (disturbances), sim/tools/build_ycb_envs.py (scenes),
exec/envs.py (tasks).

## 1. Async (real-time) behaviour (kept)

1. **Conflict rule "moves vs uses"** (`--conflict moves`, default; `strict` = old rule): two actions on the same
   object may run together unless one moves what the other moves or uses. Why: the old rule (any shared object)
   serialized the two tray-handle grasps and the two releases into the tray (env1 88.1 -> 86.7 s, env2 84.6 -> 81.2 s).
2. **A move toward a shut gated region does not "use" the gate** (it only goes above): the other arm may open the
   drawer meanwhile. Why: env1's right arm waited to open the drawer (78.1 -> 74.7 s).
3. **Parallel handover:** the receiver opens and moves to a pre-pose while the giver carries the object. Why: the
   receiver used to start only after the giver arrived (handover 10.6 -> 9.2 s).
4. **`--early` (off):** a free arm starts its part of the next joint step early. Tried; made env2 slower, so off.
5. **Preemption** (default on, `--no-preempt`): every 0.05 s, a carrying move whose object is out of the hand
   (no finger contact) for 0.15 s, or a move / grasp whose object moved > 4 cm, stops at once; the hand is "at no
   node" and the policy decides again. Why: a drop or displacement should be noticed immediately.
6. **Disturbances** (`--perturb drop-move|drop-place|displace|all`, exec/disturb.py) for env1 / env2 / env5. Why: to
   test recovery.
7. **New region where a disturbed object rests** (p1, p2, ...; reached by the arm(s) on that side; task and graph
   rebuilt; waits until the object settles). Why: otherwise a dropped object is "at no place" and the run fails.
8. **A retried grasp opens the gripper first.** Why: after a failed close the fingers stayed shut and every retry
   landed on the handle.
9. **`--debug`:** hand / target positions printed at every event (diagnosis).

10. **A grasp of one handle of a two-arm object waits while the other arm still moves to a handle of the same
    object** (`_pinch_shift` in the conflict rule). Why: m3d2 in env1 grasped tray-gr while the left was still on
    its way to tray-gl; the pinch shifted the tray 2 cm, the left grasped it skewed and the carry tilted the tray (3
    failed carries). env1 m3d2 96.8 -> 78.2 s.

## Scene / grasp changes (2026-11-17 evening)

- **Banana grasp square to its local direction at the grip point** (bind `axes`, from the mesh, `bar_axes` in
  build_ycb_envs.py; Scene.grasp). Why: the banana is curved; at the grip point (4.5 cm from its middle) it runs
  20 deg off its long axis, so the fingers closed at an angle and turned the banana ~19 deg; the handover and the
  placing at lg then worked with a rotated banana (m3d2 env1: placing preempted, retried).
- **Tray drop points: the inner one first** (near the centre), the outer one (next to the end wall) second. Why: a
  single fruit (env1's lemon) lay against the end wall the hand pinches for the carry.

## 2. env5 (kept, the raw implementation)

- **env5_sliding_shelf:** a low cupboard (sim/tools/build_ycb_envs.py `Scene.cupboard`) whose top board slides
  along +y on a slide joint (symbolically prismatic) and gates two compartments, `shelf-l` (left arm only) and
  `shelf-r` (right arm only), two places each; the handle `shelf-h` is a fin in the middle of the board, pinched
  top-down with the fingers along x, left arm only. Two shared table spots m1, m2, no handover point. Items: lemon
  l1 -> shelf-l, plum r1 -> shelf-r, strawberry l2 -> shelf-r, tennis ball r2 -> shelf-l, peach shelf-l -> r2; the
  board starts and ends shut. CP-SAT plan: 22 joint steps (exec/plans/env5.json).
- **Why these details:** the right arm got stuck reaching into the far compartment (each arm its own compartment);
  with the fin at the board's end / pinched along y the left wrist could not reach the handover pose afterwards; the
  pear slipped and the apple was too wide to receive in a handover (YCB tennis ball instead); with m1 as the only
  shared spot the policy deadlocked (m1 and m2).
- **Executor support:** a compartment region has places (`drops` in the bind), filled first free, the arm's own side
  first; objects into a compartment are put on its floor like the drawer.
- The paper's drawer running example is kept as `drawer` (scene env5_drawer_example; exec/snapshot_drawer.py).

## Removed on 2026-11-17 (user)

- **Async:** the posture reset (home joints after a stuck failure) and `--eager`.
- **Shared-workspace padding:** waiting beside a full region (FULL_ASIDE), the lift of a hand that just picked
  before the other puts there, backing out when the other arm comes to take what a hand released, the "acting arm
  never backs out" guard, claimed compartment places, the one-place-region rule (`runnable`, `_place`), the
  crossing rule, moving an idle hand aside (`idle_in_way`, IDLE_SEP), the side-held fruit placing (levelled / rolled
  hand, high drop, pitch-down release). In_the_way / backout are back to: an idle hand still at what it released
  backs out when the other arm moves that thing.
- **Motion planning (all):** exec/kin.py, exec/motion.py, `--motion`, the collision monitor, make-way, reach = false
  on unreachable, kinematics_plan.md (copies in the session scratchpad only). To be planned again from scratch.
  The `ompl` pip package is still installed in the armos venv. env4's socket handles are back to 10 cm.
- **Executor fixes for m3d2:** hold detection by gripper / grasp offset (`in_hand`, `grasp_offset`), preemption by
  distance, table-only new regions, lifting a hand to free a wedged object, the push-path guard, lg's 8 cm radius.

Known issues these fixes addressed (still open after the removal): the banana carry is preempted falsely (finger
contact flickers), a hand that has let go of the drawer bar is still seen holding it, a closed hand "holds" an
object it touches next to what it grasped, an empty-hand move to the sugar box at its goal crashes (no push path),
an object wedged in an open hand ends the run, a placed banana can be "at no place" on lg.

Sanity runs after the removal (m2, Cartesian moves): env4 plan SUCCESS 44.9 s; **env5 plan FAIL** (step 5: the
right hand still sits at m1 where it released the ball, the left cannot grasp it; this was the "back out when the
other arm comes to take it" rule); **env2 with all disturbances FAIL** at 20 s (the right hand's move into the tray
pushes the tray off spot-l; with the padding this run succeeded, 79.9 s).
