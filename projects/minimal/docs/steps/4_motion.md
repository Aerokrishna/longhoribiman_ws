# Motion: from a symbolic step to continuous parameters

Code: [exec/sim_exec.py](../../exec/sim_exec.py) (executor), [exec/run_sim.py](../../exec/run_sim.py) (closed loop),
[exec/envs.py](../../exec/envs.py) (the symbolic tasks of the MuJoCo scenes).

None of the continuous parameters come from the GNN or the teacher. The policy outputs only a symbolic step, for
example `turn(left, drawer handle, open pose)`. The executor turns it into numbers.

## 1. Where the numbers come from

| Source | What it gives |
|---|---|
| **Per-scene binding file** (`sim/envs/ycb_benchmark/<scene>.bind.json`, written by `sim/tools/build_ycb_envs.py`) | ties every symbolic node to a MuJoCo site or body; hand-made geometry: one grasp per object, the drawer's opening direction and travel, the lid's opening angle and pivot point, container boxes, drop points |
| **Live scene**, read when each primitive starts | object poses, joint positions, the hand's current pose |
| **Fixed constants** (top of `sim_exec.py`) | hover height (15 cm), approach speed (8 cm/s), clearances |

## 2. Each primitive

| Primitive | How the continuous parameters are chosen |
|---|---|
| **move(arm, node)** | The node's site in the scene gives the target. Holding an object: place it 15 cm above where that object will go at the node. Empty hand: the pre-grasp above the object standing there, or in front of a grasp point, or 15 cm above the site. It rises straight up first, then moves over. If the other hand is going to the same place, it waits 15 cm higher. |
| **grasp(arm, object)** | The hard-coded grasp in the binding file: top-down through the centre for a fruit, a bar grasp near the arm's end for the banana, a side grasp for the jar, a handle offset, a peg 2 cm above its middle. Approach from 15 cm above at 8 cm/s, then close. |
| **grasp(arm, grasp point)** | The grasp point's site. A drawer bar is grasped from the front with a 10 cm approach; a lid knob is pinched top-down. |
| **release(arm, region)** | `place_point`: a surface site plus the object's resting height plus 5 mm. A tray: the first free drop point on this arm's half. A jar: just above the rim. A drawer: onto its floor, at its opened position. |
| **insert(arm, slot)** | The slot's site. Hover, go to 4.5 cm above the slot, push 5.1 cm down, then weld the part in place. |
| **push(arm, object, region)** | **Direction**: the straight line between the start region's site and the target region's site, kept horizontal. **Start**: behind the object by its half-size along that line plus 2.5 cm, fingers closed. **Distance**: the distance between the two sites plus 3 cm, stopping early once the object reaches the target. |
| **turn, prismatic (drawer)** | **How far**: 95% of the drawer's travel from the binding file (24 cm in env3), minus how far it is open now; closing goes back to 0. **Direction**: `open_dir` from the binding file. The hand moves in a straight line along that axis. |
| **turn, revolute / screw (lid, door)** | **Angle**: the target angle from the binding file (`open`, for example 1.5708 rad = 90°), minus the current joint angle. **Axis**: vertical (world z), through the `pivot` site. **Radius**: not a parameter. It is simply the distance from the grasped point to the pivot, so the hand moves on a circle of that radius. |
| **carry(both arms, object, region)** | Lift 15 cm; move over the target spot keeping the base 6 cm above it; lower to 4 mm above the spot. Both arms move together, keeping their relative pose. |
| **handover(giver, receiver, point)** | The handover point is the `mid` site. The giver brings the object's centre there. The receiver takes a fruit from the side, tilted 25°, with the gripper only 92% open. |
| **letgo(arm)** | Open the gripper. For a drawer bar, back out 10 cm. Then rise 15 cm. |
| **hold(arm)** | Nothing: the arm keeps its current pose. |

## 3. The reverse direction: scene → symbols (`observe`)

After each primitive the scene is read back into a symbolic state:

| Symbol | Read from the scene as |
|---|---|
| `hold` | both fingers of the arm touch the object (or the grasp point's body, with the hand within 5 cm of its site) |
| `loc` of an object | inside a container's box, in a slot (welded, or within its tolerance), or on a surface (within its radius, at resting height); none of these: the object is "at no place" |
| `loc` of a two-arm object | at a spot if its centre is within 6 cm of the spot; lifted if its base is 3 cm above the table |
| joint pose | open if the joint is more than halfway to its open value, else closed |
| `at` | taken from the predicted state (hands are not disturbed in the sim) |

## 4. Limits

- **Hand-authored per scene.** There are 4 binding files, one grasp per object, and a fixed drawer travel and lid
  angle. Nothing is chosen or optimised: no grasp planner, no placement search, no articulation estimation.
- **The symbolic screw is not a real screw.** In env3 the jar lid is a hinge, opened by a 90° rotation about a
  vertical pivot.
- **Rotation axis is assumed vertical.** A door with a horizontal hinge (an oven) is not supported, and no sim scene
  has a door, although the task generator makes "door" tasks.
- **Push is one straight line** between two sites, with no curved pushes or replanning mid-push.
- **No motion planning or collision checking in this layer.** The executor only computes target poses for the hand.
  How they are reached is up to the controllers in `sim/skills` (not reviewed here).

## 5. Upgrades (for the paper)

A reviewer will see this layer as the weak link. The practical upgrades:

- **Articulation**: estimate the axis, pivot and range from perception instead of the binding file.
- **Grasps**: use a grasp planner instead of one hard-coded grasp per object.
- **Placement**: sample a free placement pose inside the region.
- **Feasibility**: check each target pose with IK and collision checking. The same check should then supply the
  **reach** flags to `legal` (see [3_gnn.md](3_gnn.md) section 7), which is item B7 in
  [why_RAL.md](../../../../literature/ideas/why_RAL.md).
