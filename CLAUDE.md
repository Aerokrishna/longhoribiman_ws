# longhoribiman_ws

Research workspace: goal-conditioned bimanual planning. Two Franka arms; a GNN policy (**m3d4**) over a symbolic scene
graph, distilled from a CP-SAT teacher. Simulated in MuJoCo; a real-robot demo is under way.

**If you are on the Jetson Thor (the robot machine), read [THOR.md](THOR.md) first.** It covers the real-robot
package `ros/gnn_demo_ros`: what to configure, how to test and bring it up, and what not to change.

Map:
- `projects/minimal/`: the current GNN stack and its docs (`docs/`, start with `README.md`).
- `ros/gnn_demo_ros/`: the ROS 2 package for the basket demo. It runs an offline m3d4 plan with taught poses.
- `sim/`: MuJoCo scenes and the skills.
- `memory/`: the dated research log (`README.md` = index).
- `literature/` and `*.tex`: papers and drafts.
- Older models: `projects/{alphabi,cpsat,maple,z3_smt,search_based,common}`.

**Not in git:** training data and run outputs (`projects/*/data`, `projects/*/out`, except
`projects/minimal/out/m3d4/model.pt`) and the generated scenes (`sim/envs/gen`).

Standing rules from the user:
- Coordination behaviour must be **learned** from experience. Do not add executor rules, hand-coded actions or
  preferences for it.
- No fixed duration tables: time comes only from simulation experience.
- Robot skills use no impedance control.
