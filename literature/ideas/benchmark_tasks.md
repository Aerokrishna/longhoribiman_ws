# Benchmark suite: 20 bimanual long-horizon tasks

Goal: each task tests open problems from [open_problems_bimanual.md](open_problems_bimanual.md) (numbers A1–D21 refer to its §4). Classical TAMP papers ([0_tasks_in_papers.md](0_tasks_in_papers.md)) test none of: hold / support, joint carry, push, tool use, insertion under coupling, recovery.

Tasks come from published benchmarks, so a reviewer recognises them and VLA baselines exist. Every task is also run under the disturbance protocol below; no source benchmark does this for bimanual long-horizon tasks.

## Sources

| Benchmark | Sim | Tasks | Why use it |
|---|---|---|---|
| DuoBench (2606.11901, Jun 2026) | MuJoCo, FR3 Duo (Menagerie), pip `duobench` | 11, stage-wise progress | Closest to our sim (MuJoCo + Franka); 4 coordination categories; ACT / π0.5 / X-VLA ≤ 13% overall |
| BiCoord (2604.05831, Apr 2026) | RoboTwin 2.0 (SAPIEN) | 18, avg 4.27 stages | Long-horizon tightly coupled; STI / SMP coordination metrics; π0 46% avg |
| PerAct² / RLBench2 | CoppeliaSim → **already in sim/** | 13 | Standard bimanual; articulated objects |
| RoboEval | mojo → **already in sim/** | 9 | Position / orientation variants (generalisation) |
| RoboTwin 2.0 (2506.18088) | SAPIEN | 50 | Domain randomisation (clutter, table height, lighting, 731 objects); RoboRecover built on it |
| robosuite / robomimic, DexMimicGen | MuJoCo | TwoArm*, Transport, Threading, Piece Assembly | Classic long-horizon bimanual Panda tasks |
| ALOHA sim | MuJoCo | Insertion, Transfer cube | Contact-rich reference (ACT, SViP) |
| Wan et al. (2510.25634, NVIDIA) | IsaacLab | objects-in-bin | Closest prior work: RL skills + Transformer scheduler; 5 skills, 1 task, no recovery |
| Which Hand Was Late? (2610.37533) | ManiSkill3, dual Panda | tool-mediated lock | Only bimanual benchmark with scripted fault injection (timing, force, slip) |
| RoboRecover (2609.28952) | RoboTwin + LIBERO | 2000 recovery scenarios | Recovery protocol: replay action prefix to a deviation state |
| DualTHOR (2506.16012) | AI2-THOR, humanoids | dual-arm-essential tasks | Stochastic action outcomes (broken, locked, stuck, spill) |

Skipped: BEHAVIOR-1K Challenge and BiGym (mobile base, navigation dominates); Ball-Maze (continuous closed-loop tilt, not a silo sequence).

## The 20 tasks

✓ = scene already in `sim/envs`. Baseline = best published success rate of a learned policy (shows the task is hard).

### Asymmetric support: one arm enables the other (A1, A2, A5)

| # | Task (source) | What the arms do | Silos | Disturbance | Baseline |
|---|---|---|---|---|---|
| 1 | Hinge-Chest (DuoBench) | L opens lid and holds it; R picks box, inserts into chest; L closes lid | σ1 σ3 σ8 σ6 σ7 | lid slips shut mid-insert; box displaced | 0% |
| 2 | put_bottle_in_fridge ✓ (PerAct²) ≈ Spring-Door (DuoBench) | L opens spring-loaded door and holds against spring; R places bottle | σ8 σ6 σ1 σ3 | door pulled from hand; bottle dropped near door | 37% |
| 3 | coordinated_put_item_in_drawer ✓ (PerAct²), extended | open → hold → place → close; role swap if item is on the other side | σ8 σ6 σ1 σ3 | item moved to the other arm's side (role swap) | — |
| 4 | sweep_to_dustpan ✓ (PerAct²) ≈ Sweep Block (BiCoord) | L holds dustpan flush; R sweeps with broom (tool) | σ3 σ6 σ9 | debris misses pan; dustpan nudged | 91% (BiCoord) |

### Joint carry and phase sync (A4, A5)

| # | Task | What the arms do | Silos | Disturbance | Baseline |
|---|---|---|---|---|---|
| 5 | lift_pot ✓ → Carry-Pot (RoboEval / DuoBench) ≈ Exchange Pots (BiCoord) | simultaneous handle grasp, closed-chain carry to stove | σ2 σ3 σ4 | one handle grasp slips; stove target moved | 44% |
| 6 | take_tray_out_of_oven ✓ (PerAct²) | open oven door, hold, slide tray out, two-hand lift | σ8 σ6 σ9 σ2 σ4 | door swings back; tray half out | — |
| 7 | Block-Balance (DuoBench) | place beam on cube; both place blocks at once and retract | σ1 σ3 σ2 | one block pre-placed (asymmetric load) | 0% |
| 8 | Pour-Marbles (DuoBench), 6 stages | both lift cups, align, pour, place back | σ2 σ4 σ8 | cup knocked over before pour | 0% |

### Role allocation, handover, long-horizon rearrangement (A1, B8)

| # | Task | What the arms do | Silos | Disturbance | Baseline |
|---|---|---|---|---|---|
| 9 | Transfer-Gate (DuoBench) | box must pass through a gate, so a handover is forced by geometry | σ1 σ3 σ5 | gate moved, so handover becomes unnecessary (opportunism C19) | 39% |
| 10 | Transfer-Reorient (DuoBench) | R hands peg to L in the orientation needed; L inserts in socket | σ5 σ7 | peg dropped during handover | 1% |
| 11 | Divide Block Tower (BiCoord) | unstack, sort blocks to sides by colour / order | σ1 σ3 σ5 | block removed or recoloured mid-task | 9% |
| 12 | Build Tower / Bridge (BiCoord) ≈ Pan FT/MT, Chen Lego Bridge; env4 ✓ | stack to goal order; bridge needs one arm to hold while other places | σ1 σ3 σ5 σ6 | tower knocked; block slips | 0% |
| 13 | Two-arm Transport (robomimic) | clear trash from target bin; pick item from far bin, hand over, place | σ1 σ3 σ5 | item dropped between arms | — |

### Non-prehensile, side effects (A6)

| # | Task | What the arms do | Silos | Disturbance | Baseline |
|---|---|---|---|---|---|
| 14 | Bulky objects into bin (Wan et al. 2025) | objects too big for one hand: push to centre, bimanual rotate, bimanual pick-place | σ9 σ2 σ4 | object pushed past centre; bin shifted (as env3 bin shift) | head-to-head with closest prior |
| 15 | drag_over_and_lift_tray ✓ (RoboEval) | slide tray to the edge (no grasp possible), then two-hand lift | σ9 σ2 σ3 σ4 | tray pushed back mid-drag | — |

### Contact-rich (A5, C14)

| # | Task | What the arms do | Silos | Disturbance | Baseline |
|---|---|---|---|---|---|
| 16 | Join-Blocks (DuoBench) | both grasp blocks, join in air, attach to peg | σ2 σ4 σ7 | half-inserted joint; misalignment | 25% |
| 17 | coordinated_close_jar ✓ (PerAct²) / rotate_valve ✓ (RoboEval) | L holds jar against torque; R screws lid about pivot | σ6 σ8 | jar rotates in hand (hold too weak) | — |
| 18 | Bimanual insertion (ALOHA sim, SViP); env5_insert_lid ✓ | both pick peg and socket, align, insert | σ2 σ7 σ4 | peg slips in grasp; socket displaced | ACT 44%, SViP 100% ID / 88% OOD (SViP sim) |
| 19 | Three-Piece Assembly (DexMimicGen, bimanual Panda) | handover to reorient, then 2 sequential insertions | σ5 σ7 σ6 | first piece knocked out | 81% (DexMimicGen data) |

### Recovery from coupled failures (C13–C16)

| # | Task | What the arms do | Silos | Disturbance | Baseline |
|---|---|---|---|---|---|
| 20 | Tool-mediated lock (Which Hand Was Late?) | L inserts and turns key-tool; R pushes door during the turn | σ7 σ8 σ9 σ6 | their 5 faults: short insertion, off-axis, under-turn, shallow push, one arm late; tool cam-out | repair 297/386 with their diagnoser |

## Coverage

| Open problem | Tasks |
|---|---|
| A1 interaction-type choice | 3, 9, 11, 12, 14 |
| A2 conditional feasibility | 1, 2, 6, 9, 15 |
| A4 temporal coupling | 5, 7, 8, 16, 20 |
| A5 spatial coupling / holding forces | 1, 2, 5, 6, 16, 17, 18 |
| A6 side effects (push, tool) | 4, 6, 14, 15 |
| B7–B8 generalisation | all, via splits below |
| C13–C19 recovery | all, via protocol below; 20 is recovery-specific |

## Protocols applied to every task

**Disturbances (D20).** Three sources, all already expressible in `perturb.py` or close to it:
- Scripted at a stage boundary, each task's column above (drop, slip, shift, removal).
- RoboRecover deviation types: Wrong Target, Wrong Pose, Stage Rollback (lost grasp / undone sub-goal), Scene Change. Reached by replaying an action prefix, so every method sees the same state.
- DualTHOR-style stochastic outcomes: each silo call fails with probability p ∈ {0, 0.2, 0.5} (grasp miss, door stays locked, joint stuck).

**Generalisation splits (B7, B8, B12).**
- Pose: RoboEval Position / Orientation / PositionAndOrientation variants.
- Objects: held-out shapes and sizes (RoboTwin-OD categories) for tasks 5, 11, 14, 16.
- Layout: arm base distance and table height (RoboTwin randomisation), and reach changes (env3 bin shift).
- Task: train the policy on a subset of tasks, test on held-out tasks that reuse the same silos.

**Metrics (D21).** Success; stage-wise success (BiCoord SSR, DuoBench p_final); recovery rate after a disturbance; decisions to recover; decision latency; makespan and arm idle time; BiCoord STI / SMP to show the arms actually coordinate.

## Baselines

- Classical: Z3 SMT and CP-SAT (our implementations, open-loop + replan), on the tasks they can express (9–13, partly 3).
- Learned flat: ACT, DP, π0 / π0.5 (published numbers on DuoBench / BiCoord tasks).
- Hierarchical: Wan et al. 2025 scheduler on task 14; SViP on task 18.

## Porting cost

- Already in sim/: 2, 3, 4, 5, 6, 12, 15, 17, 18.
- MuJoCo, import directly: DuoBench 1, 7, 8, 9, 10, 16; robomimic 13; DexMimicGen 19.
- Other simulators, rebuild in MuJoCo: BiCoord 11 (SAPIEN, use the PerAct² importer pattern); Wan 14 (IsaacLab); lock 20 (ManiSkill3, PartNet-Mobility cabinet).

---

# Set 2: 20 long-horizon, contact-heavy tasks (assembly + composites of set 1)

Contact column: **ins** insertion, **scr** screw / twist, **hold-F** holding against a force, **slide** sliding contact, **press** press / snap fit.

## Assembly sources

| Benchmark | Sim | Content | Use |
|---|---|---|---|
| Fabrica (2506.05168, CoRL 2025 best paper) | Isaac Gym (RL), RedMax (planning); assets at github.com/yunshengtian/Fabrica | 7 assemblies: Beam 5, Plumber Block 5, Car 6, Gamepad 6, Cooling Manifold 7, Duct 8, Stool 9 parts; top-down and sideways insertion | One arm inserts, the other holds the sub-assembly; roles switch by handover or holding regrasp. Recovery = human intervention after 3 failed inserts (0 interventions: 15% multi-step success) |
| RoCo Challenge (2603.15469, AAAI 2026) | Isaac Sim, Galaxea R1 Lite | Planetary gearbox: 3 planets → sun → ring; T2 resume from partial state; T3 sun gear wrongly placed on a planet | Only assembly benchmark with an error-recovery track. Best sim score 0.126 |
| Manual2Skill++ (2510.16344) | Isaac Lab | Shoe Shelf 4 parts / 11 ops, Chair 6 / 22, LEGO Person 9 / 8, Plane 11 / 12; mortise-tenon, dowels, screws | Screws modelled as rotate-then-translate joints. Dual-arm not stated |
| BiAssemble (2506.06221) | SAPIEN, 2 Frankas | Fractured-part geometric reassembly | Both arms each hold a fragment and align in the air |

## Tasks

| # | Task | Built from | Stages (approx.) | Contact | Bimanual pattern | Disturbance |
|---|---|---|---|---|---|---|
| L1 | Fabrica Beam (5 parts) | Fabrica | 10 | ins | hold sub-assembly + insert | part knocked out after insert |
| L2 | Fabrica Gamepad (6) | Fabrica | 12 | ins, press | hold + insert, holder swaps | holding grasp slips |
| L3 | Fabrica Cooling Manifold (7), sideways inserts | Fabrica | 14 | ins (sideways) | holder presents sub-assembly sideways | sub-assembly rotated in hand |
| L4 | Fabrica Stool (9) | Fabrica | 18 | ins | role swaps by handover | leg dropped on table |
| L5 | Planetary gearbox, from scratch | RoCo T1 | 10 | ins (gear mesh) | one aligns ring while other rotates to mesh | gear tooth jam (stuck half in) |
| L6 | Gearbox, resume from partial state | RoCo T2 | 6 | ins | as L5 | start mid-plan (C16) |
| L7 | Gearbox, wrong part placed | RoCo T3 | 8 | ins | remove wrong gear, continue | sun gear on planet (C14) |
| L8 | Shoe shelf (4 boards, 11 joints) | Manual2Skill++ | 22 | ins, scr | hold board vertical (hold-F) while other inserts dowels and screws | board tips; screw half-turned |
| L9 | Chair (6 parts, 22 joints) | Manual2Skill++ | 40 | ins, scr | hold frame, insert legs, screw | leg pulled out |
| L10 | Nut on bolt, many turns | robosuite NutAssembly, bimanualised (made up) | 4 + 3 per turn | scr, hold-F | one holds bolt against torque; other regrasps and turns repeatedly | nut cross-threaded; bolt rotates in hand |
| L11 | Fractured bowl reassembly | BiAssemble | 6 | press, slide | both hold fragments, align in air | fragment slips |
| L12 | Oven → counter → stove | set1 #6 + #5 + lid insert | 14 | hold-F, slide, ins | open/hold door, slide tray out, joint carry, lid on pot | tray half out; pot handle slip |
| L13 | Fridge restock from far side | #2 + #13 | 12 | hold-F | hold spring door; handover chain for items out of the inserting arm's reach | door pulled shut; bottle dropped |
| L14 | Assemble, then store | #19 + #3 | 14 | ins, slide | 3-piece assembly, then open/hold drawer, place, close | first piece knocked out |
| L15 | Pack chest with many items | #1 + BiCoord Collect Pens | 4 + 2 per item | hold-F, ins | lid held throughout while other arm packs; holder swaps when tired/blocked | lid drops; item lands on rim |
| L16 | Unscrew jar, fill, close | #17 (reversed) + #8 + #17 | 12 | scr, hold-F | hold jar, unscrew lid, pour from cup, re-screw | jar rotates; spill |
| L17 | Tower → bridge → balanced beam | #12 + #7 | 16 | press | dismantle tower, build bridge (hold while placing), place beam with simultaneous release | tower knocked mid-way |
| L18 | Unlock → open → retrieve → bin | #20 + #2 + #13 | 14 | ins, scr, hold-F | key-tool turn + push, hold door, retrieve, handover, bin | one arm late on the turn; tool cam-out |
| L19 | Peg board via reorienting handovers | #10 ×3 | 15 | ins | each peg handed over in the orientation the inserter needs | peg dropped in handover |
| L20 | Set the table via a tray | PerAct² set_the_table ✓ + #15 | 14 | slide | load tray, slide to edge, joint lift and carry, unload | cup tips on tray during carry |

Sim notes: Fabrica and Manual2Skill++ tolerances need MuJoCo SDF / convex-decomposed collision, or slightly enlarged clearance. Gear mesh can be replaced by keyed cylinders with a rotation search (σ8 wiggle) if tooth contact is too costly.

---

# Set 3: 20 strategy-discovery tasks

Each task is built so that one non-obvious bimanual strategy is better than the plan a classical TAMP planner or a flat VLA would produce. The policy is **not** given the strategy, only the goal and the silos.

Two variants of every task:
- **forced**: the obvious plan is infeasible (out of reach, no free spot), so success needs the strategy;
- **optional**: the obvious plan works but is slower, so we measure whether the strategy is chosen.

Metrics: strategy-discovery rate (optional variant), success (forced variant), steps / makespan saved vs the obvious plan.

## 1. Push the container to the items, not the items to the container

| # | Task (made up) | Obvious plan | Target strategy | Silos |
|---|---|---|---|---|
| S1 | Basket on the left; 4 items reachable only by R | R → handover ×4 → L places | L pushes basket into R's reach, R drops all 4 directly | σ9, σ1, σ3 |
| S2 | Bin on a sliding tray, items scattered on both sides | each arm picks, handovers for the far items | slide the tray between arms in phases; each arm fills from its side | σ9, σ3 |
| S3 | Container too heavy to lift, items far | infeasible (forced) | both arms push container (σ9 both) along the table, then load | σ9 (LR), σ3 |

## 2. Push a flat object to an edge or wall, then grasp

| # | Task | Obvious plan | Target strategy | Silos |
|---|---|---|---|---|
| S4 | Book lying flat in the middle of the table | no top grasp exists (forced) | R slides book over the table edge, L grasps the overhang | σ9, σ3 |
| S5 | Plate flat on table, no edge nearby | infeasible | L's hand is the wall: L holds still, R pushes plate against it until it tilts, then R grasps the raised rim | σ6, σ9, σ3 |
| S6 | Thin card against a wall (shelf back) | infeasible | R pushes card up the wall to tilt it, L pinches the raised edge | σ9, σ8, σ3 |

## 3. A hand as a temporary buffer

| # | Task | Obvious plan | Target strategy | Silos |
|---|---|---|---|---|
| S7 | Swap two objects in two slots, no free table spot | infeasible for monotone planners (forced) | L lifts A and holds it; R moves B into A's slot; L places A in B's slot | σ3, σ1, σ6 |
| S8 | Reorder a 3-block tower, no free spot | infeasible | each hand holds one block as buffer; stack in new order | σ3, σ6 |
| S9 | Cycle of 3 objects through 3 slots, 1 free spot far away | far buffer round trips | hold one in hand while the other arm rotates the remaining two | σ3, σ6 |

## 4. Choose where to hand over

| # | Task | Obvious plan | Target strategy | Silos (θ = handover pose) |
|---|---|---|---|---|
| S10 | Handover with an obstacle at the default handover point | fixed point fails (forced) | choose a pose above / around the obstacle | σ5(θ) |
| S11 | Receiver must insert the object next | fixed handover, receiver regrasps on the table | handover pose and grasp chosen so the receiver can insert directly | σ5(θ), σ7 |
| S12 | Handover vs place-and-pick on a shared surface | always in-air handover (giver waits for receiver) | place on shared spot when the receiver is busy, so neither arm waits | σ5 vs σ3+σ3 |

## 5. Clear an obstacle by pushing, instead of planning around it

| # | Task | Obvious plan | Target strategy | Silos |
|---|---|---|---|---|
| S13 | Target boxed in by 3 tall neighbours (Pan OP3/OP4) | pick and place each neighbour (3 extra pick-places) | one push sweeps the neighbours aside, other arm picks | σ9, σ3 |
| S14 | Obstacle in front of a drawer | pick obstacle, find a free spot, place | L pushes obstacle aside and holds it there while R opens the drawer | σ9, σ6, σ8 |
| S15 | Cluttered shelf, target at the back | remove items one by one | L sweeps front items to one side with the forearm/gripper, R reaches in | σ9, σ1, σ3 |

## 6. Use a long object to reach an item

| # | Task | Obvious plan | Target strategy | Silos |
|---|---|---|---|---|
| S16 | Item beyond both arms' reach, stick on the table | infeasible (forced) | grasp stick, pull item into reach (hook behind it), other arm grasps | σ3, σ9 (tool), σ3 |
| S17 | Item reachable only by L, goal reachable only by R, a spatula nearby | handover | L pushes item with the spatula into R's region; no handover | σ3, σ9 (tool) |
| S18 | Item under a low shelf (no vertical clearance for the hand) | infeasible | L lifts shelf edge / holds it (hold-F) while R pulls item out with a stick | σ6, σ3, σ9 (tool) |

## 7. Carry a container and hand it over

| # | Task | Obvious plan | Target strategy | Silos |
|---|---|---|---|---|
| S19 | 3 small items on L's side, goal shelf on R's side | 3 handovers | L carries a small basket, R puts items in it while it moves past, L hands the basket to R, R places it | σ3, σ1, σ5 (basket), σ3 |
| S20 | 5 items to move across the table, tray available | 5 handovers or 5 relays | load the tray with both arms, carry it (one-arm or joint carry), unload: tray as a batch carrier | σ3, σ4 or σ1, σ3 |

## What each set needs from the framework

- **Continuous object positions in the state.** Pushes (S1–S6, S13–S17) only make sense if reach is recomputed after an object moves; `state.rereach` already does this for the env3 bin shift. The node-based minimal model can't express "pushed 12 cm closer" or "overhanging the edge".
- **Tool-mediated push.** σ9 with a held tool: contact is between the tool and the object (S16–S18, set-1 #4).
- **Pivot against the environment or a hand.** S5 and S6 tilt an object against a fixed contact (the other hand, a wall); this is σ9 + σ8, and it may need its own silo.
- **A learned handover pose θ** (S10–S12), as proposed on 2026-11-03.
- **Training coverage.** The 2026-11-10 bin-shift runs show the GNN only uses strategies its teacher produced. Strategies come from the teacher (search over silos with continuous push targets), not from runtime masks.

## Closest prior work per strategy

- Push to make graspable / push to centre: Wan et al. 2025 (bimanual push, then pick). Single-arm push-grasp: many.
- Tool pull of an out-of-reach object: Toussaint RSS18 LGP (single arm, hook); Elliott 2016 (PR2).
- Hand as buffer, handover pose: none of the 10 reviewed TAMP papers (handover at fixed points; buffers only on the table, MODAP / SDAR).
- Carry a container across: none found.

---

# Coverage by the current policy (v1_r3, symbolic minimal model)

Sets 1 and 2 only; set 3 not assessed yet.

What v1_r3 covers:
- **Trained modules:** rearrange (surfaces, handover at `mid`, shared surfaces), tray (two-handed, items inside, lift), box (two-handed carry between spots), basket (pushable container), heavy (push along a path), self-closing drawer. Random compositions of 1–3 modules, ≤ 5 items. Tested on all six together (combo1 19/19) and 6–7 items (more1 23/23).
- **In the model but not in training:** insertion sites (capacity-1 places, σ7). The graph encodes them as "surface".
- **Not in the state:** object on object (`rests-on`, which is why env4 / env5 do not convert), poses and orientation, forces, continuous joint values, attachment of parts, tools.

✅ maps onto trained modules (a new combination at most) · ⚠️ expressible but not in training, or only part of the task expressible · ❌ needs a relation the state does not have

## Missing relations

| Code | Missing | Needed by |
|---|---|---|
| R1 | object resting on an object (stacks, base pieces) | 7, 11, 12, 19, L5, L7, L17 |
| R2 | attachment: parts join and then move as one | 16, 18, 19, L1–L4, L11, L14 |
| R3 | orientation: reorient, tilt, pour | 8, 10, 14, L16, L19 |
| R4 | tool use: a held object makes the contact | 4, 20, L18 |
| R5 | holding a free body against force (σ6 on something that is not a handle) | 4, 17, L8–L10, L16 |
| R6 | continuous joint / repeated turns (screw, valve, key) | 17, 20, L8–L10, L16, L18 |
| R7 | timing coupling: two actions must overlap or end together | 7, 20, L18 |
| R8 | a two-handed object inside an articulated place (spot gated by a door) | 6, L12 |

## Set 1

| # | Task | Verdict | Why |
|---|---|---|---|
| 1 | Hinge-Chest | ✅ | = drawer module: one arm holds the lid (handle), the other releases into the interior, lid must end closed; a revolute lid is still open/closed in the state |
| 2 | put_bottle_in_fridge / Spring-Door | ✅ | = spring drawer |
| 3 | put_item_in_drawer + role swap | ✅ | drawer + rearrange; sides are random in training |
| 4 | sweep_to_dustpan | ❌ R4, R5 | push needs an empty hand; holding the dustpan is not a handle hold |
| 5 | lift_pot → Carry-Pot | ✅ | = box module (two-handed carry spot to spot) |
| 6 | take_tray_out_of_oven | ❌ R8 | tray handles inside the oven would need gating by the door state; rest is drawer + tray |
| 7 | Block-Balance | ❌ R1, R7 | beam on cube; blocks placed together |
| 8 | Pour-Marbles | ❌ R3 | pouring |
| 9 | Transfer-Gate | ✅ | the gate is only reach facts; forced handover = rearrange |
| 10 | Transfer-Reorient | ⚠️ R3 | handover then release into a site: the symbolic plan is expressible, sites untrained; the orientation of the handover grasp is not in the state |
| 11 | Divide Block Tower | ❌ R1 | unstacking |
| 12 | Build Tower / Bridge | ❌ R1 | env4 already fails to convert |
| 13 | Two-arm Transport (robomimic) | ✅ | rearrange + containers + handover; the start bin's lid as an articulated part |
| 14 | Bulky objects into bin (Wan) | ⚠️ R3 | push (heavy) and two-handed carry are trained, but carrying a two-handed object *into* a bin and the bimanual rotate are not |
| 15 | drag_over_and_lift_tray | ⚠️ | pushing a two-handed object to another spot fits the push rule, but trays were never pushable in training |
| 16 | Join-Blocks | ❌ R2 | in-air join |
| 17 | close_jar / rotate_valve | ❌ R5, R6 | with the jar fixed it is a one-arm articulated task; the bimanual hold is not represented |
| 18 | Bimanual insertion (ALOHA) | ❌ R2 | two held objects joined in the air |
| 19 | Three-Piece Assembly | ❌ R1, R2 | the second piece's site exists only on the first piece |
| 20 | Tool-mediated lock | ❌ R4, R6, R7 | the key turn and the push must overlap |

## Set 2

| # | Task | Verdict | Why |
|---|---|---|---|
| L1–L4 | Fabrica Beam / Gamepad / Manifold / Stool | ❌ R2 (R3 sideways) | parts attach into a sub-assembly that one arm holds |
| L5 | Gearbox from scratch | ⚠️ R1 | planets and sun as sites on a fixed base are expressible (sites untrained); the ring over all of them is not; no "needs planets first" precedence |
| L6 | Gearbox from partial state | ⚠️ | same as L5 with a different initial state; resuming is natural for a state-based policy |
| L7 | Gearbox, wrong part placed | ❌ R1 | the sun gear lying on a planet |
| L8 | Shoe shelf | ❌ R2, R5, R6 | holding a board, dowels, screws |
| L9 | Chair | ❌ R2, R5, R6 | as L8 |
| L10 | Nut on bolt | ❌ R5, R6 | repeated turns against torque |
| L11 | Fractured bowl | ❌ R2 | |
| L12 | Oven → counter → stove | ❌ R8 | the pot carry part alone is ✅ (box) |
| L13 | Fridge restock from far side | ✅ | spring drawer + handovers (the kitchen / mix families) |
| L14 | Assemble, then store | ❌ R2 | the storing half is ✅ (drawer) |
| L15 | Pack chest with many items | ⚠️ | drawer interiors have capacity 1 in the model and in training; needs a capacity change and more items than the 7 tested |
| L16 | Unscrew jar, fill, close | ❌ R3, R5, R6 | |
| L17 | Tower → bridge → beam | ❌ R1, R7 | |
| L18 | Unlock → open → retrieve → bin | ❌ R4, R6, R7 | without the lock it is ✅ (spring drawer + handover + container) |
| L19 | Peg board via handovers | ⚠️ R3 | as task 10 ×3 |
| L20 | Set the table via a tray | ✅ | tray with items, carried to another spot, items taken out; sliding to the edge first would be ⚠️ as task 15 |

**Totals.** Set 1: 6 ✅, 3 ⚠️, 11 ❌. Set 2: 2 ✅, 5 ⚠️, 13 ❌.

**What blocks most:** R1 (stacking) and R2 (attachment), mostly in the assembly tasks; then R5 / R6 (holding against force, screwing).

**Even for ✅ tasks:**
- `reach`, push paths and handover points are still hand-written per scene (pddl_map);
- `silo_exec` has hard-coded motions per kind (a revolute lid or door needs the σ8 pivot path; a drawer is a straight pull);
- disturbances were not in the training data. Symbolic states after a drop are usually in-distribution, and env1–3 recoveries work, but there is no systematic test.
