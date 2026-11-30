# Gaps in classical bimanual planning, and what learned behaviour can add

Source: full-text reading of the 10 papers in [../papers.md](../papers.md), plus Toussaint et al. RSS 2018
(tool use with LGP, "RSS18") and Driess et al. RSS 2020 (Deep Visual Reasoning, "DVR"). Numbers in brackets refer to
papers.md.

Corrections to papers.md:
- Entry 2 combines two separate papers. TAMPER (T-RO 2024) is not the journal version of ICRA 2022.
- ICRA 2022 and T-RO 2024 are single-arm.
- TAMPER has no success probabilities; its behaviours are hand-written scripts.

---

## 0. What all 10 papers assume

- Full state, known rigid geometry, deterministic, quasi-static. Mostly cuboids or cylinders with top-down grasps [1, 5, 9, 10].
- Execution is open-loop in 8 of 10. Only [2a, 2b] close the loop, and only at task level.
- The actions are pick, place, handover, swap and buffer.
  - The only push is a scripted push-pick [2b].
  - No stabilise or hold mode exists unless the user writes it into the task input ([3] "during" constraints, [4] HoldG support tasks).
- The second arm is treated as a **resource that competes for space and time**: collision tables, MAPF, yield-to-home, synchronous lockstep.
- It is never treated as something that changes what the other arm can do. Handover is the only exception, and it is a fixed operator at a fixed point [8, 9].
- Every instance is solved from scratch. Nothing is amortised across instances, except a per-symbol Beta posterior inside one domain [2a].

---

## 1. The generalisation gap: feasibility, not sequencing

Sequencing is solved well, often optimally. Knowing **what is possible in an unseen geometry** is hand-coded in every paper:
- Reachability regions [1, 8]
- Predefined handover points and poses [8, 9]
- Fixed grasp sets [4, 5, 8]
- Collision tables and roadmaps precomputed per layout: [4] needs 741–1289 CPU-hours per structure
- Hand-designed flowcharts and rule orders [9, 10]
- Application-specific constraints [6]

The cost of this shows up in the numbers:
- **Infeasibility dominates compute.**
  - DVR: 2.7 M infeasible vs 102 k feasible sequences, and DVR says hand-coded reachability predicates are "not trivial for general cases".
  - RSS18: "a major part of the computation time is spent on … infeasible problems".
- **Feasibility is binary and depends on the scene.** A small change can flip a predicate, and the whole plan family changes.
  - Nothing transfers. "Object 5 cm farther" means a new instance.
- **The other arm makes feasibility conditional.** What R can do depends on what L does: L can move the basket, hold the lid, or tilt the plate.
  - No paper models conditional feasibility of this kind.
  - Their predicates are unary per arm: reachable(arm, region).

**Gap:** a *bimanual, conditional feasibility model*, F(σ, arm, θ | scene, other arm's action) → P(success), learned once over the silos and generalising across:
- objects
- layouts
- tasks

Classical systems re-derive feasibility per instance with hand-written predicates.

---

## 2. A gap the skill silos fix: the cost of a new task falls on the goal, not on the domain engineer

What a new task costs in each paper:

| Paper | What must be written for a new task |
|---|---|
| [3] | OVCs: the abstract plan is an input, "task planning is not required" |
| [4] | Support tasks extracted from the design; per-structure annotation |
| [1], [8] | New regions, handover points, grasp sets |
| [2b] | New operator + behaviour + CanGround. Authors ask: "how can behaviors be generated automatically … how many behaviors are sufficient?" |
| [9], [10] | New flowchart or rule order for each new interaction pattern (swap, buffer) |
| [2a] | Learned success beliefs are keyed by symbolic (s, a), so they do not transfer to new objects or domains |

What silos change:
- The vocabulary is a **closed set of physical interaction types**. It answers TAMPER's "how many behaviours are sufficient": a fixed set, chosen by interaction type rather than by task.
- A new task is **only a goal predicate**. The high-level policy, the feasibility model (§1) and the controller competence models are reused unchanged.
- Competence and failure statistics are **keyed by silo × local geometry, not by task symbol**. Experience from one task therefore improves every other task that uses the same silo. [2a] cannot do this.
- Controllers can be swapped under a silo without touching the planner. In every classical paper each operator has exactly one implementation.

**Caveat:** a fixed silo set is also a closed vocabulary. If silos are used only as STRIPS operators, they inherit the expressiveness limit in §3. Their extra value comes when they are treated as **motor primitives whose side effects are learned**, not hand-listed in Eff.

---

## 3. Strategies that need interaction and RL: precondition-shaping

Every "clever" behaviour found in the 11 papers exists only because the operator that produces it was hand-written:
- RSS18 needs push, hit and hitSlideSit operators. It takes 50–400 s, uses deterministic physics, and the plans were never executed ("too precise").
- In [1], clearing the area comes from CLEAN's precondition.
- In [8], helper placement exists only through the place cost.

The useful strategies share one structure:

> **Helper arm B executes ordinary silos whose *side effect* repairs an unsatisfied precondition of actor arm A's next silo.**

The silo itself is not new. What is new is using its **unmodelled side effect**, i.e. contact with an object it is not holding. A STRIPS-style Eff never lists that side effect, so a classical planner cannot find the strategy. RL finds it because the reward measures the outcome, not the declared effect.

Strategy classes, grouped by the precondition being repaired:

| Precondition gap | Strategy | Silos used | Why it needs RL rather than a planner |
|---|---|---|---|
| **reach** | Push or slide the basket/container toward the arm that holds the object (B pushes ∥ A carries) | σ1 with contact | How far, which face, which direction depends on friction and geometry; finishing in parallel matters |
| **reach** | Pull a far object in with any long object (ruler, spatula, basket rim) | σ3 + σ1 | Choosing a tool by shape for an unseen object; the contact outcome is stochastic |
| **reach** | Table handover: slide the object across the table instead of an in-air handover | σ1 with contact | Handover point no longer fixed; works when both arms are busy or the object is too big to pass |
| **grasp** | B tilts or pinches a flat object against A's gripper or a table edge to make a grasp exist | σ1, σ6, σ3 | Grasp sets in [4, 5, 8] are fixed; this creates a grasp that did not exist |
| **stability** | Arm as a fixture: B stands as an ungrasped wall or stop that catches a pushed object, braces a drawer, or holds a lid open | σ1 then static σ6 | No paper has an ungrasped constraint mode; where to stand and how stiff depends on contact dynamics |
| **alignment** | Active presentation: B brings the hole to A's peg and adjusts online, instead of A searching | σ4, σ7 | The tolerance funnel is learned from contact; the classical models are kinematic |
| **uncertainty** | Funnelling: push into a corner or against B's gripper before the precise action, so the outcome spread shrinks | σ1 with contact | Deterministic planners pick the "too precise" plan (RSS18); the gain shows only in outcome statistics |
| **information** | Poke or slightly lift to test mass or movability, then choose one-arm vs σ4 bimanual carry | σ1, σ3 | All papers assume known mass; the value of the information is learned from outcomes |
| **opportunism** | After a drop, use where the object landed (e.g. near B) instead of restoring the old plan | any | Recovery in [2a, 2b] goes back to the nominal plan or blocks the failed action |

### The abstract skill: an enabler policy indexed by precondition type

- Learn E_k(scene, actor silo, θ) → a helper silo sequence, for each gap type k ∈ {reach, grasp, stability, alignment, uncertainty, info}.
- **Reward is task-agnostic:** ΔF, the gain in the actor's learned feasibility or competence for its next silo (§1), minus the helper's cost. This reward is dense and needs no goal, so enablers train once and transfer across tasks.
- **Planner interface:** when Pre_σ fails for arm A, the planner calls the matching E_k for arm B instead of failing or backtracking. The high-level policy sees one extra macro, "enable(σ, A)", and does not retrain when new enablers are added.
- **Emergence test:** scene families where no prehensile plan exists. Measure whether tool pulls, container pushes and arm-as-fixture appear without being encoded.
  - Object outside both arms' reach, long object present
  - Basket reachable only by L, object only by R, handover blocked or object too big
  - Thin plate flat on the table
  - Peg into a hole in a loose object
- **Baseline:** RSS18-style search with the hand-given push or hook operator. Compare success under friction/mass noise, wall-clock per decision, and transfer to unseen objects.

---

## 4. Classical limitations a large-scale learned behaviour can fix

| Limitation (with evidence) | What learning provides |
|---|---|
| Solve-from-scratch latency: [6] "too slow to allow for online-replanning"; [8] 182 s; [10] 5.7 s per step; [4] CPU-hours of precompute | Amortised inference: milliseconds per decision, and reuse across instances |
| Most compute goes to infeasible branches (DVR, RSS18) | Learned feasibility and value to prune; DVR is 46–705× faster |
| Hand-coded predicates, regions, handover points, grasp sets | Feasibility and affordances learned from geometry or perception |
| Strategy space = span of the hand-written operators | Side-effect exploitation; behaviours appear from reward |
| Open-loop, deterministic, full state; plans are "too precise" (RSS18), boxes "not perfectly aligned" [6] | Closed-loop policies, robust under randomisation of friction, mass and pose |
| Arms are only resources; cooperation exists only if the user writes it in ([3], [4]) | Cooperation discovered: helper roles and anticipatory motion |
| Failures binary and symbol-keyed [2a]; behaviours hand-scripted [2b] | Outcome distributions keyed by geometry; recovery from the actual failure state |
| Lockstep synchrony: SDAR, "an elephant in the room is the word 'synchronous'" | Asynchronous, reactive timing |
| Local optima and incompleteness of the optimizer (LGP, [6]) | Learned initialisations and warm starts (named as future work in [6]) |

What learning does **not** fix:
- Optimality and completeness guarantees.
- Long-horizon combinatorics with many objects. Here CP/MILP [3] solves 200 objects in under 1 min.

So: classical methods for sequencing and scheduling; learning for feasibility, enablers, and closed-loop execution.
