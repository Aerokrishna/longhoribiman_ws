# RA-L pitch: changes required

Pitch: one GNN policy over a symbolic scene graph, distilled from an optimal CP-SAT teacher with DAgger, for
generalist bimanual tasks (rearrangement, articulation, assembly). It decides arm roles, the interaction type, and
sync vs async in milliseconds, and recovers from disturbances. Code: [projects/minimal](../../projects/minimal).

Current evidence: 96.3% one-step validation accuracy, 119/120 validation rollouts, 91.2% success in disturbed
rollouts (training tasks only), 3 of 4 MuJoCo scenes. No baselines, ablations, held-out splits or real robot.

## A. Claims to change

1. **"Exhaustive list of bimanual primitives" → "a compact, closed vocabulary of interaction types".**
   Why: it is not exhaustive (no pour, fold, regrasp, tool use, deformables, arm-as-fixture). One counterexample
   sinks the claim. Back the new claim with a table of which tasks from existing bimanual benchmarks it can express
   ([benchmark_tasks.md](benchmark_tasks.md)).

2. **"Bimanual papers did not touch coordination" → "classical planners solve coordination offline; we make it
   reactive, amortised and task-agnostic".**
   Why: our own [papers.md](../papers.md) shows role allocation, sync/async, handovers and makespan are solved by
   classical planners (Behrens 2019: async makespan, 200 objects in under 1 min).

3. **Answer "why not just run the CP-SAT teacher?" with numbers.**
   Why: it is the first question a reviewer will ask. The answers are latency (3 ms vs 0.3–60 s per plan), scale
   (the teacher does not prove most plans at 8–10 objects), and reactivity (any state, no replanning).

4. **"Optimal, reduces makespan" → "step-optimal teacher, near-optimal policy".**
   Why: the teacher minimises joint steps, not time, and the policy reaches the optimal length in only 72.5% of
   rollouts (+3.3% steps). Keep "makespan" only if A6 below is done.

5. **"Assume motion planning and IK constraints" → compute them (B6).**
   Why: reach is a hand-written table today. A claimed but absent component does not survive review.

6. **"Async coordination" → show a wall-clock gain, or downgrade to "event-driven: decides whenever an arm is
   free".**
   Why: in sim, async and lockstep are the same speed (env1 87.1 vs 86.8 s, env2 101 vs 107 s, env4 56.2 vs
   56.3 s).

7. **"The graph can come from a VLM" → demonstrate it, or say the graph is read from sim state and list perception
   as future work.**
   Why: an unshown pipeline is read as a weakness.

8. **Drop "contact-rich", or say "tasks with articulation and insertion".**
   Why: contact lives in scripted skills (weld insertion, push); the policy itself is symbolic.

9. **"Generalises across task types" → "generalises to unseen combinations, container types and sizes" (B1).**
   Why: all three categories were in training, so the current result is multi-task learning, not generalisation.

10. **Cite learned prior work too**: learned bimanual policies (ACT/ALOHA, RDT-1B, π0; benchmarks RoboTwin,
    BiGym) and learned planning or scheduling policies (Wang & Gombolay RA-L 2020 graph attention networks for
    multi-robot scheduling, PLOI, Kim & Shimanuki relational value functions, ASNets). Verify these with a search.
    Why: the review so far covers only classical planners; reviewers will point to these.

## B. Experiments to add

### Must have

1. **Held-out generalisation.** Run the existing splits: single, combo (4–5 modules), newtype (container types
   never trained on), nested, more (6–8 objects). Add 10–15-object tasks and compare policy success with teacher
   timeouts.
   Why: this is the core "generalist" evidence and the strongest answer to A3. The code exists, so it is cheap.

2. **Baselines.**
   - CP-SAT replanning online (oracle that pays its latency).
   - A greedy rule-based coordinator (SDAR/TOM-style rules).
   - An LLM/VLM planner with replanning.

   Why: there are no baselines today; reviewers expect all three kinds.

3. **Ablations.** No DAgger, no async data, no reach edges, an MLP or transformer instead of the GNN, and a
   learning curve over 25 / 50 / 100% of the data.
   Why: shows which parts of the method matter.

4. **A perturbation benchmark in MuJoCo.** Scripted drops, displacements, joint flips, knocked-off hands and
   removed objects, applied while the other arm moves. Report success, recovery time and extra steps against teacher
   replanning.
   Why: open problem D20, no paper measures recovery. The benchmark becomes a contribution in its own right.

5. **More than 4 scenes.** Build MuJoCo scenes from the generator automatically (50+ scenes). Fix env3 (jar
   handover).
   Why: 4 hand-built scenes, one of which fails, is too thin.

6. **Real robot**: 2–3 tasks with live disturbances.
   Why: expected for a bimanual RA-L paper. Without it, B4 and B5 must be very strong.

### Strengthens the paper

7. **Geometry in the loop.** Compute the reach and accessible flags from IK and collision checks in the scene.
   Why: makes A5 true, and addresses open problem B8 (feasibility in unseen geometry).

8. **Duration-aware async.** Measure primitive durations online in sim (no fixed calibration), relabel async
   decisions with a time objective, and show a wall-clock gain over lockstep.
   Why: makes the async and makespan claims (A4, A6) true.

9. **Test-time search with the value head.** Beam search or a few MCTS rollouts on the rules.
   Why: the value head is unused today. This should raise the optimal-length share above 72.5% and makes the policy
   anytime.

10. **Behaviour analysis.** Is the right interaction chosen (handover vs carry vs push)? Are arm roles swapped
    after a disturbance? Include figures.
    Why: shows "role allocation" and opportunism (C19) instead of only claiming them.

## C. Three contributions (RA-L: 6 pages + 2)

1. **Representation + benchmark.** A task-agnostic scene graph and a closed action vocabulary covering
   rearrangement, articulation and assembly; a procedural task generator; an optimal CP-SAT teacher that labels any
   state, including disturbed and async states. Released as a benchmark.
2. **Policy.** One GNN, distilled with DAgger. Whenever an arm becomes free or the state changes, it decides which
   arm does what, which interaction to use, and whether to wait or act alone, in milliseconds.
3. **Evidence.** Compositional generalisation (unseen combinations, unseen container types, sizes beyond the
   teacher); recovery under disturbances during execution; MuJoCo (and real robot) execution, all against the
   baselines above.

## D. Open problems covered ([open_problems_bimanual.md](open_problems_bimanual.md))

- **Addressed:**
  - A1: choice of interaction type
  - A4 (partly): sync vs async
  - B7: an abstraction that transfers
  - B12: amortisation
  - C14–C19: failed-state representation, response choice, keeping progress, reaction time, opportunism
  - D20: a perturbation benchmark
- **Limitations to state:**
  - A2: conditional feasibility beyond the reach flags
  - A5: spatial coupling and forces
  - A6: exploiting side effects
  - B8: feasibility in unseen geometry, unless B7 is done
  - C13: detecting deviation (the state is read from sim)

## Where it stands

With B1–B5 and either B6 (real robot) or B7 (geometry in the loop), this is a solid RA-L submission. As currently
evidenced, it would most likely be rejected on "why not run the planner?" and on the missing baselines.
