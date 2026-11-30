# Coordination policy on top of the GNN (ideas, 2026-11-18; rewritten 2026-11-19)

**Setting.**
- The GNN (m3d4) chooses symbolic actions that minimise joint steps. In MuJoCo what matters is time, and how
  much the two arms get in each other's way.
- Plan: keep the GNN for **what** to do; learn **when** and **by which arm**. A search (MCTS) uses the GNN as its
  prior and the real MuJoCo executor as its simulator, many processes in parallel (first on the 32 CPU cores of
  alakazam-ada; GPU only later, if needed). The search results are distilled into a policy head and a value head that
  also see the scene's geometry, and the loop repeats (expert iteration).
- Headroom in time is taken as given. The hope is also to find **implicit behaviours** nobody wrote down, especially
  by searching over continuous parameters (handover point, place point, approach) with geometry as input.
- Everything is learned from measured simulation outcomes. There are no executor rules, no new hand-coded actions,
  no zones or sides, and no change to the teacher.

---

## 1. Behaviours wanted

- **Synchronised arrival**: both arms are free when a two-arm action (handover, carry, hold-and-insert) is due. One
  arm should not arrive early and wait.
- **Overlapped travel**: the two arms make their long moves at the same time; short ones fill the gaps.
- **Workspace separation** (priority): the arms work apart.
  - Each arm does the jobs near it.
  - One arm at a time in the shared middle, leaving it as soon as it is done.
  - Paths do not cross.
  - Handovers happen between the arms, not deep in one arm's space.
  - When both arms could do a job, the one that stays away from the other takes it, even at some idle cost.
- **Useful asynchrony**: a free arm starts useful work instead of waiting. It does not start something that delays
  the other arm's critical path or brings it next to the other arm.
- **Keep the GNN's competence**: success and step count must not get worse.

---

## 2. Reward

- **Time**: at each decision, minus the simulated seconds until the next decision. Summed over the episode, this is
  minus the makespan.
- **Interaction cost**, measured from the logged hand trajectories with no zones or labels:
  - time the two hands spend closer than a safe distance (about 15-20 cm), weighted by how much closer;
  - near-time path crossings: the hands pass through the same space less than about 2 s apart;
  - interventions of the unchanged executor (conflict waits, back-outs, waits above a node), each with a fixed cost.
- One weight converts interaction cost to seconds. It stands for the collision avoidance, replanning and waiting a
  real robot would pay, which the simulator does not charge. Start with "1 s too close ≈ 1 s of makespan".
- Deliberate two-arm actions, and the approach to them, are exempt from the interaction cost.
- **Success** bonus at the goal; a penalty for failure or timeout.
- **Not rewarded**: concurrency and asynchrony themselves. They are easy to game, for example with pointless actions
  that keep both arms busy (the lesson from our MAPLE run). They are only reported.
- **Check the weight.** If it is too high, the arms avoid needed cooperation (a one-arm detour instead of a handover)
  or idle at the boundary. Watch success, steps and sync wait.
- **Metrics**:
  - success, makespan, idle time per arm, sync wait, concurrency, distance per arm, joint steps;
  - for separation: time too close, minimum hand distance, crossings, executor interventions.

---

## 3. Main idea: expert iteration with MCTS over the GNN's candidates

**Intuition.** The GNN already knows which actions make progress, but not which order and arm assignment is fastest
or keeps the arms apart. A search that tries a few of the GNN's good options in the simulator, and looks several
decisions ahead, can find better choices ("fetch the far object first so both arms are free together", "let the
right arm take it, the left one would cross"). The networks learn to imitate the search, which makes the next search
stronger. This is AlphaZero with the GNN as the starting policy and real simulator outcomes instead of game results.

**Decisions and actions.**
- A decision is due whenever an arm becomes free (asynchronous, event-driven).
- The options are the free arm's legal primitives, or a joint step when both arms are free, plus `wait`.
- Only the GNN's top few candidates and those it rates above a threshold are searched. Exploration stays safe and
  small, and the search never wastes time on what the GNN considers wrong.

**Search.**
- Each tree node is a whole paused executor (MuJoCo plus the executor's Python state: running skills, controller
  targets, who waits for whom) at a decision. Expanding a candidate means **forking** that process, forcing the
  candidate, and running until the next decision, where the child pauses as a new node. Durations and closeness are
  measured, never tabulated. Tested on env6 (§5 step 1): exact, 8 ms per fork, 10-20 MB per child.
- The GNN's prior decides which candidates are tried first. The value head scores new nodes, so most branches need
  no rollout to the end.
- Many trees, and many expansions per tree, run at once (one process per core). Network calls are batched where
  possible.
- Contacts make outcomes vary, so a node is simulated a few times or its statistics are averaged over visits.

**Networks** (on the GNN's encoder):
- Inputs: the symbolic graph plus raw geometry as node features: positions of the regions and both hands, the
  other arm's current target and how far it still has to go, and the current hand distance. No side or zone labels.
- **Policy (timing) head**: which candidate to take now. It learns from how often the search visited each candidate.
- **Value head**, two outputs: remaining time and remaining interaction cost. They are learned from the measured
  outcomes of the searched episodes. Kept separate so the interaction weight can change without retraining.
- The step-count head and the symbolic prior stay as they are (frozen, or fine-tuned with a pull towards the
  original GNN, §7.1).

**Loop.** Search on many tasks → distil into the heads → reset the trees → search again with the new heads. Stop
when the policy alone no longer improves.

### Borrowed from DISCO (Saha et al., CoRL 2026, [arXiv 2610.25785](https://arxiv.org/abs/2610.25785))

DISCO does long-horizon shelf packing and stacking: a learned pick-and-place proposal plus MCTS in GPU-parallel
simulation, distilled back into the proposal and a value network over 2 rounds.

- **Progressive widening**: a node gets a new child only after it has been visited often enough. This makes search
  over continuous choices possible: sample a few choices, add more only where the search keeps returning.
  - For us: handover point, place point inside a region, approach direction. They are sampled around the executor's
    defaults and searched in the same tree, so the arms can learn handover and place points that keep them apart.
  - In DISCO, removing progressive widening or the learned proposal made search almost fail.
- **Value from the subtree**: a node's value target is the share of its explored descendants that reached the goal,
  weighted by how many there are. It averages many outcomes, which suits our noisy contacts. For us: the average
  measured time and interaction cost over the node's finished descendants.
- **Proposal trained on everything feasible**: the proposal learns from every expanded edge that was feasible, not
  only the best one. The proposal learns what is possible; the value decides what is good. For us this matters for the
  continuous parameters, while the GNN already covers feasibility of the symbolic actions.
- **Cold start**: in the first round the value head is untrained, so new nodes are scored by measured progress (for
  us: time spent and the GNN's step-to-go). The learned value takes over from round 2.
- **Reset trees after each distillation.** Most of the gain came in 2 rounds (policy alone 13% → 47% on held-out
  shelf packing).
- Their main limitation is that search fails if the initial proposal rarely gives feasible actions. Ours is the GNN,
  already strong on the symbolic level.

(Numbers from a summary of the HTML version: check against the paper before citing.)

---

## 4. Simpler steps: folded in or dropped (2026-11-19)

- **Tie-break**: dropped. It only reorders choices that are tied on steps; with clear headroom, go straight to
  search.
- **One-step critic**: not a separate phase. Training the value head on plain GNN rollouts (and on the fork branches)
  is **round 0** of expert iteration: the search needs leaf values from the first round. Its greedy choice stays as a
  baseline.
- **Learned per-primitive duration model** (duration from hand and object pose, learned over many rollouts): only an
  optional accelerator, not the simulator for the search.
  - It sees one primitive alone. It covers timing (arrival, overlap, assignment by distance), but not the
    interaction effects that coordination is about: conflict waits, back-outs, grasping from the other hand,
    hands getting close.
  - Implicit behaviours come from physics and the executor; a model knows them only if it has already seen them.
  - Off the defaults (continuous parameters), search finds where the model is optimistically wrong.
  - Its data comes for free from the search's expansions. Later use: ranking which children to expand first, or
    cold-start leaf scores. The real sim always decides.
- **Continuous parameters**: through progressive widening in the same search (§3), as offsets around the executor's
  defaults (our MAPLE run, which learned discrete and continuous choices together from scratch, did not succeed).

Dropped:
- the learned timed simulator (it was only for scale);
- one agent per arm (harder credit assignment, not needed);
- new coordination actions such as park or pre-position (the behaviour should come from choices among existing
  actions; step 1 below shows pre-positioning emerging from an existing `move`).

---

## 5. Path

1. **Branching by fork: done on env6 (2026-11-19).** [exec/fork_test.py](../exec/fork_test.py): at each of the 17
   decisions of the GNN's real-time episode (m3d4, greedy, 34.3 s), fork 2 copies of the GNN's choice and up to 8
   alternatives; each child plays the episode to the end with the GNN. 151 children.
   - **Exact**: 17/17 repeats identical to each other and to the un-forked continuation (whole event log); the
     parent ends at 34.3 s, as a fresh run.
   - **Cheap**: 7.5 ms per fork; 9-19 MB private memory per child (the 0.6 GB parent is shared); about 10 children
     at once on the 12-thread laptop.
   - **One different decision already finds an implicit behaviour**: at 5.3 s the right arm holds the apple and the
     tray is still being pushed. The GNN sends it to the tray, where it waits for the push until 14.0 s. Moving to
     `mid` first (next to the tray, out of the push) puts it closer when the push ends: **32.1 s vs 34.3 s (−6.4%)**.
     This is pre-positioning, from an existing action, found by search alone.
   - **Executor robustness**: 15 of 108 alternative branches failed (objects dropped or flung, e.g. a plum at 1.9 m
     height; grasps failing 3 times). Choices off the GNN's usual path reach executor cases nobody tested. The search
     handles them through the failure penalty, but they are also executor bugs to look at.
2. **MCTS on 32 CPU cores, env1-6.** Nodes are paused processes; expansions run to the next decision. Round 0: the
   value head (time, interaction) from GNN rollouts and fork branches. Then search → distil → repeat. Compare with
   the GNN and with retiming (§7.2) on unseen seeds. Open: how many paused node processes to keep alive (memory)
   vs re-forking from an ancestor.
   **Implemented 2026-11-19** (with step 3; [run_coord.sh](../run_coord.sh), server: train_machine.md §9):
   - [exec/mcts_rt.py](../exec/mcts_rt.py): nodes are paused sim processes, commanded over a unix socket (expand,
     rollout, kill); edge cost = measured sim seconds + interaction (hands closer than 18 cm, weighted by depth;
     1 s per executor back-out; exempt for two-arm actions, meetings at one node, and work on what the other hand
     holds). Modes: `sweep` (round 0: every top-6 candidate expanded once and rolled out, take the cheapest),
     `search` (PUCT, 32 expansions per decision, value-head leaves, Dirichlet noise at the root), `eval` (policy
     alone).
   - [coord_net.py](../coord_net.py): m3d4 + geometry input (zero-initialised) + value head (time, interaction,
     success); [coord_train.py](../coord_train.py): policy to the search's target plus a pull (weight 0.3) to the
     frozen m3d4 copy; value on measured outcomes.
   - Laptop smoke (env6): eval with m3d4 reproduces 34.3 s exactly; the sweep reaches 31.4 s (seed 0 and a
     jittered layout); after 4 epochs on those 2 episodes the policy alone does 32.9 s.
   - Note: the symbolic GNN cannot tell the apple from the plum (same type, same side, same goal): their scores
     tie exactly; only geometry can break such ties.
3. **Randomised variants of env1-6** (1-2 days): jitter body and site poses, swap starting sides, redraw goals among
   the existing regions. Same XML structure; stops the heads from memorising 6 layouts.
   Implemented as `--jitter` (seeds > 0): every surface region and what stands on it moves up to 3 cm in x and y;
   push-path regions stay (moving their ends apart broke the push). Side swaps are not done (they change reach).
4. **Continuous parameters**: expose handover point, place point inside a region and approach direction as executor
   inputs (the executor's logic unchanged); search them by progressive widening. The main place to look for implicit
   behaviours.
5. **Scene generator** (about a week for the module types of env1-6):
   - place the templates of `sim/tools/build_ycb_envs.py` (surface, spot, tray, cabinet, cupboard, jar, socket, peg,
     YCB objects) at random, without overlaps;
   - reach from geometry (an IK check per arm per site and grasp), not by hand as in `exec/envs.py`;
   - symbolic task and bind.json from the same sampler;
   - keep a scene only if the CP-SAT plan runs in MuJoCo (`run_sim.py --plan`). Expect rejections and executor fixes.
6. **GPU-parallel MuJoCo**: only if CPU throughput becomes the bottleneck.

---

## 6. Risks

- **Scene diversity**: with only 6 hand-built scenes, the heads memorise them. Randomised variants first, then
  generated scenes (§5 steps 3, 5).
- **Search budget on CPU**: one GNN episode is 6.5 s wall on env6; a search with tens of expansions per decision
  is minutes per episode per core. Enough for env1-6 and their variants; generated scenes at scale may need GPU.
- **Executor flaws**: on 2026-11-17, executor fixes gained more than any decision change, and 15/108 alternative
  branches on env6 failed. Fix them, or the policy learns around them.
- **Closeness is free in the simulator**: without the interaction cost, nothing teaches separation. Learning it also
  needs scenes where keeping apart is a real choice.
- **Step regression**: more steps for less time is fine, but success must not drop. The candidate set and the pull
  towards the GNN prevent this.

---

## 7. Ideas from the literature (2026-11-19)

From a read of Caelan Garrett's recent papers (NVIDIA); details in `../../memory/2026-11-19.md`.

### 7.1 KL-to-BC fine-tuning from simulator experience (SPIRE 2410.18065, ReinforceGen 2512.16861)

**What they do.** A behaviour-cloned policy is fine-tuned with RL (DrQ-v2, sparse success reward) while staying
close to it.
- SPIRE maximises return minus a KL penalty to the BC policy.
- ReinforceGen learns a residual on top of the base policy, with a penalty on its size.
- SPIRE: 87.8% average success vs 52.9% for the BC policy, with episodes 59% as long.

**How we adapt it.**
- The BC policy is the GNN (m3d4), restricted to the candidate set of §3 (top-k by prior, prior above a
  threshold, `wait`).
- The reward is §2's: minus the measured sim time to the next decision and the interaction cost in it, plus a
  success bonus. No CP-SAT call during RL. The KL term keeps the policy from buying separation by dropping needed
  two-arm actions, which have high GNN prior.
- **Critic version**:
  - with a KL penalty, the best policy over a discrete set is the GNN's prior reweighted by how fast and uncrowded
    each candidate's future is. A temperature sets how far it may move from the GNN. "Best critic score, pulled
    towards the prior" (§4) is the greedy form of this;
  - the critic is trained with the matching soft backup: a state's value is a prior-weighted soft minimum over its
    candidates, not a hard minimum;
  - act by sampling from it, so exploration comes from the prior, not from random actions;
  - the temperature is annealed down.
- **Residual version** (ReinforceGen): a small head adds a correction to the GNN's candidate scores. It is trained by
  policy gradient on the same reward, with a penalty on the correction's size. The GNN stays frozen.
- In the MCTS loop (§3), the same KL pull is how the policy head is fine-tuned without losing the GNN's competence.
- Same go / no-go: makespan down, success and steps not worse than the GNN.

### 7.2 Retime the GNN's plan afterwards (ScheduleGen 2610.39429)

**What they do.** Each arm's skill sequence is fixed. A MILP chooses start times to minimise makespan, subject to:
the order within each arm, synchronisation constraints, and either/or ordering between colliding segments of the two
arms. 688 of 700 retimed trajectories were feasible and 16% shorter on average.

**How we adapt it.**
- Input: a GNN episode run in MuJoCo, logging each primitive's arm, start and end (so its measured duration, no
  table), and both hands' paths.
- Precedences come from the rules, not by hand:
  - a primitive of one arm must stay before one of the other arm if the two do not commute (swapped, one becomes
    illegal or the result differs);
  - two-arm actions (carry, handover) and their partner primitives start together.
- Separation: no hard constraint and no zones. Running two primitives of different arms at the same time has an
  interaction cost estimated from measurement (logged paths of this and earlier runs). The solver trades it against
  makespan.
- Objective: makespan plus weighted interaction cost; tie-break on idle time.
- Check: run the retimed order in the real-time executor and measure the makespan again. Durations change when the
  arms interact, e.g. a 3.8 vs 6.1 s grasp from the other hand.
- Uses:
  1. **Baseline (§5 step 2):** the gain from retiming alone is a **lower bound** on the headroom. It only moves
     start times; reassignment and different actions can only add to it. Cheap: one solve per episode. The search
     must beat it.
  2. **Warm start (round 0):** at every executor event, the retimed schedule says which primitive the free arm
     should start (or `wait`). These are a supervised start for the policy and value heads before the first MCTS
     round.
- Limit: it keeps the GNN's actions and arm assignment, so it cannot learn delegation (the search can).
