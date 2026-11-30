# Possible Methods for the High-Level Policy Π_H

Four candidate formulations for choosing the next silo (and its arm, objects and parameters) from the current state.
They differ in the state representation, the learning signal, and how far the policy generalizes across tasks.

---

## 1. MAPLE-style (per-task hierarchical RL)

**Idea.** The observation is a flat vector of robot proprioception and object poses. A task policy picks the silo. A
sub-network for that silo then outputs its continuous parameters (target xyz, yaw), padded to the largest parameter
size and truncated at execution. An affordance reward pulls the parameters toward hand-set keypoints for each silo
(objects to grasp, objects to push, targets to reach).

- **Learning:** RL (SAC with a discrete head and a Gaussian head). MLPs: one task network and one parameter
  sub-network per silo. Q(s, σ, θ) is the critic.
- **Online:** yes. One silo per decision, closed-loop.
- **Whole plan:** no. A "task sketch" (the sequence of silos) can be read off solved rollouts afterwards.
- **Why used:** silos shorten the horizon, which makes exploration feasible. RL finds the composition with no domain
  model.
- **Generalization:** none across tasks. The observation size is fixed by the scene, and the reward and keypoints are
  written for each task. Transfer is limited to near-identical variants by reusing the sketch and relearning θ (5×
  faster in the paper).
- **Takeaways:**
  - Picking the silo first and then its parameters (hierarchical) beats sampling the two independently (flat).
  - Affordances are what make exploration work. Without them, learning fails.
  - The policy must see the state: an open-loop schedule that sees only the timestep fails on adaptive tasks.
- **Limitations:**
  - A separate policy is trained for each task (~5–15M env steps each in the paper).
  - The reward and keypoints are engineered for each task.
  - The policy is tied to the number and order of objects.
  - There is no goal input.
  - MuJoCo at ~1 silo/s makes training a policy per task impractical.
  - For two arms, the action space grows as a product (silo_L × silo_R).

---

## 2. PDDL graph + GNN, trained over a task distribution (generalized planning)

**Idea.** The PDDL state is a graph. Nodes are items, regions and arms. Unary atoms become node features and binary
atoms become typed edges. Goal atoms are added as separate `goal_<pred>` edges. A GNN scores each grounded action
(silo + arm(s) + object arguments), and actions whose preconditions fail are masked out. Training runs on many
generated tasks in the symbolic simulator, which uses the PDDL effects as its transition model.

- **Learning:** RL (PPO with action masking, or value learning V(s, g)) with a message-passing GNN or a relational
  transformer. Reward: goal reached, minus a cost per step, optionally with shaping on goal-atom progress.
- **Online:** yes. One decision per step, re-queried from the observed symbolic state.
- **Whole plan:** a full plan can be produced by rolling the policy out in the PDDL model before execution.
- **Why used:**
  - The policy does not depend on how many objects there are or their order.
  - One policy covers every task in the domain.
  - The symbolic simulator is fast (~10⁴ steps/s).
  - The mask removes invalid actions.
- **Generalization:** across object counts, layouts and goals within the predicate vocabulary. Trained on small
  instances, these policies solve much larger ones (Ståhlberg, Bonet & Geffner 2022/23; Rivlin et al. 2020).
- **Takeaways:**
  - Generality comes from the input structure (a graph, not a vector) and from the breadth of the training tasks.
  - Learning a value V(s, g) and acting greedily on it generalizes better than learning the policy directly.
- **Limitations:**
  - Standard GNNs can only compute features of a limited logic (C2). Concepts like a transitive "above" or "reachable
    via handover" need derived predicates.
  - The method is purely symbolic: no θ, no real durations or failures.
  - RL from scratch mostly rediscovers what the planner already knows.
  - Plans are usually valid but not optimal.
  - The policy cannot go beyond the predicate vocabulary.

---

## 3. PDDL graph + BC from planner demos + RL fine-tuning (current plan, [high_policy_plan.md](high_policy_plan.md))

**Idea.** Method 2's input, plus continuous attributes on each node (pose, size) and each arm's status (idle or busy,
current silo, time left).

- **Output:** the silo, the arm(s), pointers to the object arguments, and θ in the chosen object's frame.
- **Training:**
  1. Warm-start by imitating the Z3/classical planner on generated tasks. Use DAgger: query the planner from states
     the policy itself visits.
  2. Fine-tune with RL in an abstract simulator: the PDDL effects plus a success and duration model for each silo,
     fit on MuJoCo rollouts.
  3. Finish with a short fine-tune in MuJoCo.

- **Learning:** BC + DAgger, then RL (PPO with masking, or expert iteration with MCTS). A GNN or transformer for the
  discrete head. For θ, a small head (or a diffusion head) conditioned on the selected object's embedding.
- **Online:** yes, event-driven. The policy is queried whenever an arm goes idle.
- **Whole plan:** yes, as a rollout in the abstract model, which can be checked and scheduled before execution. The
  policy is re-queried when the observed φ differs from the plan.
- **Why used:**
  - Planner demos are free and unlimited, which avoids exploring from scratch.
  - RL adds what the planner does not model:
    - recovery after failures,
    - running both arms in parallel,
    - shorter makespan with real durations,
    - arm choices that account for reachability and success rates.
- **Generalization:** like method 2 (object counts, layouts, longer horizons, new goals within the vocabulary).
  Also robust to perturbations, through DAgger and injected failures.
- **Takeaways:**
  - The planner is the teacher for correctness. RL adds θ, durations, reliability and speed.
  - Compare against the Z3 optimum to measure the remaining gap.
  - The task generator is a core contribution, not a detail.
- **Limitations:**
  - RL exploits errors in the success and duration model, so it must be validated in MuJoCo.
  - Bounded by the predicate vocabulary and the perception classifiers φ.
  - It has more parts than the other methods: generator, abstract simulator, planner, DAgger loop.
  - BC is only as good as the demos (lockstep plans have no notion of real makespan).

---


## Comparison

| | 1. MAPLE | 2. PDDL + GNN (RL) | 3. PDDL + BC → RL | 4. No PDDL, BC + RL |
|---|---|---|---|---|
| Input | Flat vector (poses) | Symbolic graph + goal | Symbolic graph + continuous + arm status | Object graph (raw) + goal |
| Learning | SAC | PPO / value learning | BC + DAgger → PPO / MCTS | BC → RL (or distillation) |
| Network | MLP + sub-nets per silo | GNN | GNN/transformer + θ head | Transformer/GNN + θ head |
| Online | Yes | Yes | Yes (event-driven) | Yes |
| Whole plan | No | Rollout in PDDL | Rollout in abstract model | Only with a learned model |
| Cross-task | No | Yes (vocabulary) | Yes (vocabulary) + robustness | Potentially wider, data-hungry |
| Outputs θ | Yes | No | Yes | Yes |
| Main risk | One policy per task | Expressiveness, symbolic only | Model exploitation, complexity | Data, no checking |
