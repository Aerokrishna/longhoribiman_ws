# BC next step: decide whenever an arm is free, optimise online (2026-11-07)

Status before this step:
- The v1_r3 policy solves 382/382 tasks in the symbolic model when it avoids states it has already visited.
- In MuJoCo it runs closed loop through policy_view.py (since 2026-11-10: [policy_direct.py](../exec/policy_direct.py), no PDDL): env1, env2, env4 and env5 succeed; env3 fails because the arms cross.
- Execution is **lockstep**: one joint step at a time, and both arms wait for the slower action.

Question: can we query the GNN every time one arm becomes free, and optimise the sequence further online?
Yes, and both parts fit what we already have.

## Why lockstep wastes time

Each joint step lasts as long as its slower action, plus 0.3 s to settle. Average skill durations measured in MuJoCo
([../stage4/out/durations.json](../stage4/out/durations.json)):

| Skill | Mean duration (s) |
|---|---|
| move | 3.2 |
| grasp / release | 4.9 / 4.7 |
| handover | 5.5 |
| pull-open | 7.0 |
| push | 12.5 |

So when one arm pushes while the other moves, the other arm idles for about 9 s. The network can't see this: it was
trained to minimise the number of steps (CP-SAT objective: steps, then duration, then energy) and knows nothing about
durations.

## 1. Decide whenever an arm is free, with the current network

When an arm finishes, the other is usually still mid-action. Keep that running action fixed and only score joint
steps that contain it:

```
busy arm running x_b (its effect not yet applied to the symbolic state)
candidates = legal joint steps of the form {x_b, a} for each action a of the free arm, plus {x_b, idle}
→ the network scores them, and the free arm starts its part a straight away
```

- `legal()` already requires the two actions to give the same result in either order. So the free arm's new action
  can't depend on, or conflict with, the half-finished one.
- Handover (σ5) and two-handed carry (σ4) need both arms free: the free arm either idles or does something short, and
  the next decision point fills that in.
- No retraining is needed.

## 2. Optimise online: try several options in simulation

The policy is cheap enough to simulate its own future. At each decision:
1. Take the network's top-k actions for the free arm (say k = 5), plus "wait".
2. For each one, simulate the rest of the task with the greedy policy in a symbolic simulator, using the measured
   durations. Every arm-free event is a decision, so roughly 20 forward passes per simulation.
3. Pick the candidate with the shortest simulated total time.

Cost: about 5 × 20 × 4 ms ≈ 0.4 s per decision, while the other arm's action takes 3–12 s. The search runs while that
arm is moving, so the robot never waits for it.

This is the **rollout** algorithm (Bertsekas). With fixed durations, if the policy's own choice is among the
candidates, the result is never slower than the plain policy. With random durations or failures, average a few
sampled rollouts per candidate.

## 3. Make it stick: train on the improved choices

- The search's choices become new training labels.
- Add two features to each arm node: the skill it is currently running and its time left (the "asynchronous later"
  item of stage 3 in [plan_alphabi.md](../../../literature/ideas/plan_alphabi.md)).
- Retraining on these labels is expert iteration, with the rollout as a cheaper stand-in for MCTS. Steps 1–3 amount
  to the first version of stage 4.

## Caveats

- **Objective:** step 2 changes the objective from fewest steps to total time. The result can differ from CP-SAT's
  plan, which was built for step count.
- **Observing mid-action:** in MuJoCo the busy arm's object is in motion and may not be at any region, so the scene
  readout (`state.observe`) would fail. The executor should read the scene only for the arm that just finished and
  keep the busy arm's last symbolic facts.
- **Collisions:** asynchronous timing creates arm configurations that lockstep never produces. The symbolic model has
  no rule against crossed arms, which is exactly what broke env3. So asynchronous runs will hit this more often until
  feasibility comes from geometry (IK / a learned `feasible`).
- **No numbers yet:** the gain hasn't been measured. It depends on how often the two arms run actions of very
  different lengths in parallel.

## Proposed order, about 1–1.5 days

1. **Symbolic simulator with arms that act independently:** measured durations, an event at each arm-free moment,
   optional failures (port of alphabi `abstract.py` `OutcomeModel` to the minimal model). Stage 4 needs this anyway.
2. **Measure on the test splits and env1–5:** total time for lockstep vs asynchronous vs asynchronous with rollout,
   compared with CP-SAT's plan executed asynchronously.
3. **MuJoCo executor:** each arm runs its own skill in the loop the simulator already has (`sim/skills/silos.py`:
   skills are start/update state machines, and `Parallel` already steps them independently). The free arm's decision
   is made when its skill completes.
4. **Retrain:** add the busy-arm features and train on the rollout's choices.

Start with 1 and 2, so there are numbers before touching MuJoCo.

