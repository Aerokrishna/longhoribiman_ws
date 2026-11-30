# Baselines in MuJoCo (2026-11-25)

Phase 2 of [ral_plan.md](ral_plan.md) (§2.1): the CP-SAT baselines, sync vs async, and strict lockstep, run in the same
MuJoCo executor and on the same scenes as m3d4. The LLM planner is on hold. Code:
[exec/baselines.py](../exec/baselines.py) (controllers), [exec/bench_mj.py](../exec/bench_mj.py) (runner, durations,
report), [run_baselines.sh](../run_baselines.sh) (server).

The symbolic versions of scratch and repair (no physics, lockstep, scripted disturbances) are E2 in
[cpsat_vs_gnn.md](cpsat_vs_gnn.md). This adds physics, real-time async execution and a time-aware CP-SAT.

## Controllers

Every controller replaces `run_sim.choose`, the decision m3d4 makes whenever an arm is free. The executor, scenes,
decision budget (4 x plan steps) and time budget (300 s) are the same for all.

| Controller | Plan | When the rest of the plan is invalid |
|---|---|---|
| `gnn` | m3d4, greedy | (the policy decides every time) |
| `cpsat-open` | step-optimal CP-SAT plan stored with the scene | the episode fails (an offline plan, as TOM / SDAR / MODAP) |
| `cpsat-scratch` | same | new plan from scratch (CP-SAT, satisficing + 2 s polish, 30 s) |
| `cpsat-repair` | same | reuse a valid suffix, else patch (bridge ≤ 8 steps), else hinted replan |
| `cpsat-makespan` | CP-SAT minimising estimated lockstep makespan (horizon T* + 4, 30 s, hinted with the step plan) | repair, replans with the same objective |

Each runs under two executions:
- **async** (`run_sim.run_realtime`): the plan's partial order is dispatched per arm. A free arm starts the next
  action of its own queue as soon as it is legal and commutes (by the rules) with every earlier, not yet started
  action of the other arm. This is MODAP's "synchronous plan, asynchronous execution".
- **lockstep** (`run_sim.run_env`): both arms start and end every joint step together (strict lockstep).

So `cpsat-open:lockstep` is the strict lockstep plan and `cpsat-open:async` the sync-plan / async-execution baseline;
`gnn:async` vs `gnn:lockstep` is the same comparison for the policy.

**The world waits while CP-SAT plans** (the sim does not advance). The report gives CP-SAT time per episode next to the
makespan; add the two for a world that does not wait.

**Durations for `cpsat-makespan`.** Measured, not set by hand: `durations collect` runs m3d4 on 100 train scenes
and logs every action's start and end. `durations fit` fits per kind a + b x distance (hand's start node to the target
node) or the median, from successful episodes only (out/bench_mj/durations.json). The objective is the sum over joint
steps of the step's longest estimated action. It does not model arm interaction.

## Metrics (per episode, out/bench_mj/<run>/episodes.jsonl)

success and the executor's final status; makespan (sim s); interaction (as mcts_rt.py: time the hands are within
0.18 m, weighted, + 1 s per back-out); CP-SAT time (initial plan, recoveries); recoveries by kind. Report: solved per
controller, mean makespan and interaction on the scenes all solve, makespan ratio vs `gnn:async` on the scenes both
solve, failures by status.

## Smoke test (laptop, 3 eval/train scenes)

Every controller x execution ran end to end. Observations:
- g00110 and g00115: every controller solves both. Async and lockstep differ by 0-8%.
- g00000 (tray + peg-in-socket, 15 steps): all CP-SAT async controllers fail at 14 s. The partial order lets the right
  arm carry the peg to the socket while the left arm releases into the tray; the right hand knocks the tray and loses
  the peg. The same plan in lockstep succeeds (76.3 s), and m3d4 async succeeds (68.3 s). Symbolically commuting
  actions can still collide physically.
- `cpsat-makespan` on g00000 is the fastest (61.2 s async vs m3d4 68.3 s). On g00110 it trades an 11 s push for a
  relay through s2 with both hands at s2 at once; the grasp fails twice and it ends slower or fails. A duration-only
  objective cannot see interaction.
- A bug found and fixed in the smoke test: actions that ended between two decisions were not marked started, so
  plans looked broken (spurious "reuse" / "replan").

## Results: server run `main` (2026-11-25, 115 eval scenes x 10 controllers)

Report: out/bench_mj/main/report.txt. m3d4 greedy. Durations for `cpsat-makespan` from m3d4 on 100 train scenes.

| controller | solved | makespan* | vs gnn:async (scenes both solve) | CP-SAT s / episode |
|---|---|---|---|---|
| gnn:async | 91 | 35.1 s | – | 0 |
| gnn:lockstep | 83 | 36.6 s | +6.2% (78) | 0 |
| cpsat-open:async | 95 | 34.3 s | -2.5% (83) | 0 |
| cpsat-open:lockstep | 105 | 36.6 s | +6.3% (87) | 0 |
| cpsat-scratch:async | 103 | 34.3 s | -2.5% (87) | 1.36 |
| cpsat-scratch:lockstep | 110 | 36.6 s | +6.4% (89) | 0.26 |
| cpsat-repair:async | 103 | 34.4 s | -2.4% (87) | 0.87 |
| cpsat-repair:lockstep | **111** | 36.6 s | +6.2% (89) | 0.07 |
| cpsat-makespan:async | 85 | 33.5 s | -3.2% (73) | 2.85 |
| cpsat-makespan:lockstep | 89 | 34.0 s | -1.0% (73) | 2.81 |

\* mean over the 57 scenes all 10 solve. Interaction is about the same everywhere (0.48-0.58).

**The scene set favours the CP-SAT plan.** `scenegen.py index` keeps a generated scene only if its CP-SAT plan
already succeeded open loop in MuJoCo (`plan_ok`). So all 115 eval scenes are ones where the plan's exact choices are
known to work physically, and none of the 329 where they do not.
- In 18 of the 22 scenes where repair:lockstep beats gnn:async, repair needed **no recovery**: it simply ran the
  pre-validated plan.
- `cpsat-open:lockstep` still fails 10 of these 115 scenes ("plan broken"), so a repeated run of the same plan
  fails about 9% of the time. That is the noise level.

**Head to head** (scenes only the first solves / only the second):

| pair | first only | second only |
|---|---|---|
| gnn:async vs cpsat-repair:lockstep | 2 | 22 |
| gnn:async vs cpsat-repair:async | 4 | 16 |
| gnn:async vs cpsat-open:async | 8 | 12 |
| gnn:async vs gnn:lockstep | 13 | 5 |
| cpsat-repair:async vs cpsat-repair:lockstep | 3 | 11 |

**Why m3d4 fails (24 failures, async).**
- **16: an act failed 3 times.** m3d4 chooses a different order or relay than the plan. The symbolic model rates the
  two as equally good, but the physics does not. In g00069 it pushes the tray to the middle first; the right hand's
  plum grasp at s1 then fails 3 times. The plan grasps the plum before the tray moves. A failed grasp leaves the
  state unchanged, so the greedy policy retries the same act.
- **5: decision budget** (loops).
- **3: an object at no place.**

**Other findings.**
- **Sync vs async.** For CP-SAT plans, lockstep beats async on success (repair 111 vs 103, open 105 vs 95): the plan's
  partial order lets the arms collide physically. For m3d4 it is the other way round (async 91 vs lockstep 83).
  Lockstep costs about 6% makespan for both.
- **Makespan.** On the scenes both solve, m3d4 async equals CP-SAT async (median ratio 1.000). CP-SAT lockstep is
  4.7% slower than m3d4 async. `cpsat-makespan` is not faster in the median (mean -4%) and solves fewer scenes (85).
  Its timed plans pick relays that fail physically.
- **Recovery latency** (the sim waits while CP-SAT plans):
  - repair:async: p50 0.24 s, p95 9.8 s, max 29.7 s (63 recoveries);
  - scratch:async: p50 1.3 s, p95 11.1 s;
  - m3d4: about 5 ms per decision.

**Before this goes in the paper:**
1. A scene set not chosen by the CP-SAT plan: all checked generated scenes (plan_ok and not) or a fresh split,
   reported in both groups.
2. 3 seeds per controller and scene (the 9% noise).
3. m3d4 with masked and search decoding as well as greedy.

## Unbiased run (set up 2026-11-25, `run_unbiased.sh`)

Fixes the three problems of run `main`.
- **Scenes:** `--split eval-all` takes every checked generated scene of the eval seeds (seed % 5 == 4), whether
  or not the CP-SAT plan passed the MuJoCo check. That is 174 scenes: 115 plan_ok and 59 whose plan failed. The report
  gives all scenes, then each group.
- **Seeds:** the sim is **deterministic** (the same episode twice gives identical results, checked on 3 scenes x 2
  controllers), so repeating a run adds nothing. Seed 0 runs the scene as built. Seeds 1-2 jitter the start poses of
  the movable objects that rest on a surface with nothing in or on them: ±1 cm in x and y, ±5° about z
  (`--jitter-xy`, `--jitter-yaw`). This measures physical robustness, not noise.
- **Decoding:** `gnn-mask` (the best-scored step with an unvisited successor) and `gnn-search` (prior search, depth 3,
  top 3, leaf prior; a lone free arm decides masked), next to greedy `gnn`.

The 12 controllers are:
- m3d4: greedy, masked and search async, and greedy lockstep;
- CP-SAT: open, scratch, repair and makespan, each async and lockstep.

174 × 3 × 12 = 6264 episodes. Run `main` took 22 min for 1250 episodes at J 8, so expect about 2 h. `durations.json`
is reused from run `main`.

**Why `cpsat-open` fails some plan_ok scenes.** The scene check replays the plan blindly. `cpsat-open` stops as soon
as the observed state makes the rest of the plan invalid, even when the goal would still have been reached. In
g00134 the pear slid into the tray during the carrying move, one step early. These failures are deterministic, not
noise.

Smoke test (laptop, g00029 plan_ok and g00074 plan failed, 2 seeds):
- the jitter changes the episodes;
- on g00074, `cpsat-repair` succeeds by recovering, while all three m3d4 decodings fail the right arm's move to s2.

## Not covered yet

- Disturbances: exec/disturb.py scripts them only for env1, env2, env5 (not generated scenes). Recovery here comes
  from the executor's own failures (missed grasps, drops). Scripted disturbances on generated scenes are a follow-up;
  symbolic recovery is E2.
- TOM / SDAR heuristics and the LLM planner (on hold).

## Commands

See [train_machine.md](train_machine.md) §12.
