# CP-SAT teacher vs GNN policy (started 2026-11-18)

Question: is the GNN policy better than running the CP-SAT teacher itself? The paper gives two grounds
(RAL_draft.tex, "Why a learned policy"):

1. **Latency**: a CP-SAT plan takes from under a second to over a minute; the policy decides in milliseconds, so it
   can react at every event (disturbance, one arm finishing while the other moves).
2. **Scale**: proving optimality becomes intractable as tasks grow; a policy query grows with the scene graph and
   the number of legal candidates, not with the horizon.

The current evidence compares against the labelling configuration of the teacher (1 worker, horizon grown from 12,
proved-optimal plans), not against the best online use of CP-SAT. Two experiments test the claims against
stronger baselines:

| | Tests | Script | Status |
|---|---|---|---|
| E1 | scale | `tests/bench_scale.py`, `run_e1.sh` | done 2026-11-18 |
| E2 | latency / recovery | `tests/bench_reactive.py`, `run_e2.sh` | done 2026-11-18 |

No duration model is used anywhere; time is decision / planning time.

---

## E1: scale

### Setup

- **Tasks** (`data/bench_scale.jsonl`, 360): training module / structure types, only larger.
  - mix-N: random training modules (no held-out container types) added until exactly N movable objects,
    N in 4, 6, 8, 10, 12, 15, 20; 30 per size.
  - Structure families scaled past the stress set: transfer k 4-10, swap n 4-8, chain n 5-12, multigate m 3-5;
    10 per size.
- **Methods**
  - GNN m3d4: greedy, mask, search (as `eval_large.py`), 1 thread; step limit 10 x objects + 20, no reference plan used.
  - CP-SAT **teacher**: labelling configuration (1 worker, H 12, +8 while proved infeasible), H_max raised from
    68 to 400 so the horizon is never the limit; minimise joint steps.
  - CP-SAT **sat**: strongest plain variant found, 8 workers, one horizon 3 x objects + 12 (x1.5 if proved
    infeasible), any plan first (no objective), then minimise from it (hinted).
- **Budget** 100 s per task (cap). Every improving CP-SAT plan is logged with its time, so quality at 1, 3, 10, 30 s
  comes from the same run. Lower bound = max(last infeasible horizon + 1, solver bound). Every plan is replayed with
  `rules.py`.

Choosing the CP-SAT baseline (laptop, 30 s, 4 workers):

| Variant | 10 objects | 20 objects |
|---|---|---|
| teacher ladder | no plan (stuck proving H=28 infeasible) | no plan |
| horizon 6n+12 | no plan (69k variables) | no plan (280k variables) |
| sat (3n+12, any plan first) | plan in 24 s (T 42) | no plan |

### Run

alakazam-ada, 2026-11-18 12:38-14:00 (GNN 1 min, teacher 17 min at 16 parallel, sat 63 min at 4 x 8 workers).
Report: `out/bench/report_m3d4.txt`; per task: `out/bench/{gnn_m3d4,cpsat_teacher,cpsat_sat}.jsonl`.

### Results

**Impossible tasks.** 19 of 360 tasks have no plan within the step limit: CP-SAT proves every horizon infeasible
(mix-4/19 up to H = 300, about 1 s per horizon). The generator can produce impossible module combinations;
training keeps only tasks with a proved plan, the benchmark did not filter. The report leaves them out (341 tasks).
11 more (mix-12/15/20) are unsolved by every method and not proved impossible; probably also impossible, so the
GNN's success at 15-20 objects is a lower bound.

**Solved / solvable**

| Cell | GNN search | teacher 10 s | teacher 100 s | sat 10 s | sat 100 s |
|---|---|---|---|---|---|
| mix 4 | 29/29 | 29 | 29 | 29 | 29 |
| mix 6 | 27/27 | 27 | 27 | 27 | 27 |
| mix 8 | 28/28 | 22 | 28 | 27 | 28 |
| mix 10 | 23/25 | 3 | 23 | 11 | 24 |
| mix 12 | **22/23** | 0 | 6 | 0 | 18 |
| mix 15 | **24/29** | 0 | 2 | 0 | 5 |
| mix 20 | **25/30** | 0 | 0 | 0 | 0 |
| chain 5 / 7 / 9 / 12 | 10 / 10 / 10 / **10** | 10 / 10 / 2 / 0 | 10 / 10 / 10 / 0 | 10 / 10 / 3 / 0 | 10 / 10 / 10 / 8 |
| transfer 4 / 6 / 8 / 10 | 10 / 10 / 10 / **10** | 10 / 10 / 3 / 0 | 10 / 10 / 10 / 5 | 10 / 10 / 6 / 0 | 10 / 10 / 10 / 7 |
| swap 4 / 5 / 6 / 8 | all | 10 / 10 / 10 / 5 | all | all | all |
| multigate 3 / 4 / 5 | all | all | all | all | all |
| **total** (341) | 328 | 191 | 250 | 213 | 276 |

- GNN mask solves 327, nearly the same as search.
- On tasks where CP-SAT found a plan, the GNN failed only 2 (mix-10/20, mix-10/23).
- All GNN failures end at the step limit (wandering), none stuck without a legal step.

**Plan quality** (where a reference exists)

| | GNN search steps / reference |
|---|---|
| proved optimum, mix 4 / 6 / 8 / 10 | 1.04 / 1.05 / 1.11 / 1.24 (n = 29 / 27 / 28 / 15) |
| proved optimum, structure families | 1.01-1.18 (chain 9: 1.18, swap 8: 1.16) |
| unproved CP-SAT plan, mix 12 / 15 | 0.99 / 1.00 |
| mix 15 / 20, no CP-SAT plan | unknown (best / lower bound 2.1 / 2.5, but the bound is weak) |

Head to head, GNN search vs sat @ 100 s on tasks both solve: CP-SAT shorter 146, equal 110, GNN shorter 18.

**Time** (median over tasks)

| Objects | GNN mask / decision | GNN search / decision | GNN search / task | CP-SAT first plan (solved) |
|---|---|---|---|---|
| 4 | 5 ms | 25 ms | 0.3 s | 0.5-0.7 s |
| 8 | 5 ms | 42 ms | 1.0 s | 4-5 s |
| 10 | 7.5 ms | 52 ms | 2.2 s | 12-36 s |
| 12 | 7 ms | 72 ms | 3.3 s | 37 s |
| 15 | 10 ms | 109 ms | 6.8 s | 61-83 s |
| 20 | 15 ms | 179 ms | 12 s | none within 100 s |

Legal joint steps at s0 grow from 29 (4 objects) to 749 (20); GNN cost follows that, CP-SAT's follows the horizon.

### Verdict

- **Scale claim holds**, stated precisely: from about 12 objects at a 100 s budget (about 8-10 objects at 10 s),
  CP-SAT, even with 8 threads, stops finding plans while the GNN keeps solving (mix 20: 25/30 vs 0/30).
- **At 8 objects or fewer CP-SAT is better offline**: it solves everything within 100 s with 4-24% shorter plans. The
  GNN's advantage there has to come from recovery (E2), not scale.
- Abstract's "Y% of its plan quality": about 90-96% on tasks with a proved optimum, falling with size.

### Follow-ups

- Hybrid: CP-SAT hinted with the GNN's plan on 12-20 objects: gives a quality reference where none exists, and is
  a credible system in itself.
- Filter impossible tasks at `make` time, not only in the report.

---

## E2: recovery under disturbances

### Setup

- Closed loop, lockstep joint steps. Before each step after the first, a disturbance from `perturb.py` (move, drop,
  joint, slip, knock, block, cover) with probability p in {0, 0.1, 0.25}. Whether step i is disturbed and the
  random choices come from a seed fixed per (task, p, i), so all controllers share the schedule.
- Tasks: val:60 (1-5 objects), unlock_heldout:60 (precedence types not in training), heldout_more (6-8),
  large_test:50 (6-10). Step limit 10 x objects + 20.
- Controllers
  - **gnn-mask**, **gnn-search**: decide every step.
  - **cpsat-scratch**: execute the plan; full replan after every disturbance.
  - **cpsat-repair**: execute the plan; after a disturbance, in order:
    1. reuse: a suffix of the old plan is still valid from the new state and reaches the goal (replay);
    2. patch: CP-SAT bridge of at most 8 steps from the new state to any later state of the old plan (or the goal),
       minimising bridge steps + old steps still to run;
    3. replan: full CP-SAT plan hinted with the old plan.
  - Both CP-SAT controllers start from the same initial plan (100 s). A replan is satisficing, then polished for
    2 s, within 30 s per disturbance, 8 threads; no plan within 30 s ends the episode.
- Metrics: success and failure reason; steps / best controller on the same (task, p); disturbances per episode;
  recovery latency (disturbance to next chosen step) p50 / p95 / max and share over 0.1 / 1 / 10 s; how CP-SAT
  recovered; decision time per episode; head-to-head success.

### Smoke test (laptop, 14 tasks of at most 8 objects, p = 0.25, 2 CP-SAT threads)

| Controller | Success | Steps / best | Recovery p50 / p95 | Decision time / episode |
|---|---|---|---|---|
| gnn-mask | 11/14 | 1.27 | 7 ms / 24 ms | 0.36 s |
| gnn-search | 11/14 | 1.25 | 69 ms / 195 ms | 2.7 s |
| cpsat-scratch | 9/14 | 1.07 | 8.4 s / 14 s | 46 s |
| cpsat-repair | **13/14** | 1.12 | 0.8 s / 8.1 s | 5.7 s |

- Repair recovered by patch 39, reuse 7, replan 3: a strong baseline at small sizes.
- GNN wins latency by about 100x at the median and beats scratch replanning; it does not beat repair on success
  here. Its 3 failures are step-limit (plans too long under heavy disturbance), not wrong moves.
- Caveat: longer episodes receive more disturbances (GNN 6.3 vs repair 3.6 per episode); if this matters, switch to
  a fixed number of disturbances per episode.

### Run

alakazam-ada, 2026-11-18 14:18-15:02 (init 8 min, GNN 1 min, repair 5 min, scratch 30 min; 8 CP-SAT threads x 4).
Report: `out/bench/e2_report_m3d4.txt`; per episode: `out/bench/e2_{gnn-mask_m3d4,gnn-search_m3d4,cpsat-repair,cpsat-scratch}.jsonl`.

### Results

6 large_test tasks (8-10 objects) have no initial CP-SAT plan in 100 s and the GNN fails all 6 at p = 0 as well:
probably impossible, as in E1. Left out below (187 tasks).

**Success (187 tasks)**

| p | gnn-mask | gnn-search | cpsat-scratch | cpsat-repair |
|---|---|---|---|---|
| 0 | 186 | 187 | 187 | 187 |
| 0.1 | 178 | 178 | 163 | **179** |
| 0.25 | 164 | 163 | 140 | **166** |

- Head to head at p = 0.25: gnn-search only 10, repair only 10; vs scratch: GNN only 30, scratch only 4.
- By size at p = 0.25 (GNN mask / repair / scratch): 6 objects 16 / 16 / 11, 8 objects 10 / 10 / 5, 9 objects 6 / 9 / 2
  (of 12), 10 objects 8 / 6 / 0 (of 10). Small cells; no clear size trend between GNN and repair.
- Plan length: steps / best 1.15 (GNN) vs 1.19 (repair) at p = 0.25; at p = 0, CP-SAT 1.00 vs GNN 1.08.

**Recovery latency (all sets)**

| p = 0.25 | p50 | p95 | max | > 1 s | > 10 s | decision time / episode |
|---|---|---|---|---|---|---|
| gnn-mask | 6 ms | 10 ms | 12 ms | 0% | 0% | 0.2 s |
| gnn-search | 41 ms | 100 ms | 305 ms | 0% | 0% | 1.4 s |
| cpsat-repair | 362 ms | 4.7 s | 36.5 s | 10% | 3% | 4.8 s |
| cpsat-scratch | 5.1 s | 11.0 s | 45.4 s | 86% | 7% | 27.8 s |

Repair p50 rises with size: val 0.22 s, heldout_more 0.37 s, large_test 0.51 s (p95 9.2 s). Repair recovered
by patch 647, reuse 72, replan 44, and replan-timeout 20 (p = 0.25). Max latencies above the 30 s budget come from
model building, which the budget does not count.

**Failures**

- GNN: all step-limit (wandering).
- CP-SAT: replan-timeout (no plan within 30 s). The last disturbance before every one of the 28 replan-timeouts
  (repair, both p) was a `move`. The 7 with at most 5 objects were reproduced: in 6 of them the disturbed state is proved
  infeasible up to H = 160. For example, val/q-r-500051: `move` puts the two-arm object h1 on r1, which only the
  right arm reaches. **`perturb.py` `move` ignores reachability, so some disturbances make the task impossible**;
  whichever controller meets one fails (the GNN by step-limit).
- Exposure: the disturbance schedule is per step index, not per state, so trajectories that diverge meet different
  disturbances; GNN episodes are longer and get more (1009 vs 807 at p = 0.25). Failures per 100 disturbances:
  GNN 2.3, repair 2.6, scratch 4.6 (p = 0.25); 3.1 / 3.1 / 6.6 (p = 0.1).

### Verdict

- **Latency claim holds strongly**: GNN mask 6 ms median and 12 ms worst case vs repair 0.36 s median, 4.7 s p95, 36 s
  worst; 10% of repair recoveries exceed 1 s, none of the GNN's.
- **Robustness: parity with plan repair, not better.** Same success (164-166 / 187) and failures per disturbance.
  Clearly better than scratch replanning (+23 at p = 0.25, 30 vs 4 head to head).
- What can be claimed: equal robustness to a strong repair baseline at about 1/60 of its median reaction time,
  with a bounded worst case and no solver.
- The success comparison cannot show latency mattering, because the world waits for the planner (lockstep).

### Follow-ups

- Fix `perturb.py` `move` (a two-arm object only where both arms reach), or skip disturbances that make the task
  infeasible; rerun.
- Real-time budget: rerun repair with `REPLAN_BUDGET=1` and `0.1` (failure if no step in time); cheap, shows where
  CP-SAT breaks when it must answer in time.
- E3 (MuJoCo): the world keeps moving while CP-SAT plans.

---

## Commands

Copy (laptop):

```bash
cd ~/longhoribiman_ws/projects/minimal
rsync -av run_e1.sh run_e2.sh kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/
rsync -av tests/bench_scale.py tests/bench_reactive.py kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/tests/
rsync -av data/bench_scale.jsonl kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/data/
```

Run (server, in tmux, one at a time: both measure time):

```bash
cd /mnt/extra_SSD/kpranav/gnn/minimal && source ../venv/bin/activate
PY=python bash run_e1.sh m3d4 32 2>&1 | tee -a out/logs/e1.log     # ~1.5-3 h
PY=python bash run_e2.sh m3d4 32 2>&1 | tee -a out/logs/e2.log     # ~2.5-3.5 h
grep "^==" out/logs/e2.log                                          # progress
```

Both scripts resume where they stopped. Settings: E1 `BUDGET`, `TEACHER_J`, `SAT_WORKERS`, `SAT_J`; E2 `P`,
`REPLAN_BUDGET`, `POLISH`, `WORKERS`, `CP_J`, `SETS`.

Copy back (laptop) and report:

```bash
rsync -av kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/out/bench/ out/bench/
python tests/bench_scale.py report --run m3d4 --budgets 10 100
python tests/bench_reactive.py report --run m3d4
```
