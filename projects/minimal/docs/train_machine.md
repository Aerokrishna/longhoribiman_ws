# Training on the big machine (alakazam-ada)

| | |
|---|---|
| Login | `ssh kpranav@10.72.18.159` (the name `alakazam-ada` does not resolve from the laptop) |
| Project | `/mnt/extra_SSD/kpranav/gnn/minimal` |
| Environment | venv `/mnt/extra_SSD/kpranav/gnn/venv` (`source /mnt/extra_SSD/kpranav/gnn/venv/bin/activate`; no conda on the server): Python 3.10, torch (CPU), ortools 9.12.4544, numpy |
| Laptop copy | `~/longhoribiman_ws/projects/minimal` |

Optional, on the laptop, so that `alakazam` works instead of the IP: add to `~/.ssh/config`

```
Host alakazam
    HostName 10.72.18.159
    User kpranav
```

## 1. Copy code, data and model (on the laptop)

Training caches (`data/cache_*.pkl`, about 1 GB) are not copied; `train.py` rebuilds them.

```bash
rsync -av --exclude 'data/cache_*' --exclude '__pycache__' --exclude 'out/*' \
  ~/longhoribiman_ws/projects/minimal/ kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/
rsync -av ~/longhoribiman_ws/projects/minimal/out/m2 \
  kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/out/
```

## 2. Environment (on the server, once)

The server has no conda; the environment is a venv on the system Python 3.10 (already set up):

```bash
python3 -m venv /mnt/extra_SSD/kpranav/gnn/venv
source /mnt/extra_SSD/kpranav/gnn/venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install ortools==9.12.4544 numpy
```

## 3. Sanity check (about a minute)

```bash
cd /mnt/extra_SSD/kpranav/gnn/minimal && source ../venv/bin/activate
MINIMAL_RELAX=0 python tests/eval_large.py --run m2 --sets val:20 unlock:10 -j 8
```

Expected (as on 2026-11-16): val 20/20 for all modes; unlock greedy 3/10, mask 7/10, search 7/10.

## 4. One round of MCTS policy improvement

```bash
nproc                                       # number of cores: use it (minus a couple if shared) as CORES
tmux new -s mcts                            # detach: Ctrl-b d, re-attach: tmux attach -t mcts
cd /mnt/extra_SSD/kpranav/gnn/minimal && source ../venv/bin/activate
mkdir -p out/logs
PY=python bash run_mcts_round.sh 32 m2 1 2>&1 | tee out/logs/round1.log
```

`run_mcts_round.sh CORES PREV ROUND` runs:

| Step | What | Output |
|---|---|---|
| 1 | large tasks (6-10 objects) with CP-SAT's best plan in 60 s, no proof; skipped if the files exist | `data/large_{train,test}.jsonl` |
| 2 | evaluate PREV (greedy, mask, search) | `out/logs/eval_large_PREV.log` |
| 3 | MCTS labels with PREV's prior | `data/mctsROUND.jsonl`, `data/mctsROUND.summary.json`, `out/logs/mctsROUND.log` |
| 4 | fine-tune PREV on train + dagger1 + dagger2 + MCTS data (repeated) | `out/mcROUND/`, `out/logs/train_mcROUND.log` |
| 5 | evaluate the new model | `out/logs/eval_large_mcROUND.log` |

Settings (environment variables): `SIMS` (64), `REPEAT` (3), `EPOCHS` (6), `N_TRAIN` (400), `N_TEST` (100).
More simulations: `SIMS=128 PY=python bash run_mcts_round.sh 32 m2 1`.

Next round, starting from the new model:

```bash
mkdir -p out/logs && PY=python bash run_mcts_round.sh 32 mc1 2 2>&1 | tee out/logs/round2.log
```

## 5. Monitor

```bash
cd /mnt/extra_SSD/kpranav/gnn/minimal
tail -f out/logs/mcts1.log          # summary every 10 tasks
tail -f out/logs/train_mc1.log      # one line per epoch
cat data/mcts1.summary.json
```

## 6. Copy results back (on the laptop)

```bash
rsync -av kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/out/logs \
          kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/out/mc1 \
  ~/longhoribiman_ws/projects/minimal/out/
rsync -av 'kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/data/large_*.jsonl' \
          'kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/data/mcts1*' \
  ~/longhoribiman_ws/projects/minimal/data/
```

## 7. Is training helping?

A. MCTS must be a better expert than the policy (`data/mcts1.summary.json`, before trusting the training):
- `mcts_success` >= `greedy_mask_success`
- `steps_mcts_vs_greedy` < 1 (ideally <= 0.95), `mcts_shorter_than_greedy` much larger than `mcts_longer_than_greedy`
- `steps_mcts_vs_cpsat` near or below 1

If not, rerun with `SIMS=128` or `256` before training; otherwise the new model cannot improve.

B. No forgetting (`out/logs/train_mc1.log`): `val_acc` stays about 0.96, val rollout success about 0.99.

C. After training (`eval_large_m2.log` vs `eval_large_mc1.log`):
- `large_test/greedy`: success up, `steps/T` down, `<=T` up (the plain policy, without search, now does what the
  search found)
- the gap between `large_test/greedy` and `large_test/search` shrinks
- `val/*` and `unlock/*` are not worse

D. Over rounds: `steps_mcts_vs_cpsat` decreases from round 1 to round 2; a plateau means the loop has converged.

## 8. Overnight round (`run_overnight.sh`, about 9-10 h on 32 cores)

What it does (resumable: rerunning skips every finished step):

| Phase | What | Output |
|---|---|---|
| 1a | held-out test sets: `unlock` (trained blocking types), `unlock_heldout` (chained blocking, cross-object gating), `large_test` | `data/unlock*.jsonl`, `data/large_test.jsonl` |
| 0 | evaluate the baseline m2 | `out/logs/eval_m2.log` |
| 1b | training data: `unlock_train` (3000 tasks: take-out, cover, make-room; async 0.5), `large_train` (1500 tasks, 6-10 objects, CP-SAT plans without proof) | `data/unlock_train.jsonl`, `data/large_train.jsonl` |
| 2 | `m3` from scratch with the `blocked` relation (`MINIMAL_BLOCKED=1`), 30 epochs | `out/m3`, `out/logs/train_m3.log` |
| 3 | DAgger rounds 3-5 (perturbations 0.25 incl. `block` / `cover`, async 0.5), each + 6-epoch fine-tune | `data/dagger{3,4,5}.jsonl`, `out/m3d{1,2,3}` |
| 4 | evaluate all, pick the best by fixed rules (no regression vs m2 on val / held-out splits) | `out/logs/select.log`, `out/best.txt` |

Copy the new code (on the laptop; server data such as `large_test.jsonl` and `out/` are kept):

```bash
rsync -av --exclude 'data/cache_*' --exclude 'data/*smoke*' --exclude '__pycache__' --exclude 'out/*' \
  ~/longhoribiman_ws/projects/minimal/ kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/
```

Run (on the server):

```bash
tmux new -s night
cd /mnt/extra_SSD/kpranav/gnn/minimal && source ../venv/bin/activate
mkdir -p out/logs
PY=python bash run_overnight.sh 32 2>&1 | tee -a out/logs/overnight.log
```

If it stops (power, ssh, error): rerun the same command; finished steps are skipped.

`data/large_train.jsonl` is the labelled split written by `data.py` (records with `examples`). The 400 unlabelled
tasks that `large_set.py --split train` wrote for the MCTS round are in `data/large_mcts_tasks.jsonl`: on 2026-11-17
the two were mixed in one file and m3 training crashed with `KeyError: 'examples'`.

Monitor:

```bash
grep "^==" out/logs/overnight.log                   # which phase it is in
tail -n 3 out/logs/data_unlock_train.log out/logs/data_large_train.log
tail -n 2 out/logs/train_m3.log                     # one line per epoch
grep "round\|done" out/logs/dagger*.log             # DAgger success rate per round
cat out/logs/select.log                             # at the end
```

What to look at in the morning (`out/logs/select.log`, and `eval_*.log` per model):
- `unlock/greedy`: trained blocking types without masking; m2 had 29/100, expected to rise strongly
- `unlock_heldout/mask` and `/greedy`: blocking types never trained on (chained, cross-object gating): the
  generalisation result, with the blocked relation
- `large_test/greedy`: success and steps/T (m2: 86/100, x1.065)
- `val/*` and `heldout_*`: must not drop (the selection rule keeps m2 if they do)
- DAgger logs: disturbed-rollout success should rise from round 3 to 5

Copy results back (on the laptop):

```bash
rsync -av kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/out/logs \
          'kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/out/m3*' \
          kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn/minimal/out/best.txt \
  ~/longhoribiman_ws/projects/minimal/out/
```

Evaluating a new model later: models with the blocked relation need `MINIMAL_BLOCKED=1`
(`MINIMAL_BLOCKED=1 python tests/eval_large.py --run m3d3 -j 32`); m2, m2c, mc1 need `MINIMAL_BLOCKED=0`.

## 9. Coordination: MCTS + expert iteration in MuJoCo (`run_coord.sh`, 2026-11-19)

Needs the MuJoCo side on the server too: the workspace's `sim/` (skills, scenes, YCB assets, 77 MB) and armos
(`~/armos_ws/armos_core`, `armos_sim`, 110 MB). `sim/` goes to `/mnt/extra_SSD/kpranav/gnn/sim`; `LHB_ROOT` tells
`exec/sim_exec.py` where it is.

On the laptop:

```bash
S=kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn
rsync -av --exclude 'data/cache_*' --exclude '__pycache__' --exclude 'out/*' \
  ~/longhoribiman_ws/projects/minimal/ $S/minimal/
rsync -av ~/longhoribiman_ws/projects/minimal/out/m3d4 $S/minimal/out/
rsync -av --exclude '__pycache__' ~/longhoribiman_ws/sim $S/
rsync -av --exclude '__pycache__' --exclude '*.egg-info' --exclude build \
  ~/armos_ws/armos_core ~/armos_ws/armos_sim $S/armos/
```

On the server, once:

```bash
source /mnt/extra_SSD/kpranav/gnn/venv/bin/activate
pip install mujoco==3.10.0 PyYAML
pip install -e /mnt/extra_SSD/kpranav/gnn/armos/armos_core
pip install -e /mnt/extra_SSD/kpranav/gnn/armos/armos_sim
```

Check (about a minute; env6 should succeed in about 34 s sim time, both lines `"ok": true`):

```bash
cd /mnt/extra_SSD/kpranav/gnn/minimal && source ../venv/bin/activate
export LHB_ROOT=/mnt/extra_SSD/kpranav/gnn
MINIMAL_BLOCKED=1 python exec/run_sim.py env6 --run m3d4 | tail -2
MINIMAL_BLOCKED=1 python exec/mcts_rt.py --mode eval --net m3d4 --envs env6 --seeds 0 1 --out out/coord_check -j 2
free -g          # search keeps paused node processes (10-20 MB each); with < 64 GB use fewer jobs (first argument)
```

Run (tmux):

```bash
tmux new -s coord
cd /mnt/extra_SSD/kpranav/gnn/minimal && source ../venv/bin/activate && mkdir -p out/logs
LHB_ROOT=/mnt/extra_SSD/kpranav/gnn PY=python bash run_coord.sh 32 3 2>&1 | tee -a out/logs/coord.log
```

Re-running the same command resumes: finished stages are skipped. Environment overrides: `ENVS` (default
`env2 env4 env5 env6 drawer`; m3d4 fails env1 and env3), `SIMS` (32), `TOPK` (6), `EVAL_SEEDS` (`0 101 102 103`).

Copy back (laptop):

```bash
rsync -av $S/minimal/out/coord $S/minimal/out/logs/coord.log ~/longhoribiman_ws/projects/minimal/out/
rsync -av $S/minimal/out/coord_r1 $S/minimal/out/coord_r2 $S/minimal/out/coord_r3 $S/minimal/out/coord_r4 \
  ~/longhoribiman_ws/projects/minimal/out/
python coord_report.py          # the table: policy alone per round, search per round, seed 0 vs other layouts
```

## 10. Generated scenes + gated expert iteration (`scenegen.py`, `run_coord.sh`, 2026-11-20)

Copy as in §9 (the project, `out/m3d4`, `sim/`). `sim/envs/gen` can be generated on the server directly (the venv
has OR-Tools, MuJoCo, armos and torch), so it need not be copied.

```bash
cd /mnt/extra_SSD/kpranav/gnn/minimal && source ../venv/bin/activate && mkdir -p out/logs
export LHB_ROOT=/mnt/extra_SSD/kpranav/gnn
python scenegen.py make --seeds 0 1500 -j 32 2>&1 | tail -3                         # sample + CP-SAT, minutes
MINIMAL_BLOCKED=1 python scenegen.py check --gnn -j 32 2>&1 | tee out/logs/scenegen_check.log | tail -25
cat ../sim/envs/gen/index.json | head -30                                          # train / eval split, stats
```

`check` runs every scene's CP-SAT plan open loop in MuJoCo (and m3d4 in real time); only scenes whose plan works
enter `index.json` (every 5th seed is held out for eval). More seeds later: `make --seeds 1500 3000`, then `check`
again (it skips scenes checked already).

Then the gated loop on the generated scenes (tmux):

```bash
tmux new -s coordgen
LHB_ROOT=/mnt/extra_SSD/kpranav/gnn PY=python EXTRA="--episodes 96 --eval-n 100" \
  bash run_coord.sh 32 6 gen out/coord_gen 2>&1 | tee -a out/logs/coord_gen.log
```

Phase 0 check on the 5 hand-built scenes (2 rounds; the gate should stop regressions between rounds):

```bash
LHB_ROOT=/mnt/extra_SSD/kpranav/gnn PY=python bash run_coord.sh 32 2 ycb out/coord_ycb2 2>&1 | tee -a out/logs/coord_ycb2.log
```

Copy back and report: `rsync -av $S/minimal/out/coord_gen ~/longhoribiman_ws/projects/minimal/out/` then
`python coord_report.py out/coord_gen`.

## 11. Run A: discrete expert iteration on the generated scenes (`run_runA.sh`, 2026-11-24)

Changes since §10: every round is a sweep (`coord_loop.py --later sweep`; the value-head search lost env5 in the
phase-0 run), and the decision budget is 4 x the scene's plan steps, min 30 (`--max-steps-factor 4`). Each round
takes 96 train scenes in turn (all 432 over the run); the gate uses all 115 eval scenes. The server already has
`out/m3d4` and `sim/envs/gen` (do not copy `envs/gen` over it).

```bash
# laptop: copy the code
S=kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn
rsync -av --exclude 'data/cache_*' --exclude '__pycache__' --exclude 'out/*' \
  ~/longhoribiman_ws/projects/minimal/ $S/minimal/
# server
tmux new -s runA
cd /mnt/extra_SSD/kpranav/gnn/minimal && source ../venv/bin/activate && mkdir -p out/logs
bash run_runA.sh 32 6 96 2>&1 | tee -a out/logs/runA.log
```

Monitor: `tail -f out/logs/runA.log` (one line per gate), `cat out/coord_runA/state.json`. Copy back:
`rsync -av $S/minimal/out/coord_runA ~/longhoribiman_ws/projects/minimal/out/`, then
`python coord_report.py out/coord_runA`.

## 12. Baselines in MuJoCo (`run_baselines.sh`, 2026-11-25)

m3d4 vs CP-SAT open / scratch / repair / makespan, each async and strict lockstep, on the 115 eval scenes
([baselines.md](baselines.md)). The server venv has OR-Tools and MuJoCo; `out/m3d4` and `sim/envs/gen` are already
there.

```bash
# laptop: copy the code
S=kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn
rsync -av --exclude 'data/cache_*' --exclude '__pycache__' --exclude 'out/*' \
  ~/longhoribiman_ws/projects/minimal/ $S/minimal/
# server
tmux new -s baselines
cd /mnt/extra_SSD/kpranav/gnn/minimal && source ../venv/bin/activate && mkdir -p out/logs
bash run_baselines.sh 8 4 main 2>&1 | tee -a out/logs/baselines.log
```

8 episodes in parallel x 4 CP-SAT threads = 32 cores. First it measures action durations (m3d4 on 100 train scenes)
and fits the duration model, then runs 10 controllers x 115 scenes (1150 episodes), then the report. Re-running
resumes. Options: `REFIT=1` (measure durations again), `DUR_N=100`, `EXTRA="--scenes @file --ctl gnn:async ..."`.

Monitor: `tail -f out/logs/baselines.log`. Copy back and report:
`rsync -av $S/minimal/out/bench_mj ~/longhoribiman_ws/projects/minimal/out/` then
`python exec/bench_mj.py report --run main`.

## 13. Unbiased baselines (`run_unbiased.sh`, 2026-11-25)

174 eval scenes (plan_ok or not) x 3 seeds (jittered start poses) x 12 controllers = 6264 episodes
([baselines.md](baselines.md), "Unbiased run"). It needs `out/bench_mj/durations.json` from §12 (already on the server).

```bash
# laptop: copy the code
S=kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/gnn
rsync -av --exclude 'data/cache_*' --exclude '__pycache__' --exclude 'out/*' \
  ~/longhoribiman_ws/projects/minimal/ $S/minimal/
# server
tmux new -s unbiased
cd /mnt/extra_SSD/kpranav/gnn/minimal && source ../venv/bin/activate && mkdir -p out/logs
bash run_unbiased.sh 8 4 unbiased 2>&1 | tee -a out/logs/unbiased.log
# laptop: copy back (without the per-episode logs) and report
rsync -av --exclude 'logs/' $S/minimal/out/bench_mj/unbiased ~/longhoribiman_ws/projects/minimal/out/bench_mj/
rsync -av $S/minimal/out/logs/unbiased.log ~/longhoribiman_ws/projects/minimal/out/logs/
python exec/bench_mj.py report --run unbiased
```

Progress: `wc -l out/bench_mj/unbiased/episodes.jsonl` (6264 when done). Re-running resumes. `SEEDS=1` for a quick
pass without jitter.

## 14. Expert iteration with the PUCT search (`run_ei2.sh`, 2026-12-11)

The search changed (memory/2026-12-10.md): `mcts_rt.py --mode puct` (m3d4's top 3 at every node, full rollouts,
best-cost backup, 128 rollouts per decision, rollout early stop). In a go / no-go on 36 train scenes it solved 36 vs
m3d4's 24, makespan −7.9% on the common ones, none slower. `run_ei2.sh` does everything:

1. new scenes: `scenegen.py make --seeds 1500 6000 --balance` (rearrangement / articulation / assembly equally),
   `check --gnn`, `index --test-from 5400` (seeds ≥ 5400 = test split, only in the final report);
2. `coord_loop.py --later puct --train-jitter`: per round, search on EPISODES train scenes at layout seed k + 1,
   policy-only training on all rounds' data (3 epochs), strict gate (success not lower AND cost lower) on the eval
   scenes, policy alone; final report on the test split (as built + 2 jittered layouts).

**Memory.** One search episode holds about 1.5 GB (each tree node is a paused MuJoCo process). The script sets
JOBS = min(CORES − 2, (free GB − 8) / 1.5) from MemAvailable at start (override: `JOBS=16 bash run_ei2.sh ...`). In
`mcts_rt.py` an episode waits for 4 GB free before it starts, and a decision stops simulating below 2 GB free.
Check `mem_limited` in `out/coord_ei2/r*/summary_puct.json`: if it is not 0, the search was cut short; lower JOBS.

**Time** (estimate): scenes 3-4 h on 30 cores; then about 4 h per round of 192 episodes with 24 jobs (median 18 min
per episode, long tail on scenes m3d4 fails). Defaults: 12 rounds (0-11), about 2.5 days in total.

Runs from a **git clone** of the repo on the server (not the rsync copy of §1-13): the clone has `sim/` and
`out/m3d4/model.pt`; the new scenes are generated into the clone's `sim/envs/gen`. The existing venv already has
mujoco, ortools and armos (§9). The repo is private: `git clone` asks for a GitHub token (or use an SSH key).

```bash
# server, once
cd /mnt/extra_SSD/kpranav && git clone https://github.com/Aerokrishna/longhoribiman_ws.git
# server, every run (after a push from the laptop: git pull)
cd /mnt/extra_SSD/kpranav/longhoribiman_ws && git pull
free -g                                  # the free memory sets the number of jobs
tmux new -s ei2
cd /mnt/extra_SSD/kpranav/longhoribiman_ws/projects/minimal && source /mnt/extra_SSD/kpranav/gnn/venv/bin/activate
mkdir -p out/logs && bash run_ei2.sh 32 11 192 2>&1 | tee -a out/logs/ei2.log
```

Monitor: `tail -f out/logs/ei2.log` (one line per gate), `cat out/coord_ei2/state.json`, memory with
`free -g`. Copy back (laptop): `R=kpranav@10.72.18.159:/mnt/extra_SSD/kpranav/longhoribiman_ws/projects/minimal/out;
rsync -av $R/coord_ei2 $R/logs/ei2.log $R/ei2_c* ~/longhoribiman_ws/projects/minimal/out/`.
