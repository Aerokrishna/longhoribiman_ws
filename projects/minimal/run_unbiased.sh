#!/bin/bash
# Unbiased MuJoCo baselines (exec/bench_mj.py; docs/baselines.md "Unbiased run"): every checked generated scene of the
# eval seeds (174: 115 whose CP-SAT plan passed the MuJoCo check + 59 whose plan failed), 3 seeds (seed 0 as built,
# seeds 1-2 with the start poses jittered by +-1 cm / +-5 deg), 12 controllers: m3d4 greedy / masked / search async and
# greedy lockstep, CP-SAT open / scratch / repair / makespan async and lockstep. 174 x 3 x 12 = 6264 episodes.
#
#   server:  bash run_unbiased.sh [J] [WORKERS] [RUN] 2>&1 | tee -a out/logs/unbiased.log
# Re-running resumes. Needs out/bench_mj/durations.json (from run_baselines.sh; kept so cpsat-makespan matches run main).
set -e
cd "$(dirname "$0")"
J=${1:-8}
WORKERS=${2:-4}
RUN=${3:-unbiased}
SEEDS=${SEEDS:-3}
export LHB_ROOT=${LHB_ROOT:-/mnt/extra_SSD/kpranav/gnn}
PY=${PY:-python}
mkdir -p out/logs
[ -f out/bench_mj/durations.json ] || { echo "out/bench_mj/durations.json missing: run run_baselines.sh first"; exit 1; }
CTLS="gnn:async gnn-mask:async gnn-search:async gnn:lockstep
      cpsat-open:async cpsat-open:lockstep cpsat-scratch:async cpsat-scratch:lockstep
      cpsat-repair:async cpsat-repair:lockstep cpsat-makespan:async cpsat-makespan:lockstep"
echo "== start $(date '+%F %T')  J $J  workers $WORKERS  run $RUN  seeds $SEEDS"
$PY exec/bench_mj.py run --run "$RUN" --split eval-all --seeds "$SEEDS" --ctl $CTLS -j "$J" --workers "$WORKERS" $EXTRA
$PY exec/bench_mj.py report --run "$RUN"
echo "== done $(date '+%F %T')"
