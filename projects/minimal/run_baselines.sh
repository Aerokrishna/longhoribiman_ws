#!/bin/bash
# Baselines in MuJoCo (exec/bench_mj.py; docs/baselines.md): measured action durations -> duration model, then m3d4 and
# the CP-SAT controllers (open / scratch / repair / makespan), each async and strict lockstep, on the eval scenes.
#
#   server:  bash run_baselines.sh [J] [WORKERS] [RUN] 2>&1 | tee -a out/logs/baselines.log
# J episodes in parallel, WORKERS CP-SAT threads each (J x WORKERS <= cores). Re-running resumes.
set -e
cd "$(dirname "$0")"
J=${1:-8}
WORKERS=${2:-4}
RUN=${3:-main}
export LHB_ROOT=${LHB_ROOT:-/mnt/extra_SSD/kpranav/gnn}
PY=${PY:-python}
mkdir -p out/logs
echo "== start $(date '+%F %T')  J $J  workers $WORKERS  run $RUN"
if [ ! -f out/bench_mj/durations.json ] || [ "${REFIT:-0}" = 1 ]; then
  $PY exec/bench_mj.py durations collect -n ${DUR_N:-100} -j $((J * WORKERS))
  $PY exec/bench_mj.py durations fit
fi
$PY exec/bench_mj.py run --run "$RUN" -j "$J" --workers "$WORKERS" $EXTRA
$PY exec/bench_mj.py report --run "$RUN"
echo "== done $(date '+%F %T')"
