#!/bin/bash
# Phases 0 + 1 on the server (mcts_ei.md; train_machine.md §10), one after the other:
#   step 2  generate scenes (scenegen.py make: sample + CP-SAT) and check them in MuJoCo (plan open loop + m3d4)
#   step 3  2 rounds of gated expert iteration on the 5 hand-built scenes (run_coord.sh ycb)
#
#   server:  bash run_phase01.sh [CORES] [SEEDS] 2>&1 | tee -a out/logs/phase01.log
# Re-running resumes: make overwrites, check skips scenes checked already, run_coord.sh resumes from its state file.
set -e
cd "$(dirname "$0")"
CORES=${1:-32}
SEEDS=${2:-1500}
export LHB_ROOT=${LHB_ROOT:-/mnt/extra_SSD/kpranav/gnn}
export PY=${PY:-python}
export MINIMAL_BLOCKED=1 MINIMAL_RELAX=0
mkdir -p out/logs

echo "== step 2: scenes, seeds 0..$SEEDS  $(date '+%F %T')"
if [ ! -f "$LHB_ROOT/sim/envs/gen/index.json" ]; then
  $PY scenegen.py make --seeds 0 "$SEEDS" -j "$CORES" 2>&1 | tail -3
fi
$PY scenegen.py check --gnn -j "$CORES" > out/logs/scenegen_check.log 2>&1
tail -25 out/logs/scenegen_check.log

echo "== step 3: 2 rounds on the hand-built scenes  $(date '+%F %T')"
bash run_coord.sh "$CORES" 2 ycb out/coord_ycb2 2>&1 | tee -a out/logs/coord_ycb2.log

echo "== phases 0+1 done  $(date '+%F %T')"
