#!/bin/bash
# Expert iteration with MCTS in the real-time executor, with a gate (mcts_ei.md; coord_loop.py does the work).
#
#   bash run_coord.sh [CORES] [ROUNDS] [SCENES] [OUT]       SCENES: gen (sim/envs/gen/index.json, default) or ycb
#   server:  LHB_ROOT=/mnt/extra_SSD/kpranav/gnn PY=python bash run_coord.sh 32 6 gen out/coord_gen 2>&1 | tee -a out/logs/coord_gen.log
# More options (EXTRA): --episodes 64 (train scenes per round), --sims 32, --topk 6, --horizon 3, --eval-n 0.
# Re-running the same command resumes (state in OUT/state.json).
set -e
cd "$(dirname "$0")"
CORES=${1:-12}
ROUNDS=${2:-6}
SCENES=${3:-gen}
OUT=${4:-out/coord_$SCENES}
PY=${PY:-"env -u PYTHONNOUSERSITE $HOME/.venvs/armos_ws/bin/python"}
export MINIMAL_BLOCKED=1 MINIMAL_RELAX=0
echo "== start $(date '+%F %T')  cores $CORES  rounds $ROUNDS  scenes $SCENES -> $OUT"
$PY coord_loop.py --scenes "$SCENES" --rounds "$ROUNDS" -j "$CORES" --out "$OUT" $EXTRA
$PY coord_report.py "$OUT"
echo "== done $(date '+%F %T')"
