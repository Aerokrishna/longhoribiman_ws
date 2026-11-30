#!/usr/bin/env bash
# E2 (2026-11-18): recovery benchmark, GNN policy vs CP-SAT replanning (scratch and repair), closed loop with
# disturbances (tests/bench_reactive.py). Resumable: rerun the same command and finished episodes are skipped.
# Run it after E1 has finished, not alongside it: both measure time.
#
#   bash run_e2.sh [RUN] [CORES]       e.g.  PY=python bash run_e2.sh m3d4 32 2>&1 | tee -a out/logs/e2.log
#
#   1. initial CP-SAT plan per task (100 s, satisficing then minimised), shared by both CP-SAT controllers
#   2. GNN mask + search, p in P
#   3. CP-SAT repair (reuse -> patch -> hinted replan), p in P
#   4. CP-SAT scratch (full replan after every disturbance), p in P
#   5. report -> out/bench/e2_report_RUN.txt
#
# Environment: PY (python), P ("0 0.1 0.25"), REPLAN_BUDGET (30 s per disturbance), POLISH (2 s), WORKERS (8 CP-SAT
# threads), CP_J (CORES / WORKERS episodes in parallel), SETS (val:60 unlock_heldout:60 heldout_more large_test:50).
set -euo pipefail
cd "$(dirname "$0")"
RUN=${1:-m3d4}
CORES=${2:-32}
PY=${PY:-python}
P=${P:-0 0.1 0.25}
REPLAN_BUDGET=${REPLAN_BUDGET:-30}
POLISH=${POLISH:-2}
WORKERS=${WORKERS:-8}
CP_J=${CP_J:-$((CORES / WORKERS))}
SETS=${SETS:-val:60 unlock_heldout:60 heldout_more large_test:50}
export MINIMAL_RELAX=0
export MINIMAL_BLOCKED=1
mkdir -p out/logs out/bench
CP="--sets $SETS --p $P --replan-budget $REPLAN_BUDGET --polish $POLISH --workers $WORKERS -j $CP_J"

log() { echo "== $* $(date '+%F %T')"; }

log "1. initial CP-SAT plans"
$PY tests/bench_reactive.py init --sets $SETS --budget 100 --workers "$WORKERS" -j "$CP_J"

log "2. GNN $RUN"
$PY tests/bench_reactive.py run --ctl gnn-mask gnn-search --run "$RUN" --sets $SETS --p $P -j "$CORES"

log "3. CP-SAT repair"
$PY tests/bench_reactive.py run --ctl cpsat-repair $CP

log "4. CP-SAT scratch"
$PY tests/bench_reactive.py run --ctl cpsat-scratch $CP

log "5. report"
$PY tests/bench_reactive.py report --run "$RUN"
log "done"
