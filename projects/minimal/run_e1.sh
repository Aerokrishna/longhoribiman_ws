#!/usr/bin/env bash
# E1 (2026-11-18): scale benchmark, GNN policy vs CP-SAT (tests/bench_scale.py). Resumable: rerun the same command
# and every finished task is skipped.
#
#   bash run_e1.sh [RUN] [CORES]       e.g.  PY=python bash run_e1.sh m3d4 32 2>&1 | tee -a out/logs/e1.log
#
#   0. tasks: data/bench_scale.jsonl (360 tasks: mix 4-20 objects x 30, transfer / swap / chain / multigate scaled
#      past the stress set x 10); made once, never overwritten
#   1. GNN (greedy, mask, search), 1 thread per episode, CORES in parallel
#   2. CP-SAT teacher (as used for labelling, 1 worker), 100 s, TEACHER_J tasks in parallel
#   3. CP-SAT sat (satisficing first, then minimise), 100 s, SAT_WORKERS workers x SAT_J tasks
#   4. report -> out/bench/report_RUN.txt
# The steps run one after the other so that no method's timing competes with another's for cores.
#
# Environment: PY (default python), BUDGET (100, at most 100), TEACHER_J (16: memory, ~1-2 GB per large task),
# SAT_WORKERS (8), SAT_J (CORES / SAT_WORKERS).
set -euo pipefail
cd "$(dirname "$0")"
RUN=${1:-m3d4}
CORES=${2:-32}
PY=${PY:-python}
BUDGET=${BUDGET:-100}
TEACHER_J=${TEACHER_J:-16}
SAT_WORKERS=${SAT_WORKERS:-8}
SAT_J=${SAT_J:-$((CORES / SAT_WORKERS))}
export MINIMAL_RELAX=0
export MINIMAL_BLOCKED=1
mkdir -p out/logs out/bench

log() { echo "== $* $(date '+%F %T')"; }

log "0. tasks"
[ -s data/bench_scale.jsonl ] || $PY tests/bench_scale.py make | tee out/logs/e1_make.log

log "1. GNN $RUN"
$PY tests/bench_scale.py gnn --run "$RUN" -j "$CORES"

log "2. CP-SAT teacher, $BUDGET s"
$PY tests/bench_scale.py cpsat --config teacher --budget "$BUDGET" -j "$TEACHER_J"

log "3. CP-SAT sat, $BUDGET s, $SAT_WORKERS workers x $SAT_J"
$PY tests/bench_scale.py cpsat --config sat --budget "$BUDGET" --workers "$SAT_WORKERS" -j "$SAT_J"

log "4. report"
$PY tests/bench_scale.py report --run "$RUN" --budgets 1 10 100
log "done"
