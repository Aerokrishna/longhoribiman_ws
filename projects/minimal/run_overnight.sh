#!/usr/bin/env bash
# Overnight round (about 9-10 h on 32 cores). Resumable: every finished step is skipped when the script is rerun.
#
#   bash run_overnight.sh [CORES]          e.g.  mkdir -p out/logs && bash run_overnight.sh 32 2>&1 | tee out/logs/overnight.log
#
#   0. evaluate the baseline m2 (graph without the blocked relation)
#   1. data: unlock_train (3000 tasks with take-out / cover / make-room blocking, async share 0.5),
#            large_train (1500 tasks, 6-10 objects, CP-SAT best plan in 60 s, no proof), held-out test sets
#   2. m3: trained from scratch with the blocked relation (MINIMAL_BLOCKED=1), 30 epochs
#   3. three DAgger rounds (dagger3-5: perturbations 0.25 incl. block / cover, async 0.5), each followed by a
#      6-epoch fine-tune: m3d1, m3d2, m3d3
#   4. evaluate every model on the same sets and pick the best with select_best.py -> out/best.txt
#
# Environment: PY (python with torch + ortools, default python), EPOCHS (30), DAGGER_TASKS (3000).
set -euo pipefail
cd "$(dirname "$0")"
CORES=${1:-32}
PY=${PY:-python}
EPOCHS=${EPOCHS:-30}
DAGGER_TASKS=${DAGGER_TASKS:-3000}
export MINIMAL_RELAX=0
mkdir -p out/logs
SETS="val:120 heldout_more heldout_combo heldout_newtype heldout_nested unlock unlock_heldout large_test"

log() { echo "== $* $(date '+%F %T')"; }
trained() { [ -f "out/$1/log.jsonl" ] && grep -q "\"epoch\": $2," "out/$1/log.jsonl"; }
evaluate() {   # run, blocked relation (0/1)
  if [ -s "out/$1/eval_large.json" ] && grep -q unlock_heldout "out/$1/eval_large.json"; then return; fi
  MINIMAL_BLOCKED=$2 $PY tests/eval_large.py --run "$1" --sets $SETS -j "$CORES" | tee "out/logs/eval_$1.log"
}

log "1a. held-out test sets"
[ -s data/unlock.jsonl ] || $PY tests/unlock_set.py --per-family 20 -j "$CORES"
[ -s data/unlock_heldout.jsonl ] || $PY tests/unlock_set.py --families cover_drawer cross_gate --per-family 30 \
  -j "$CORES" --out data/unlock_heldout.jsonl
[ -s data/large_test.jsonl ] || $PY large_set.py --split test --n 100 -j "$CORES"

log "0. evaluate the baseline m2"
evaluate m2 0

log "1b. training data"
$PY data.py --split unlock_train --async-share 0.5 --budget 60 -j "$CORES" | tee out/logs/data_unlock_train.log
$PY data.py --split large_train --no-proof --budget 60 --extra 1.4 -j "$CORES" | tee out/logs/data_large_train.log

export MINIMAL_BLOCKED=1
BASE="train dagger1 dagger2 unlock_train large_train"

log "2. m3 from scratch, blocked relation, $EPOCHS epochs"
trained m3 "$EPOCHS" || $PY train.py --run m3 --train $BASE --val val --eval val --epochs "$EPOCHS" \
  --eval-every 10 --threads "$CORES" --jobs "$CORES" | tee out/logs/train_m3.log
evaluate m3 1

log "3. DAgger rounds"
prev=m3
files="$BASE"
for r in 3 4 5; do
  run="m3d$((r - 2))"
  [ -s "data/dagger$r.jsonl" ] || $PY dagger.py --model "$prev" --round "$r" --data train unlock_train \
    --tasks "$DAGGER_TASKS" --cap 6 --p-perturb 0.25 --p-async 0.5 -j "$CORES" | tee "out/logs/dagger$r.log"
  files="$files dagger$r"
  trained "$run" 6 || $PY train.py --run "$run" --init "$prev" --train $files --val val --eval val --epochs 6 \
    --lr 5e-4 --eval-every 6 --threads "$CORES" --jobs "$CORES" | tee "out/logs/train_$run.log"
  evaluate "$run" 1
  prev=$run
done

log "4. select"
$PY select_best.py m2 m3 m3d1 m3d2 m3d3 | tee out/logs/select.log
log "done"
