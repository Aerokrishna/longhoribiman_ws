#!/usr/bin/env bash
# Round 6 (2026-11-17): DAgger from m3d2 with the precedence / bottleneck structures (generator.STRUCT, split
# struct_train) -> m3d4. Resumable: every finished step is skipped when the script is rerun.
#
#   bash run_round6.sh [CORES]       e.g.  bash run_round6.sh 32 2>&1 | tee -a out/logs/round6.log
#
#   1. data: struct_train (2,200 tasks: transfer through shared spots incl. a busy one, cyclic swaps, make-room
#      chains, full containers, one joint gating two compartments, the sided cupboard; the stress set's larger sizes
#      are held out), async share 0.5
#   2. DAgger round 6: m3d2 rolled out on train + unlock_train + struct_train (perturbations 0.25, async 0.5)
#   3. m3d4: fine-tune from m3d2 on everything so far + struct_train + dagger6, 6 epochs
#   4. evaluate m3d4 on the overnight sets and the stress set (m3d2's stress result: out/m3d2/stress_d3.jsonl), select
#
# Environment: PY (python with torch + ortools, default python), DAGGER_TASKS (3000). Needs data/stress.jsonl.
set -euo pipefail
cd "$(dirname "$0")"
CORES=${1:-32}
PY=${PY:-python}
DAGGER_TASKS=${DAGGER_TASKS:-3000}
export MINIMAL_RELAX=0
export MINIMAL_BLOCKED=1
mkdir -p out/logs
SETS="val:120 heldout_more heldout_combo heldout_newtype heldout_nested unlock unlock_heldout large_test"

log() { echo "== $* $(date '+%F %T')"; }
trained() { [ -f "out/$1/log.jsonl" ] && grep -q "\"epoch\": $2," "out/$1/log.jsonl"; }

log "1. struct_train"
[ -s data/struct_train.jsonl ] || $PY data.py --split struct_train --async-share 0.5 --budget 60 -j "$CORES" \
  | tee out/logs/data_struct_train.log

log "2. DAgger round 6 from m3d2"
[ -s data/dagger6.jsonl ] || $PY dagger.py --model m3d2 --round 6 --data train unlock_train struct_train \
  --tasks "$DAGGER_TASKS" --cap 6 --p-perturb 0.25 --p-async 0.5 -j "$CORES" | tee out/logs/dagger6.log

log "3. m3d4: fine-tune from m3d2"
FILES="train dagger1 dagger2 unlock_train large_train dagger3 dagger4 dagger5 struct_train dagger6"
trained m3d4 6 || $PY train.py --run m3d4 --init m3d2 --train $FILES --val val --eval val --epochs 6 \
  --lr 5e-4 --eval-every 6 --threads "$CORES" --jobs "$CORES" | tee out/logs/train_m3d4.log

log "4. evaluate"
if ! { [ -s out/m3d4/eval_large.json ] && grep -q unlock_heldout out/m3d4/eval_large.json; }; then
  $PY tests/eval_large.py --run m3d4 --sets $SETS -j "$CORES" | tee out/logs/eval_m3d4.log
fi
[ -s out/m3d4/stress_d3.jsonl ] || $PY tests/stress_eval.py --run m3d4 -j "$CORES" --mistakes | tee out/logs/stress_m3d4.log
[ -s out/m3d2/stress_d3.jsonl ] || $PY tests/stress_eval.py --run m3d2 -j "$CORES" --mistakes | tee out/logs/stress_m3d2.log
$PY select_best.py m2 m3d2 m3d4 | tee out/logs/select_round6.log
echo "stress set, m3d2 vs m3d4:"
grep -E "^ALL| all " out/logs/stress_m3d2.log out/logs/stress_m3d4.log
log "done"
