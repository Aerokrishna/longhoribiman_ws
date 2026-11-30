#!/usr/bin/env bash
# One round of MCTS policy improvement on large tasks (6-10 movable objects).
#
#   bash run_mcts_round.sh [CORES] [PREV] [ROUND]        e.g.  bash run_mcts_round.sh 32 m2 1
#
#   1. large tasks + CP-SAT reference plans, 60 s each, no proof required  (only if the files do not exist yet)
#   2. evaluate PREV before training                          -> out/logs/eval_large_PREV.log
#   3. MCTS labels on the training tasks with PREV's prior    -> data/mctsROUND.jsonl, out/logs/mctsROUND.log
#   4. fine-tune PREV on train + dagger1 + dagger2 + all MCTS rounds (MCTS data repeated REPEAT times)  -> out/mcROUND
#   5. evaluate the new model                                 -> out/logs/eval_large_mcROUND.log
#
# Environment: PY (python with torch + ortools, default: python), SIMS (64), REPEAT (3), EPOCHS (6),
# N_TRAIN (400), N_TEST (100).
set -euo pipefail
cd "$(dirname "$0")"
CORES=${1:-32}
PREV=${2:-m2}
ROUND=${3:-1}
PY=${PY:-python}
SIMS=${SIMS:-64}
REPEAT=${REPEAT:-3}
EPOCHS=${EPOCHS:-6}
N_TRAIN=${N_TRAIN:-400}
N_TEST=${N_TEST:-100}
export MINIMAL_RELAX=0
mkdir -p out/logs

log() { echo "== $* $(date '+%F %T')"; }

log "1. large tasks"
[ -s data/large_train.jsonl ] || $PY large_set.py --split train --n "$N_TRAIN" -j "$CORES" | tee out/logs/large_train.log
[ -s data/large_test.jsonl ]  || $PY large_set.py --split test  --n "$N_TEST"  -j "$CORES" | tee out/logs/large_test.log

log "2. evaluate $PREV before training"
$PY tests/eval_large.py --run "$PREV" -j "$CORES" | tee "out/logs/eval_large_$PREV.log"

log "3. MCTS labels, round $ROUND, prior from $PREV"
$PY mcts.py --run "$PREV" --tasks large_train --out "mcts$ROUND" --sims "$SIMS" -j "$CORES" | tee "out/logs/mcts$ROUND.log"

log "4. fine-tune $PREV -> mc$ROUND"
files="train dagger1 dagger2"
for r in $(seq 1 "$ROUND"); do
  for _ in $(seq 1 "$REPEAT"); do files="$files mcts$r"; done
done
$PY train.py --run "mc$ROUND" --init "$PREV" --train $files --val val --eval val --epochs "$EPOCHS" --lr 3e-4 \
  --eval-every 3 --threads "$CORES" --jobs "$CORES" | tee "out/logs/train_mc$ROUND.log"

log "5. evaluate mc$ROUND"
$PY tests/eval_large.py --run "mc$ROUND" -j "$CORES" | tee "out/logs/eval_large_mc$ROUND.log"
log "done"
