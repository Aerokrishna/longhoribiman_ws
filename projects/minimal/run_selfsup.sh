#!/bin/bash
# Self-supervised pilot (selfsup.py, RoboCook-style random walks + hindsight goals + rule-based clean-up; no CP-SAT).
#   ss1          trained on data/ss_train only                                  -> compare with m0 (100% CP-SAT labels)
#   c3 / c10     from scratch on 3% / 10% of the CP-SAT tasks (data/train3, train10)
#   ss1_ft3/10   ss1 fine-tuned on the same 3% / 10%                             -> label efficiency
# All evaluated on val (CP-SAT optimal labels: accuracy; 120 greedy rollouts: success / optimal), same as m0.
# No blocked relation, no relaxed-plan features (as m0).
#
#   bash run_selfsup.sh [CORES]          server:  PY=python bash run_selfsup.sh 32 2>&1 | tee -a out/logs/selfsup.log
set -e
cd "$(dirname "$0")"
CORES=${1:-12}
PY=${PY:-"env -u PYTHONNOUSERSITE $HOME/miniconda3/envs/dqn/bin/python"}
export MINIMAL_RELAX=0 MINIMAL_BLOCKED=0
BIG=$(( CORES / 2 )); SMALL=$(( CORES / 4 ))          # ss1 has 130k examples, c3 / c10 3k / 9k
[ "$SMALL" -lt 1 ] && SMALL=1
T="--val val --eval val --epochs 30"
mkdir -p out/logs
echo "== phase 1 $(date '+%F %T')  cores $CORES"
nice $PY train.py --run ss1 --train ss_train $T --threads $BIG --jobs $BIG > out/logs/ss1.log 2>&1 &
nice $PY train.py --run c3 --train train3 $T --threads $SMALL --jobs $SMALL > out/logs/c3.log 2>&1 &
nice $PY train.py --run c10 --train train10 $T --threads $SMALL --jobs $SMALL > out/logs/c10.log 2>&1 &
wait
echo "== phase 2 $(date '+%F %T')"
nice $PY train.py --run ss1_ft3 --init ss1 --train train3 $T --threads $BIG --jobs $BIG > out/logs/ss1_ft3.log 2>&1 &
nice $PY train.py --run ss1_ft10 --init ss1 --train train10 $T --threads $BIG --jobs $BIG > out/logs/ss1_ft10.log 2>&1 &
wait
echo "== done $(date '+%F %T')"
