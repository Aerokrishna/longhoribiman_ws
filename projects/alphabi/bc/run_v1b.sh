#!/bin/bash
# v1 from the training step (the data of run_v1.sh is done).
set -e
cd "$(dirname "$0")"
PY=~/miniconda3/envs/dqn/bin/python
EVAL="val1 combo1 more1 val combo module more"
echo "== train v1_r0 $(date +%T)"
$PY train.py --run v1_r0 --train-splits train train1 --val-split val1 --eval-splits $EVAL --epochs 30 --eval-every 10 --eval-tasks 60 --threads 10
SPLITS="train train1"
for r in 1 2 3; do
  echo "== dagger round $r $(date +%T)"
  $PY dagger.py --model v1_r$((r-1)) --round $r --splits train1 train --tasks 600 -j 10
  SPLITS="$SPLITS dagger$r"
  echo "== train v1_r$r on $SPLITS $(date +%T)"
  $PY train.py --run v1_r$r --init v1_r$((r-1)) --train-splits $SPLITS --val-split val1 --eval-splits $EVAL --epochs 12 --lr 5e-4 --eval-every 12 --eval-tasks 60 --threads 10
done
echo "== showcase $(date +%T)"
$PY showcase.py --run v1_r3
echo "== done $(date +%T)"
