#!/bin/bash
# continue v1: v1_r0 stopped at epoch 19 (slowdown); 11 more epochs from its model, then 3 DAgger rounds, showcase.
set -e
cd "$(dirname "$0")"
PY=~/miniconda3/envs/dqn/bin/python
EVAL="val1 combo1 more1 val combo module more"
echo "== train v1_r0c (continue v1_r0 from epoch 19) $(date +%T)"
$PY train.py --run v1_r0c --init v1_r0 --train-splits train train1 --val-split val1 --eval-splits $EVAL --epochs 11 --lr 5e-4 --eval-every 11 --eval-tasks 60 --threads 10
PREV=v1_r0c
SPLITS="train train1"
for r in 1 2 3; do
  echo "== dagger round $r $(date +%T)"
  $PY dagger.py --model $PREV --round $r --splits train1 train --tasks 600 -j 10
  SPLITS="$SPLITS dagger$r"
  echo "== train v1_r$r on $SPLITS $(date +%T)"
  $PY train.py --run v1_r$r --init $PREV --train-splits $SPLITS --val-split val1 --eval-splits $EVAL --epochs 12 --lr 5e-4 --eval-every 12 --eval-tasks 60 --threads 10
  PREV=v1_r$r
done
echo "== showcase $(date +%T)"
$PY showcase.py --run v1_r3
echo "== done $(date +%T)"
