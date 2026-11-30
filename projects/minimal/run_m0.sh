#!/bin/bash
# First training round on the minimal graph: label 6,000 training tasks and 600 validation tasks (6 processes),
# then behaviour cloning (run m0). Safe to restart: labelling resumes from the tasks already in data/.
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONNOUSERSITE $HOME/miniconda3/envs/dqn/bin/python"
echo "== label train $(date '+%F %T')"
nice $PY data.py --split train -j 6
echo "== label val $(date '+%F %T')"
nice $PY data.py --split val -j 6
echo "== train m0 $(date '+%F %T')"
nice $PY train.py --run m0 --train train --val val --eval val --epochs 30 --threads 4 --jobs 4
echo "== done $(date '+%F %T')"
