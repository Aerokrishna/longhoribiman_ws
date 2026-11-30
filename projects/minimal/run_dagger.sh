#!/bin/bash
# Two DAgger rounds (perturbations + async) after the first training round m0. Waits for run_m0.sh to finish.
# Guard: continues only if m0's rollout success on validation is at least 85%.
set -e
cd "$(dirname "$0")"
PY="env -u PYTHONNOUSERSITE $HOME/miniconda3/envs/dqn/bin/python"
while pgrep -f '^/bin/bash \./run_m0\.sh' > /dev/null; do sleep 60; done
echo "== m0 finished $(date '+%F %T')"
$PY - <<'PYEOF'
import json, sys
recs = [json.loads(l) for l in open("out/m0/log.jsonl")]
last = [r for r in recs if "rollouts" in r][-1]
ok = last["rollouts"]["val"]["success"]
print(f"m0: epoch {last['epoch']}, validation accuracy {last['val_acc']}, rollout success {ok:.3f}")
if recs[-1]["epoch"] < 30 or ok < 0.85:
    print("guard: m0 did not finish or is below 85% rollout success; DAgger not started")
    sys.exit(1)
PYEOF
prev=m0
files="train"
for r in 1 2; do
  echo "== dagger round $r from $prev $(date '+%F %T')"
  nice $PY dagger.py --model $prev --round $r --data train --tasks 2500 -j 6
  files="$files dagger$r"
  echo "== train m$r $(date '+%F %T')"
  nice $PY train.py --run m$r --init $prev --train $files --val val --eval val --epochs 12 --lr 5e-4 \
    --eval-every 4 --threads 4 --jobs 4
  prev=m$r
done
echo "== done $(date '+%F %T')"
