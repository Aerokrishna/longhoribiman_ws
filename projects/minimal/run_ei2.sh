#!/bin/bash
# Expert iteration with the PUCT search (2026-12-11; memory/2026-12-10.md, mcts_ei.md §9), on the server.
#   1. scenes: scenegen.py make (seeds 1500..5999, --balance: rearrangement / articulation / assembly equally),
#      check (CP-SAT plan open loop in MuJoCo + m3d4), index (seeds >= 5400: the test split, never gated or trained on)
#   2. coord_loop.py --later puct: every round, PUCT search (top-3 children, full rollouts, 128 rollouts per decision)
#      on EPISODES train scenes at a jittered layout, policy-only training on all rounds' data, strict gate (success
#      not lower AND cost lower) against the current network, policy alone, on the eval scenes; final report on the
#      test split (as built + 2 jittered layouts).
#
#   server (a git clone of the repo; train_machine.md §14):
#            bash run_ei2.sh [CORES] [ROUNDS] [EPISODES] 2>&1 | tee -a out/logs/ei2.log
# Re-running resumes: scene stages skip work already done (markers in out/ei2_*.done), the loop resumes from
# out/coord_ei2/state.json.
#
# Jobs: one 128-sim episode holds about 1.5 GB of paused sim processes. JOBS = min(CORES - 2, (free GB - 8) / 1.5),
# from MemAvailable at start; override with JOBS=n. Inside mcts_rt.py an episode starts only with 4 GB free and a
# decision stops simulating below 2 GB free (counted as mem_limited in the summaries: if it is not 0, lower JOBS).
set -e
cd "$(dirname "$0")"
CORES=${1:-32}
ROUNDS=${2:-11}
EPISODES=${3:-192}
export LHB_ROOT=${LHB_ROOT:-$(cd ../.. && pwd)}     # the repo root (holds sim/); new scenes go to $LHB_ROOT/sim/envs/gen
export MINIMAL_BLOCKED=1
PY=${PY:-python}
mkdir -p out/logs

FREE_GB=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
MEM_JOBS=$(( (FREE_GB - 8) * 2 / 3 ))
JOBS=${JOBS:-$(( MEM_JOBS < CORES - 2 ? MEM_JOBS : CORES - 2 ))}
[ "$JOBS" -lt 1 ] && { echo "only ${FREE_GB} GB free: not enough memory for the search"; exit 1; }
echo "== $(date '+%F %T')  ${FREE_GB} GB free, ${CORES} cores -> ${JOBS} search jobs; ${ROUNDS} rounds x ${EPISODES} episodes"

if [ ! -f out/ei2_make.done ]; then
  echo "== scenes: make (seeds 1500..5999, balanced)"
  $PY scenegen.py make --seeds 1500 6000 --balance -j "$CORES"
  touch out/ei2_make.done
fi
if [ ! -f out/ei2_check.done ]; then
  echo "== scenes: check (plan open loop + m3d4)"
  $PY scenegen.py check --gnn -j "$CORES" --test-from 5400
  touch out/ei2_check.done
fi
$PY scenegen.py index --test-from 5400 | tail -30

echo "== expert iteration (puct)"
$PY coord_loop.py --scenes gen --later puct --train-jitter --rounds "$ROUNDS" --episodes "$EPISODES" \
  --sims 128 --max-steps-factor 4 -j "$JOBS" --tag ei2 --out out/coord_ei2
