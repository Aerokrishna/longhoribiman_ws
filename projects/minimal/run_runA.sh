#!/bin/bash
# Run A of mcts_ei.md §6 phase 4 (discrete search only; no phase 2 / 3), on the generated scenes, on the server.
#   round 0..ROUNDS: sweep with the current network on EPISODES train scenes (in turn over all 432), train a candidate
#   on all rounds' data, gate it against the current network (policy alone) on all 115 eval scenes.
#   Decision budget per episode: 4 x the scene's CP-SAT plan steps (min 30).
#
#   server:  bash run_runA.sh [CORES] [ROUNDS] [EPISODES] 2>&1 | tee -a out/logs/runA.log
# Re-running the same command resumes (out/coord_runA/state.json).
set -e
cd "$(dirname "$0")"
CORES=${1:-32}
ROUNDS=${2:-6}
EPISODES=${3:-96}
export LHB_ROOT=${LHB_ROOT:-/mnt/extra_SSD/kpranav/gnn}
export PY=${PY:-python}
mkdir -p out/logs
EXTRA="--episodes $EPISODES --later sweep --max-steps-factor 4 --tag runA $EXTRA" \
  bash run_coord.sh "$CORES" "$ROUNDS" gen out/coord_runA
