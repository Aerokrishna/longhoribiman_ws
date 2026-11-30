"""Command line of the Dijkstra oracle (default --planner oracle); the code is in common/plan_cli.py.

    python projects/search_based/run.py env2                        # fewest joint steps
    python projects/search_based/run.py env3 --objective duration   # duration first, then steps, then energy
    python projects/search_based/run.py all --planner both          # cross-check against the Z3 planner
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from plan_cli import main  # noqa: E402

if __name__ == "__main__":
    main(default_planner="oracle")
