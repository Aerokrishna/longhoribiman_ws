"""Command line of the Z3 joint-action planner (default --planner smt); the code is in common/plan_cli.py.

    python projects/z3_smt/run.py env2                          # fewest joint steps, proved minimal
    python projects/z3_smt/run.py env3 --objective duration     # sum over steps of the longest action
    python projects/z3_smt/run.py env2 --sequential             # baseline: one action per step
    python projects/z3_smt/run.py all --planner both -v         # cross-check against search_based/oracle.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from plan_cli import main  # noqa: E402

if __name__ == "__main__":
    main(default_planner="smt")
