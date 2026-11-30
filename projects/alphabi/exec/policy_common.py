"""What every runner of the BC policy shares: import paths, the task, the network, state keys, the arm-crossing mask.

Importing this module puts exec/, bc/, cpsat/, common/, sim/scripts/ and the workspace root on sys.path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (HERE, HERE.parent / "bc", ROOT / "projects" / "cpsat", ROOT / "projects" / "common", ROOT / "sim" / "scripts",
          ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np                                     # noqa: E402
import torch                                           # noqa: E402

import graph as GR                                     # noqa: E402  (bc)
import model as Mo                                     # noqa: E402  (cpsat)
import train as TR                                     # noqa: E402  (bc)
from net import Net                                    # noqa: E402
from pddl_ground import parse_problem                  # noqa: E402  (the task file: objects, statics, goal)

TASKS = ROOT / "pddl" / "tasks"
CROSS = 0.02             # the left hand may not end a step more than this far right of the right hand [m]


def load_task(env: str):
    """(scene name, task) for a prefix of a task in pddl/tasks (env1, env2, ...)."""
    hits = sorted(TASKS.glob(f"{env}*.pddl"))
    if not hits:
        raise FileNotFoundError(f"no task matches {env!r} in {TASKS}")
    return hits[0].stem, parse_problem(hits[0].read_text())


def objects(problem, typ: str) -> list[str]:
    return [o for o, t in problem.objects if t == typ]


def load_net(run: str = "v1_r3", hidden: int = 128, layers: int = 5) -> Net:
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    net = Net(hidden, layers)
    net.load_state_dict(torch.load(TR.OUT / run / "model.pt"))
    net.eval()
    return net


def score(net, M: Mo.Model, s: Mo.State, st=None):
    """Legal joint steps in s and the network's score for each (None if there is none)."""
    legal = Mo.legal(M, s)
    if not legal:
        return [], None
    b = TR.collate([{**TR.featurize(st or GR.Static(M), s, legal), "label": np.zeros(len(legal), bool), "ctg": 0}])
    with torch.no_grad():
        sc, _ = net(b)
    return legal, sc


def key(s: Mo.State) -> str:
    return json.dumps(Mo.state_to_json(s), sort_keys=True)


def crossing(g, M: Mo.Model, s: Mo.State, y) -> bool:
    """After joint step y, would the arms be crossed (left hand right of the right hand, at different nodes)?
    Only the end nodes are compared; there is no collision check of the motion. The symbolic model has no such
    rule; crossed arms collide (env3's middle cubes)."""
    s1 = Mo.apply_step(M, s, y)
    ee = {a: s1.ee[a] for a in M.arms}
    if len(set(ee.values())) < 2:
        return False                                   # one node (a handover point, a shared slot)
    pos = {a: g.regions.get(n, {}).get("pos") for a, n in ee.items()}
    if any(p is None for p in pos.values()):
        return False                                   # home, or a drawer's open position
    return pos["left"][1] < pos["right"][1] - CROSS

