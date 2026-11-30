"""Symbol map of an optimality_benchmark scene, with container items.

sim/tools/pddl_map.py binds PDDL symbols to sites and bodies but needs every item to be a single box. A container
(a `(container o)` fact, e.g. the basket) is a body of several boxes; here it gets its bounding box (in the body
frame, about the body origin) as `half` and `"container": true`. Writes <env>.map.json next to the scene, as
pddl_map.py does.

    python projects/alphabi/exec/smap.py env4_basket_push
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "sim" / "tools"))
sys.path.insert(0, str(ROOT / "projects" / "common"))

from pddl_map import SUITE, TASKS, build  # noqa: E402
from pddl_ground import parse_problem     # noqa: E402


def build_map(env: str) -> dict:
    out, errors = build(env)
    problem = parse_problem((TASKS / f"{env}.pddl").read_text())
    containers = [f[1] for f in problem.init if f[0] == "container"]
    model = mujoco.MjModel.from_xml_path(str(SUITE / f"{env}.xml"))
    for c in containers:
        errors = [e for e in errors if not e.startswith(f"item {c}:")]
        b = model.body(c).id
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        hi = np.max([np.abs(model.geom_pos[g]) + model.geom_size[g] for g in geoms], axis=0)
        out["items"][c] = {"body": c, "shape": "container", "half": hi.round(4).tolist(), "long_axis": None,
                           "heavy": False, "container": True}
    if errors:
        raise ValueError(f"{env}: " + "; ".join(errors))
    return out


def map_for(env: str) -> dict:
    """The scene's map, built if it is missing."""
    path = SUITE / f"{env}.map.json"
    if not path.exists():
        path.write_text(json.dumps(build_map(env), indent=1) + "\n")
    return json.loads(path.read_text())


if __name__ == "__main__":
    for env in sys.argv[1:]:
        m = build_map(env)
        (SUITE / f"{env}.map.json").write_text(json.dumps(m, indent=1) + "\n")
        print(f"{env}: {len(m['items'])} items, {len(m['regions'])} regions -> {SUITE.name}/{env}.map.json")
