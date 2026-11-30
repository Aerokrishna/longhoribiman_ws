"""Files of the demo: the plan, the taught poses, the teach list, the skill settings (with the binding of plan nodes
to taught poses) and the topic names. All live in the package's source config/ directory (so taught poses are
written into the repository, not into install/)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from .geometry import Pose

ARMS = ("left", "right")


def default_config_dir() -> Path:
    """<LHB_ROOT>/ros/gnn_demo_ros/config, LHB_ROOT defaulting to ~/longhoribiman_ws."""
    root = Path(os.environ.get("LHB_ROOT", Path.home() / "longhoribiman_ws"))
    return root / "ros" / "gnn_demo_ros" / "config"


def resolve(path: str, config_dir: str | Path | None = None) -> Path:
    """A file name relative to the config directory, or an absolute / ~ path."""
    p = Path(os.path.expanduser(path))
    return p if p.is_absolute() else Path(config_dir or default_config_dir()) / p


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def save_yaml(path: Path, data: dict, header: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        if header:
            f.write("".join(f"# {ln}\n" for ln in header.splitlines()))
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None, width=120)
    tmp.replace(path)


# ------------------------------------------------------------------------------------------------ plan
def load_plan(path: Path) -> list[list[dict]]:
    """Joint steps; each a list of acts {kind, arms, obj, target} ('hold' acts dropped)."""
    data = load_yaml(path)
    out = []
    for step in data["steps"]:
        acts = [{"kind": k, "arms": tuple(a), "obj": o, "target": t} for k, a, o, t in step]
        out.append([x for x in acts if x["kind"] != "hold"])
    return out


def act_str(x: dict) -> str:
    args = [*x["arms"]] + [v for v in (x["obj"], x["target"]) if v is not None]
    return f"{x['kind']}({', '.join(args)})"


# ------------------------------------------------------------------------------------------------ poses
def load_poses(path: Path) -> dict[tuple[str, str], Pose]:
    """(arm, name) -> Pose from a taught-poses file."""
    data = load_yaml(path)
    out = {}
    for arm in ARMS:
        for name, d in (data.get(arm) or {}).items():
            out[(arm, name)] = Pose.from_dict(d)
    return out


def load_teach_list(path: Path) -> list[dict]:
    """[{arm, name, hint}] in teaching order."""
    return load_yaml(path)["poses"]
