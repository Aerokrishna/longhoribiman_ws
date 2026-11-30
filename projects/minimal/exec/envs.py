"""The symbolic tasks (minimal model) of the four YCB benchmark scenes in sim/envs/ycb_benchmark.

Node names are the scene's names: a region is a site (or a body's interior), a grasp point a site, an object a body;
<scene>.bind.json (sim/tools/build_ycb_envs.py) says which. Reach is written by hand from the layout: the left arm
reaches y > 0.15, the right y < -0.15, both reach the middle of the table and the handover point.

    env1_drawer_tray   banana rf -> lg (handover at mid), strawberry l1 -> drawer, sugar kz0 -> kz (push),
                       lemon -> tray, tray spot-l -> spot-r (carry); drawer shut at the end
    env2_rearrange     as env1 without the drawer; lemon, peach (left), plum (right) -> tray; one handover (banana)
    env3_jar_drawer    the jar stands open in a fixed holder (left): strawberry l1 -> jar, lid shut, jar handed to
                       the right arm at mid, jar -> drawer (right arm only), drawer shut
    env4_peg_socket    pegsq l1 -> sockA, pegrd r1 -> sockB (a socket's slot can only be used while an arm holds
                       it); then each assembled socket to its own spot (sockA -> gA, right; sockB -> gB, left)
    env5_sliding_shelf a cupboard with a sliding top board (left arm only) gating two compartments: four fruits in,
                       the peach out of shelf-l to r2 once the ball has left r2; the board shut at the end
    drawer             the paper's drawer running example (scene env5_drawer_example)
    env6_push_tray     a pushable tray on the left (left arm only) -> lemon (left), apple, plum (right) into it
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from builder import BOTH, Builder          # noqa: E402
from task import Task                       # noqa: E402

L, R = ("left",), ("right",)


def _tray(b: Builder, items: tuple, start: str = "spot-l", goal: str = "spot-r"):
    """The two-arm tray on spot-l / spot-r: left arm on its +y end wall, right arm on its -y end wall; its interior
    is reached by both arms at either spot."""
    for s in ("spot-l", "spot-r"):
        b.region(s, BOTH, accepts=("tray",))
    b.obj("tray", "2", at=start)
    b.region("tray-in", owner="tray", role="interior", cap=len(items), accepts=items)
    b.grasp("tray-gl", "tray"), b.grasp("tray-gr", "tray")
    for s in ("spot-l", "spot-r"):
        b.on("tray-gl", s, L), b.on("tray-gr", s, R), b.on("tray-in", s, BOTH)
    b.goal["tray"] = goal
    for o in items:
        b.goal[o] = "tray-in"


def _drawer(b: Builder, handle_arms, inside_arms, accepts):
    b.obj("cab")
    b.region("drawer-in", inside_arms, owner="cab", role="interior", cap=1, accepts=accepts)
    b.grasp("drawer-h", "cab", "prismatic", arms=handle_arms, gates=("drawer-in",))
    b.goal["drawer-h"] = "drawer-h:closed"


def _sides(b: Builder, sugar: bool = True):
    b.region("lg", L), b.region("l1", L), b.region("l2", L)
    b.region("rf", R), b.region("r1", R)
    b.region("mid", BOTH, role="air", cap=None)
    if sugar:
        b.region("kz0", R, accepts=("sugar",)), b.region("kz", R, accepts=("sugar",))
        b.path("kz0", "kz", both=False)
        b.obj("sugar", "p", at="kz0")
        b.goal["sugar"] = "kz"
    b.obj("banana", "1", at="rf")
    b.goal["banana"] = "lg"


def env1() -> Task:
    b = Builder("env1_drawer_tray")
    _sides(b)
    _tray(b, ("lemon",))
    _drawer(b, R, L, ("strawberry",))
    b.obj("strawberry", "1", at="l1")
    b.obj("lemon", "1", at="l2")
    b.goal["strawberry"] = "drawer-in"
    return b.task()


def env2() -> Task:
    b = Builder("env2_rearrange")
    _sides(b)
    _tray(b, ("lemon", "peach", "plum"))
    b.obj("lemon", "1", at="l1")
    b.obj("peach", "1", at="l2")
    b.obj("plum", "1", at="r1")
    return b.task()


def env3() -> Task:
    b = Builder("env3_jar_drawer")
    b.region("l1", L)
    b.region("mid", BOTH, role="air", cap=None)
    b.obj("holder")                                          # fixed ring: the jar standing in it is steady
    b.region("holder-s1", L, owner="holder", role="slot", accepts=("jar",))
    _drawer(b, R, R, ("jar",))
    b.obj("jar", "1", at="holder-s1")
    b.region("jar-in", owner="jar", role="interior", cap=1, accepts=("strawberry",))
    b.grasp("jar-lid", "jar", "screw", gates=("jar-in",), open=True)
    b.obj("strawberry", "1", at="l1")
    b.goal.update({"strawberry": "jar-in", "jar-lid": "jar-lid:closed", "jar": "drawer-in"})
    return b.task()


def env4() -> Task:
    b = Builder("env4_peg_socket")
    b.region("m1", BOTH), b.region("m2", BOTH), b.region("l1", L), b.region("r1", R)
    b.region("gA", R), b.region("gB", L)
    for sock, peg, at, start, goal in (("sockA", "pegsq", "m1", "l1", "gA"), ("sockB", "pegrd", "m2", "r1", "gB")):
        b.obj(sock, "1", at=at)
        b.region(f"{sock}-s1", owner=sock, role="slot", accepts=(peg,))
        b.obj(peg, "1", at=start)
        b.goal[peg] = f"{sock}-s1"
        b.goal[sock] = goal
    return b.task()


def env5() -> Task:
    """A cupboard with a sliding top board (a joint type not in the YCB scenes; symbolically prismatic) that gates
    both compartments, two places each. Only the left arm reaches the board's handle; each arm reaches the
    compartment on its side (shelf-l left, shelf-r right). Lemon l1 -> shelf-l and plum r1 -> shelf-r stay on their
    side; strawberry l2 -> shelf-r and the tennis ball r2 -> shelf-l cross via m1 / m2 in the middle of the
    table (no handover point: a fruit taken in a handover is held at the fingertips and slips out); the peach starts in
    shelf-l and goes to r2, where the ball stands (room must be made, and shelf-l holds two). The board starts and
    ends shut."""
    b = Builder("env5_sliding_shelf")
    b.region("l1", L), b.region("l2", L), b.region("m1", BOTH), b.region("m2", BOTH), b.region("r1", R), b.region("r2", R)
    b.obj("shelf")
    b.region("shelf-l", L, owner="shelf", role="interior", cap=2)
    b.region("shelf-r", R, owner="shelf", role="interior", cap=2)
    b.grasp("shelf-h", "shelf", "prismatic", arms=L, gates=("shelf-l", "shelf-r"))
    for o, at, goal in (("lemon", "l1", "shelf-l"), ("strawberry", "l2", "shelf-r"), ("plum", "r1", "shelf-r"),
                        ("ball", "r2", "shelf-l"), ("peach", "shelf-l", "r2")):
        b.obj(o, "1", at=at)
        b.goal[o] = goal
    b.goal["shelf-h"] = "shelf-h:closed"
    return b.task()


def drawer() -> Task:
    """The paper's drawer running example (tests/scenes.drawer) with the scene's names: o1 = strawberry,
    cab-in = drawer-in, handle = drawer-h. Handle and interior are reached by the right arm only."""
    b = Builder("env5_drawer_example")
    b.region("l1", L), b.region("l2", L), b.region("m1", BOTH), b.region("r1", R), b.region("r2", R)
    b.region("mid", BOTH, role="air", cap=None)
    _drawer(b, R, R, ("strawberry",))
    b.obj("strawberry", "1", at="l1")
    b.goal["strawberry"] = "drawer-in"
    return b.task()


def env6() -> Task:
    """A pushable tray on the left (tl, left arm only), pushable to the middle (tm, both arms); lemon on the left
    (l1), apple and plum on the right (r1, r2); all three into the tray. Free surfaces l2, r3; handover point mid.
    (tests/toy_pushbin.py --variant three with YCB names.)"""
    b = Builder("env6_push_tray")
    b.region("mid", BOTH, role="air", cap=None)
    b.obj("tray", "p", at="tl")
    b.region("tl", L, accepts=("tray",)), b.region("tm", BOTH, accepts=("tray",))
    b.path("tl", "tm")
    b.region("l1", L), b.region("l2", L), b.region("r1", R), b.region("r2", R), b.region("r3", R)
    fruits = (("lemon", "l1"), ("apple", "r1"), ("plum", "r2"))
    b.region("tray-in", owner="tray", role="interior", cap=3, accepts=[o for o, _ in fruits])
    for o, at in fruits:
        b.obj(o, "1", at=at)
        b.goal[o] = "tray-in"
    return b.task()


class _Gen(dict):
    """Also the generated scenes (sim/tools/scenegen.py): a name gen/<scene> is read from sim/envs/gen
    (<scene>.task.json is its symbolic task; the scene name is the same path)."""

    def __init__(self, base: dict, scene: bool):
        super().__init__(base)
        self.scene = scene

    def __missing__(self, k):
        if not str(k).startswith("gen/"):
            raise KeyError(k)
        if self.scene:
            return k
        import json
        from task import task_from_json
        root = Path(os.environ.get("LHB_ROOT", Path(__file__).resolve().parents[3]))
        f = root / "sim" / "envs" / f"{k}.task.json"
        return lambda: task_from_json(json.loads(f.read_text()))


ENVS = _Gen({"env1": env1, "env2": env2, "env3": env3, "env4": env4, "env5": env5, "drawer": drawer, "env6": env6},
            scene=False)
SCENE = _Gen({"env1": "env1_drawer_tray", "env2": "env2_rearrange", "env3": "env3_jar_drawer",
              "env4": "env4_peg_socket", "env5": "env5_sliding_shelf", "drawer": "env5_drawer_example",
              "env6": "env6_push_tray"}, scene=True)
