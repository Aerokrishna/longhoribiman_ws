"""Hand-written tasks, one per object type of minimal_graph_alphabi.md."""
from builder import BOTH, Builder

L, R_ = ("left",), ("right",)


def table(b: Builder, mid=True):
    b.region("l1", L), b.region("l2", L), b.region("m1", BOTH), b.region("r1", R_), b.region("r2", R_)
    if mid:
        b.region("mid", BOTH, role="air", cap=None)


def pick_place():
    b = Builder("pick_place")
    table(b)
    b.obj("o1", "1", at="l1")
    b.goal["o1"] = "r1"
    return b.task()


def fridge():
    """Fixed container, revolute door: the left arm reaches the handle, the right arm the inside."""
    b = Builder("fridge")
    table(b)
    b.obj("fridge")
    b.region("fridge-in", R_, owner="fridge", role="interior", cap=2)
    b.grasp("door", "fridge", "revolute", arms=L, gates=("fridge-in",))
    b.obj("bottle", "1", at="r1")
    b.goal.update({"bottle": "fridge-in", "door": "door:closed"})
    return b.task()


def drawer():
    """Fixed container, prismatic handle; both reached by the right arm only, the item starts on the left."""
    b = Builder("drawer")
    table(b)
    b.obj("cab")
    b.region("cab-in", R_, owner="cab", role="interior", cap=1)
    b.grasp("handle", "cab", "prismatic", arms=R_, gates=("cab-in",))
    b.obj("o1", "1", at="l1")
    b.goal.update({"o1": "cab-in", "handle": "handle:closed"})
    return b.task()


def jar():
    """1-arm container with a screw lid: one arm must hold the jar while the other turns the lid."""
    b = Builder("jar")
    table(b)
    b.obj("jar", "1", at="m1")
    b.region("jar-in", owner="jar", role="interior", cap=1)
    b.grasp("lid", "jar", "screw", gates=("jar-in",))
    b.obj("pill", "1", at="r1")
    b.goal.update({"pill": "jar-in", "lid": "lid:closed"})
    return b.task()


def tray():
    """2-arm pushable container: load it, then carry it to another spot."""
    b = Builder("tray")
    table(b)
    b.region("s1", BOTH, accepts=("tray",)), b.region("s2", BOTH, accepts=("tray",))
    b.obj("tray", "2p", at="s1")
    b.region("tray-in", owner="tray", role="interior", cap=2)
    b.grasp("hl", "tray"), b.grasp("hr", "tray")
    for s in ("s1", "s2"):
        b.on("hl", s, L), b.on("hr", s, R_)
    b.on("tray-in", "s1", L)            # at s1 only the left arm can load it
    b.obj("o1", "1", at="l1"), b.obj("o2", "1", at="r1")
    b.goal.update({"o1": "tray-in", "o2": "tray-in", "tray": "s2"})
    return b.task()


def stack():
    """Blocks as containers with a top region: reverse a two-block tower next to a third block."""
    b = Builder("stack")
    table(b, mid=False)
    blocks = ("a", "b", "c")
    for x in blocks:
        b.obj(x, "1")
        b.region(f"{x}-top", owner=x, role="top", accepts=blocks)
    b.loc.update({"a": "b-top", "b": "m1", "c": "l1"})
    b.goal.update({"b": "a-top", "a": "m1"})
    return b.task()


def assembly(fixed=False):
    """A base with two slots (s2 after s1); a nut on p2 is tightened last. fixed: the base sits in a fixture."""
    b = Builder("assembly_fixed" if fixed else "assembly")
    table(b)
    b.obj("base", "1", at="m1")
    if fixed:
        b.obj("fixture")
        b.region("fix-slot", BOTH, owner="fixture", role="slot", accepts=("base",))
        b.loc["base"] = "fix-slot"
    b.region("s1", owner="base", role="slot", accepts=("p1",))
    b.region("s2", owner="base", role="slot", accepts=("p2",), after=("s1",))
    b.obj("p1", "1", at="l1"), b.obj("p2", "1", at="r1")
    b.grasp("nut", "p2", "screw")
    b.goal.update({"p1": "s1", "p2": "s2", "nut": "nut:open"})
    return b.task()


def bin_push():
    """Pushable bin on the left; the item is on the right: push the bin to the middle or hand the item over."""
    b = Builder("bin_push")
    table(b)
    b.region("bin-home", L, accepts=("bin",))
    b.obj("bin", "p", at="bin-home")
    b.region("bin-in", owner="bin", role="interior", cap=None)
    b.path("bin-home", "m1")
    b.obj("o1", "1", at="r1"), b.obj("o2", "1", at="r2")
    b.goal.update({"o1": "bin-in", "o2": "bin-in"})
    return b.task()


ALL = [pick_place, fridge, drawer, jar, tray, stack, assembly, lambda: assembly(True), bin_push]
