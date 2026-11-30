"""Hand-written cases for each rule and flag. Run: python tests/test_rules.py  (or pytest tests/)."""
import conftest  # noqa: F401
import rules as R
import scenes
from task import Act


def run(T, *acts):
    """Apply single actions in order; every one must be allowed."""
    s = T.init
    for x in acts:
        assert R.check(T, s, x) is None, (str(x), R.check(T, s, x))
        s = R.apply(T, s, x)
    return s


def no(T, s, x, word):
    why = R.check(T, s, x)
    assert why and word in why, (str(x), why)


M, G, REL, INS, TURN = (lambda a, n: Act("move", (a,), None, n)), (lambda a, x: Act("grasp", (a,), x)), \
    (lambda a, r: Act("release", (a,), None, r)), (lambda a, r: Act("insert", (a,), None, r)), \
    (lambda a, g, p: Act("turn", (a,), g, p))
LET = lambda a: Act("letgo", (a,))


def test_move_grasp_release():
    T = scenes.pick_place()
    no(T, T.init, M("right", "l1"), "reach")
    no(T, T.init, G("left", "o1"), "not at")
    s = run(T, M("left", "l1"), G("left", "o1"))
    assert s.loc["o1"] is None and s.hold["left"] == "o1"
    no(T, s, REL("left", "m1"), "not at")
    s = run(T.with_init(s), M("left", "m1"), REL("left", "m1"))
    assert s.loc["o1"] == "m1" and not R.empty(T, s, "m1")
    s2 = run(T.with_init(s), M("right", "m1"), G("right", "o1"), M("right", "r1"), REL("right", "r1"))
    assert R.goal_holds(T, s2)


def test_handover():
    T = scenes.pick_place()
    s = run(T, M("left", "l1"), G("left", "o1"), Act("handover", ("left", "right"), None, "mid"))
    assert s.hold == {"left": None, "right": "o1"} and s.at == {"left": "mid", "right": "mid"}
    no(T, s, Act("handover", ("left", "right"), None, "mid"), "holds no object")


def test_articulated_gates_interior():
    T = scenes.fridge()
    assert not R.accessible(T, T.init, "fridge-in")
    s = run(T, M("right", "r1"), G("right", "bottle"), M("right", "fridge-in"))
    no(T, s, REL("right", "fridge-in"), "accessible")
    no(T, s, TURN("left", "door", "door:open"), "does not hold")
    s = run(T.with_init(s), M("left", "door"), G("left", "door"), TURN("left", "door", "door:open"))
    assert R.accessible(T, s, "fridge-in") and s.at["left"] == "door:open"
    no(T, s, M("left", "l1"), "holds a grasp point")
    s = run(T.with_init(s), REL("right", "fridge-in"), TURN("left", "door", "door:closed"))
    assert R.goal_holds(T, s)
    no(T, s, G("right", "bottle"), "accessible")
    s = run(T.with_init(s), LET("left"), G("left", "door"))        # re-grasp from the pose the hand is at


def test_screw_needs_the_other_arm():
    T = scenes.jar()
    s = run(T, M("right", "lid"), G("right", "lid"))
    no(T, s, TURN("right", "lid", "lid:open"), "not held")
    s = run(T.with_init(s), M("left", "m1"), G("left", "jar"), TURN("right", "lid", "lid:open"))
    assert R.accessible(T, s, "jar-in")
    no(T, s, M("left", "l1"), "other arm holds a grasp point")     # cannot carry the jar away from the lid hand
    s = run(T.with_init(s), LET("right"), M("left", "l1"))
    assert s.at["right"] is None                                   # the hand at the lid was left behind
    assert R.reach(T, s, "left", "lid") is False and not R.reach(T, s, "right", "jar-in")


def test_two_arm_carry_and_contents():
    T = scenes.tray()
    assert R.reach(T, T.init, "left", "tray-in") and not R.reach(T, T.init, "right", "tray-in")
    no(T, T.init, Act("carry", ("left", "right"), "tray", "s2"), "both arms")
    s = run(T, M("left", "l1"), G("left", "o1"), M("left", "tray-in"), REL("left", "tray-in"),
            M("left", "hl"), G("left", "hl"), M("right", "hr"), G("right", "hr"),
            Act("carry", ("left", "right"), "tray", "s2"))
    assert s.loc["tray"] == "s2" and s.loc["o1"] == "tray-in" and R.where(T, s, "tray-in") == "s2"
    assert R.reach(T, s, "right", "tray-in")                       # at s2 both arms can load it
    lifted = s.copy()
    lifted.loc["tray"] = None                                      # a state in the middle of a carry
    assert not R.validate(T, lifted) and not R.accessible(T, lifted, "tray-in")
    no(T, lifted, LET("left"), "lifted")
    assert R.check(T, lifted, Act("carry", ("left", "right"), "tray", "s1")) is None


def test_push_moves_contents_and_reach():
    T = scenes.bin_push()
    assert not R.reach(T, T.init, "right", "bin-in")
    no(T, T.init, Act("push", ("left",), "bin", "m1"), "not at")
    s = run(T, M("left", "bin-home"), M("right", "r1"), G("right", "o1"), Act("push", ("left",), "bin", "m1"))
    assert s.at["left"] == "m1" and R.reach(T, s, "right", "bin-in")
    s = run(T.with_init(s), M("right", "bin-in"), REL("right", "bin-in"), Act("push", ("left",), "bin", "bin-home"))
    assert s.loc["o1"] == "bin-in" and s.at["right"] is None       # the bin was pushed away from the right hand


def test_stack():
    T = scenes.stack()
    s = run(T, M("left", "m1"))
    no(T, s, G("left", "b"), "stacked")
    s = run(T.with_init(s), M("left", "b-top"), G("left", "a"), M("left", "c-top"), REL("left", "c-top"))
    assert R.where(T, s, "a-top") == "l1"
    no(T, s, REL("left", "c-top"), "holds no object")


def test_assembly_slots():
    T = scenes.assembly()
    s = run(T, M("left", "l1"), G("left", "p1"), M("left", "s1"))
    assert not R.accessible(T, s, "s1")
    no(T, s, INS("left", "s1"), "accessible")                       # nobody holds the base
    s = run(T.with_init(s), M("right", "m1"), G("right", "base"), INS("left", "s1"))
    assert s.loc["p1"] == "s1" and R.tree(T, s, "base") == {"base", "p1"}
    s = run(T.with_init(s), Act("handover", ("right", "left"), None, "mid"), M("right", "r1"), G("right", "p2"),
            M("right", "s2"), INS("right", "s2"))
    no(T, s, G("right", "p1"), "not at")
    s2 = run(T.with_init(s), M("right", "s1"))
    no(T, s2, G("right", "p1"), "later part")                       # p2 is built on p1
    s = run(T.with_init(s), M("right", "nut"), G("right", "nut"), TURN("right", "nut", "nut:open"))
    assert R.goal_holds(T, s)
    T2 = scenes.assembly(fixed=True)                                # in a fixture no arm has to hold the base
    s = run(T2, M("left", "l1"), G("left", "p1"), M("left", "s1"), INS("left", "s1"))
    order = scenes.assembly()
    s = run(order, M("right", "m1"), G("right", "base"), M("left", "m1"))
    assert not R.accessible(order, s, "s2")                         # s2 comes after s1


def test_joint_steps():
    T = scenes.fridge()
    s = run(T, M("right", "r1"), G("right", "bottle"), M("right", "fridge-in"), M("left", "door"), G("left", "door"))
    steps = R.legal(T, s)
    opening = frozenset([TURN("left", "door", "door:open"), Act("hold", ("right",))])
    assert opening in steps                                         # an idle arm that grips something: hold
    assert frozenset([TURN("left", "door", "door:open"), REL("right", "fridge-in")]) not in steps   # order matters
    assert all(len({a for x in st for a in x.arms}) == len([a for x in st for a in x.arms]) for st in steps)


def test_mutual_hands():
    T = scenes.stack()
    s = run(T, M("left", "b-top"), G("left", "a"), M("right", "m1"))
    s = run(T.with_init(s), M("right", "a-top"))                    # right hand at the block the left hand holds
    assert s.at["right"] == "a-top"
    s2 = run(T.with_init(s), M("left", "l2"))
    assert s2.at["right"] is None                                   # carried away
    no(T, s, M("left", "a-top"), "reach")   # not onto what it holds
    assert not R.validate(T, s) and not R.validate(T, s2)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
