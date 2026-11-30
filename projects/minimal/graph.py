"""Graph encoding of a task state for the GNN (literature/ideas/minimal_graph_alphabi.md).

Nodes: the two arms, every object, every region, every grasp point.
Node features (F = 16):
    type (5)        arm, object, region, grasp point, container object (an object that owns regions)
    arm side (2)    left, right
    object kind (3) 1-arm, 2-arm, pushable (multi-hot; a fixed object: all 0)
    region (2)      accessible, empty
    grasp point (4) prismatic, revolute, screw, none
Relations (6, each also reversed: R = 12):
    loc    object / articulated grasp point -> region (its pose region)      hold   arm -> object / grasp point
    at     arm -> region / grasp point                                       reach  arm -> node it reaches now
    part   region / grasp point -> its object                                goal   object / grasp point -> region
A goal edge is present only while that goal is not met (GOAL_UNMET_ONLY).

Candidate joint step: two slots (left, right), each (kind, arm node, object node, target node), -1 = none.
"""
from __future__ import annotations

import os

import numpy as np

import rules as R
from task import ARMS, State, Task

# Relaxed-plan features (relaxed.py), on with MINIMAL_RELAX=1:
#   node feature 16: the node is named by a fact or action of the relaxed plan
#   node feature 17 (arm nodes): relaxed plan length / 20
#   slot column 4: this arm's primitive is an action of the relaxed plan
RELAX = os.environ.get("MINIMAL_RELAX", "0") == "1"
# blocked relation, on with MINIMAL_BLOCKED=1: inaccessible region -> each node that blocks it (rules.blockers), and
# object -> each object standing on it (rules.stacked_on). Models trained without it (m2, ...) need it off.
BLOCKED = os.environ.get("MINIMAL_BLOCKED", "0") == "1"
CACHE_TAG = ("_rp" if RELAX else "") + ("_bb" if BLOCKED else "")

TYPES = ["arm", "object", "region", "grasp", "container"]
JOINTS = ["prismatic", "revolute", "screw", "none"]
RELS = ["loc", "hold", "at", "reach", "part", "goal"] + (["blocked"] if BLOCKED else [])
SLOT_KINDS = ["idle", "move", "grasp", "release", "insert", "turn", "letgo", "carry", "handover", "receive", "push",
              "hold"]
O_SIDE, O_KIND, O_REG, O_JOINT = 5, 7, 10, 12
O_RP = 16
F = 18 if RELAX else 16
SLOT_COLS = 5 if RELAX else 4
R_ = 2 * len(RELS)
GOAL_UNMET_ONLY = True


class Static:
    """The part of the graph that does not change during a task."""

    def __init__(self, T: Task):
        self.T = T
        self.names = list(ARMS) + list(T.objects) + list(T.regions) + list(T.grasps)
        self.idx = I = {n: i for i, n in enumerate(self.names)}
        x = np.zeros((len(self.names), F), np.float32)
        for k, a in enumerate(ARMS):
            x[I[a], TYPES.index("arm")] = 1
            x[I[a], O_SIDE + k] = 1
        for o, v in T.objects.items():
            x[I[o], TYPES.index("container" if T.regions_of[o] else "object")] = 1
            x[I[o], O_KIND:O_KIND + 3] = [v.one_arm, v.two_arm, v.pushable]
        for r in T.regions:
            x[I[r], TYPES.index("region")] = 1
        for g, v in T.grasps.items():
            x[I[g], TYPES.index("grasp")] = 1
            x[I[g], O_JOINT + JOINTS.index(v.joint)] = 1
        self.x = x
        self.part = [(I[n], I[o]) for n, o in T.owner.items() if o is not None]
        self.regions = [(r, I[r]) for r in T.regions]


def encode(st: Static, s: State, rp=None):
    """(x, edges): node features and {relation index: array (E, 2) of (source, target)}."""
    T, I = st.T, st.idx
    x = st.x.copy()
    if rp is not None:
        for n in rp.nodes:
            if n in I:
                x[I[n], O_RP] = 1
        for a in ARMS:
            x[I[a], O_RP + 1] = min(rp.h, 40) / 20.0
    for r, i in st.regions:
        x[i, O_REG] = R.accessible(T, s, r)
        x[i, O_REG + 1] = R.empty(T, s, r)
    e = {k: [] for k in RELS}
    e["part"] = st.part
    for n, r in s.loc.items():
        if r is not None:
            e["loc"].append((I[n], I[r]))
    for a in ARMS:
        if s.hold[a] is not None:
            e["hold"].append((I[a], I[s.hold[a]]))
        if s.at[a] is not None:
            e["at"].append((I[a], I[s.at[a]]))
        e["reach"] += [(I[a], I[n]) for n in T.nodes if R.reach(T, s, a, n)]
    if BLOCKED:
        e["blocked"] = []
        for r, i in st.regions:
            if not x[i, O_REG]:
                e["blocked"] += [(i, I[b]) for b in R.blockers(T, s, r) if b in I]
        for o in T.movable:
            e["blocked"] += [(I[o], I[y]) for y in R.stacked_on(T, s, o)]
    for n, r in T.goal.items():
        if not GOAL_UNMET_ONLY or s.loc.get(n) != r:
            e["goal"].append((I[n], I[r]))
    edges = {}
    for k, rel in enumerate(RELS):
        arr = np.array(e[rel], np.int64).reshape(-1, 2)
        edges[2 * k] = arr
        edges[2 * k + 1] = arr[:, ::-1].copy()
    return x, edges


def slots(st: Static, s: State, steps: list, rp=None) -> np.ndarray:
    """(C, 2, 4): for every candidate joint step, the (kind, arm, object, target) of the left and the right arm
    (plus column 4 with RELAX: the arm's primitive is on the relaxed plan)."""
    I = st.idx
    out = np.full((len(steps), 2, SLOT_COLS), -1, np.int64)
    for c, step in enumerate(steps):
        for k, a in enumerate(ARMS):
            x = next((y for y in step if a in y.arms), None)
            kind, obj, tgt = "idle", None, None
            if x is not None:
                kind, obj, tgt = x.kind, x.obj, x.target
                if kind == "handover":
                    obj = s.hold[x.arms[0]]
                    kind = "handover" if a == x.arms[0] else "receive"
                elif kind in ("release", "insert", "letgo", "hold"):
                    obj = s.hold[a]
            out[c, k, :4] = [SLOT_KINDS.index(kind), I[a], -1 if obj is None else I[obj], -1 if tgt is None else I[tgt]]
            if rp is not None:
                out[c, k, 4] = int(x is not None and x in rp.plan)
    return out


def featurize(st: Static, s: State, steps: list) -> dict:
    rp = None
    if RELAX:
        import relaxed
        rp = relaxed.relaxed_plan(st.T, s)
    x, edges = encode(st, s, rp)
    return {"x": x, "edges": edges, "slots": slots(st, s, steps, rp)}
