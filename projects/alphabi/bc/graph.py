"""Scene graph of a minimal-model state (v0: symbolic, no poses), and the features of candidate joint steps.

Nodes: the two arms, every region the hands can be at (including a drawer's open position), every object (items,
containers, heavy items, trays, drawers). A place is a region node (surface, drawer inside, insertion site) or an
object node (tray, container). Node names never enter the features, so the network sees structure, not identities.

Node features (F = 30):
    type (7)          arm, item, heavy, container, tray (any two-handed object), drawer, region
    region kind (9)   home, surface, drawer inside, tray opening, drawer handle, tray handle, handover point, open pos,
                      spot (where a two-handed object can stand; its openings and handles are parts of the spot)
    arm side (2)      left, right
    dynamic (11)      arm holds an item / a body; object in hand / in the air (tray up) / has a goal / goal met;
                      drawer open / must end closed; place occupied (capacity-1) / place reachable now (drawer open,
                      tray down); goal is "lifted"
Edges (each also reversed, as its own relation, R = 16):
    loc   object → the place it is in / on          hold  arm → object it grips
    ee    arm → region the hand is at                reach arm → region it can reach
    goal  object → goal place                        part  region → object it belongs to (opening, handle, inside)
    push  region → region along a push path          access region → container place reached there (the
                                                     region the container stands at now)
Candidate joint step: two slots (left, right), each (kind, arm, object, target); a coupled silo fills both slots
(handover: give / receive at the point; carry: both lift the object, or carry it to a target spot).
"""
from __future__ import annotations

import numpy as np

import model as Mo

TYPES = ["arm", "item", "heavy", "container", "tray", "drawer", "region"]
KINDS = ["home", "surface", "drawer-in", "tray-opening", "drawer-handle", "tray-handle", "air", "open", "spot"]
RELS = ["loc", "hold", "ee", "reach", "goal", "part", "push", "access"]
R = 2 * len(RELS)
F = len(TYPES) + len(KINDS) + 2 + 11
SLOT_KINDS = ["idle", "move", "joint-open", "joint-closed", "grasp", "release", "letgo", "push", "give", "receive",
              "carry-up", "carry-to"]


class Static:
    """The parts of the graph that do not change during a task."""

    def __init__(self, M: Mo.Model):
        self.M = M
        regions = list(M.nodes) + [x for x in M.spots() if x not in M.nodes]
        objects = list(M.movable) + list(M.articulated)
        self.names = list(M.arms) + regions + objects
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.n = len(self.names)
        x = np.zeros((self.n, F), np.float32)
        for a in M.arms:
            x[self.idx[a], TYPES.index("arm")] = 1
            x[self.idx[a], len(TYPES) + len(KINDS) + (0 if a == M.arms[0] else 1)] = 1
        for o in objects:
            t = ("drawer" if o in M.articulated else "tray" if o in M.bimanual else "container" if o in M.containers
                 else "item" if o in M.items else "heavy")
            x[self.idx[o], TYPES.index(t)] = 1
        kind = {}
        for r in regions:
            kind[r] = "home"
        for p, pl in M.places.items():
            if pl.kind in ("surface", "site"):
                kind[p] = "surface"
            elif pl.kind == "drawer":
                kind[p] = "drawer-in"
        for t, spots in M.bimanual.items():
            for sx, sp in spots.items():
                kind[sx] = "spot"
                for r in sp.access:
                    kind[r] = "tray-opening"
                for r in sp.handles.values():
                    kind[r] = "tray-handle"
        for d, art in M.articulated.items():
            kind[art.handle] = "drawer-handle"
            kind[art.open_node] = "open"
        for r in M.handover_nodes:
            kind[r] = "air"
        for r in regions:
            x[self.idx[r], TYPES.index("region")] = 1
            x[self.idx[r], len(TYPES) + KINDS.index(kind[r])] = 1
        self.x = x
        e = {rel: [] for rel in RELS}
        for a in M.arms:
            e["reach"] += [(self.idx[a], self.idx[r]) for r in M.reach[a] if r in self.idx]
        for p, pl in M.places.items():
            for r in pl.access:
                e["part"].append((self.idx[r], self.idx[pl.owner if pl.owner else p]))
        for t, spots in M.bimanual.items():    # openings and handles belong to a spot; the object stands at one
            for sx, sp in spots.items():
                e["part"] += [(self.idx[r], self.idx[sx]) for r in (*sp.access, *sp.handles.values())]
        for d, art in M.articulated.items():
            e["part"] += [(self.idx[art.handle], self.idx[d]), (self.idx[art.open_node], self.idx[d])]
            if art.inside:
                e["part"].append((self.idx[art.inside], self.idx[d]))
        e["push"] = [(self.idx[f], self.idx[t]) for f, t in M.push_paths]
        for o, g in M.goal_loc.items():
            g = g[3:] if g.startswith("up@") else g
            if g in self.idx:
                e["goal"].append((self.idx[o], self.idx[g]))
        self.static_edges = e
        self.dyn0 = len(TYPES) + len(KINDS) + 2

    def node_of_place(self, p: str) -> int | None:
        return self.idx.get(p)


def encode(st: Static, s: Mo.State) -> tuple[np.ndarray, dict]:
    """Node features and edges (by relation, both directions) of state s."""
    M, idx, d0 = st.M, st.idx, st.dyn0
    x = st.x.copy()
    e = {rel: list(v) for rel, v in st.static_edges.items()}
    for a in M.arms:
        h = s.hold[a]
        if h is not None:
            x[idx[a], d0 + (0 if h in M.items else 1)] = 1
            e["hold"].append((idx[a], idx[h]))
        e["ee"].append((idx[a], idx[s.ee[a]]))
    occupied = {}
    for o in M.movable:
        v = s.loc[o]
        if v == "hand":
            x[idx[o], d0 + 2] = 1
        elif v.startswith("up@"):
            x[idx[o], d0 + 3] = 1
            e["loc"].append((idx[o], idx[v[3:]]))
        elif v in idx:
            e["loc"].append((idx[o], idx[v]))
            occupied[v] = occupied.get(v, 0) + 1
        if o in M.goal_loc:
            x[idx[o], d0 + 4] = 1
            x[idx[o], d0 + 5] = float(v == M.goal_loc[o])
            x[idx[o], d0 + 10] = float(M.goal_loc[o].startswith("up@"))     # goal: in the air (lifted)
    for dname in M.articulated:
        x[idx[dname], d0 + 6] = float(s.q[dname] == "open")
        x[idx[dname], d0 + 7] = float(M.goal_q.get(dname) == "closed")
        x[idx[dname], d0 + 4] = float(dname in M.goal_q)
        x[idx[dname], d0 + 5] = float(dname in M.goal_q and s.q[dname] == M.goal_q[dname])
    for p, pl in M.places.items():
        i = idx.get(p)
        if i is None:
            continue
        if pl.capacity is not None and occupied.get(p, 0) >= pl.capacity:
            x[i, d0 + 8] = 1
        if pl.kind == "drawer":
            x[i, d0 + 9] = float(s.q[pl.owner] == "open")
        elif pl.kind == "tray":
            x[i, d0 + 9] = float(not s.loc[pl.owner].startswith("up@"))
        else:
            x[i, d0 + 9] = 1.0
        if pl.kind == "container":           # reached at the container's current region
            r = s.loc[pl.owner]
            if r in idx:
                e["access"].append((idx[r], i))
    edges = {}
    for k, rel in enumerate(RELS):
        pairs = np.array(e[rel], np.int64).reshape(-1, 2)
        edges[2 * k] = pairs
        edges[2 * k + 1] = pairs[:, ::-1].copy()
    return x, edges


def slots(st: Static, s: Mo.State, step) -> np.ndarray:
    """(2, 4) int array: per slot (left, right): kind, arm node, object node, target node (-1: none)."""
    M, idx = st.M, st.idx
    out = np.full((2, 4), -1, np.int64)
    for j, a in enumerate(M.arms):
        out[j, 0], out[j, 1] = SLOT_KINDS.index("idle"), idx[a]
    for x in step:
        if x.kind == "handover":
            g, r = x.arms
            item = s.hold[g]
            for a, k in ((g, "give"), (r, "receive")):
                j = M.arms.index(a)
                out[j] = [SLOT_KINDS.index(k), idx[a], idx[item], idx[x.target]]
            continue
        if x.kind == "carry":
            k, tgt = ("carry-up", -1) if x.target == "up" else ("carry-to", idx[x.target])
            for j, a in enumerate(M.arms):
                out[j] = [SLOT_KINDS.index(k), idx[a], idx[x.obj], tgt]
            continue
        a = x.arms[0]
        j = M.arms.index(a)
        if x.kind == "move":
            out[j] = [SLOT_KINDS.index("move"), idx[a], idx[s.hold[a]] if s.hold[a] else -1, idx[x.target]]
        elif x.kind == "joint":
            art = M.articulated[x.obj]
            tgt = art.open_node if x.target == "open" else art.handle
            out[j] = [SLOT_KINDS.index(f"joint-{x.target}"), idx[a], idx[x.obj], idx[tgt]]
        elif x.kind == "grasp":
            where = s.loc.get(x.obj, "")
            out[j] = [SLOT_KINDS.index("grasp"), idx[a], idx[x.obj], idx.get(where[3:] if where.startswith("up@") else where, -1)]
        elif x.kind == "release":
            out[j] = [SLOT_KINDS.index("release"), idx[a], idx[s.hold[a]], idx[x.target]]
        elif x.kind == "letgo":
            out[j] = [SLOT_KINDS.index("letgo"), idx[a], idx[s.hold[a]], -1]
        elif x.kind == "push":
            out[j] = [SLOT_KINDS.index("push"), idx[a], idx[x.obj], idx[x.target]]
    return out
