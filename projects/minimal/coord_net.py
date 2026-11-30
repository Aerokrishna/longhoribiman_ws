"""Coordination network (coordination_policy_ideas.md §3): the GNN (m3d4) plus geometry and a time / interaction value.

    encoder      m3d4's relational GNN; node input = symbolic features (graph.py) + geometry (GEO columns, below),
                 the geometry through its own linear layer with zero initial weights: at the start the network is
                 exactly m3d4
    policy       m3d4's candidate scorer, retrained on the search's targets (visit shares)
    value (new)  3 outputs from the graph embedding: remaining sim time / 30 s, remaining interaction cost / 10,
                 success logit
    old value    m3d4's step-to-go head, kept, unused

Geometry per node (robot base frame = world here; positions minus ORIGIN, the middle of the table top):
    0-2  position (hand TCP for an arm, body origin for an object, site for a region / grasp point)
    3    position known
    4    arm busy (running an action)
    5    time since its running action started / 10 s
    6    distance from the hand to its running action's target [m]
    7    distance between the two hands [m] (arm nodes)
    8-10 running action's target minus the hand position [m]

Needs MINIMAL_BLOCKED=1 (m3d4 was trained with the blocked relation).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

import graph as GR
from net import Net, mlp

GEO = 11
ORIGIN = np.array([0.55, 0.0, 0.95], np.float32)
T_SCALE, I_SCALE = 30.0, 10.0
OUT = Path(__file__).resolve().parent / "out"


class CoordNet(Net):
    def __init__(self, hidden: int = 128, layers: int = 5):
        super().__init__(hidden, layers)
        self.geo = nn.Linear(GEO, hidden, bias=False)
        nn.init.zeros_(self.geo.weight)
        self.v2 = mlp(hidden, hidden, 3)

    def encode_geo(self, x, geo, edges):
        h = self.inp(x) + self.geo(geo)
        live = [(r, src, dst) for r, (src, dst) in edges.items() if src.numel()]
        inv = {r: 1.0 / torch.zeros(h.shape[0], 1).index_add_(0, dst, torch.ones(len(dst), 1)).clamp(min=1)
               for r, src, dst in live}
        for rel, upd, norm in zip(self.rel, self.upd, self.norm):
            agg = torch.zeros_like(h)
            for r, src, dst in live:
                agg = agg + torch.zeros_like(h).index_add_(0, dst, rel[r](h[src])) * inv[r]
            h = norm(h + upd(torch.cat([h, agg], -1)))
        return h

    def forward(self, b):
        """(scores of every candidate (flat), value outputs (G, 3))."""
        h = self.encode_geo(b["x"], b["geo"], b["edges"])
        n = b["graph_size"].numel()
        g = torch.zeros(n, h.shape[1]).index_add_(0, b["node_graph"], h) / b["graph_size"].unsqueeze(1)
        hz = torch.cat([h, torch.zeros(1, h.shape[1])])
        sl = b["slots"]
        pick = lambda col: hz[sl[:, :, col]]
        e = self.kind(sl[:, :, 0]) + self.arm(pick(1)) + self.obj(pick(2)) + self.tgt(pick(3))
        scores = self.score(torch.cat([e[:, 0], e[:, 1], g[b["cand_graph"]]], -1)).squeeze(-1)
        return scores, self.v2(g)


def check_flags():
    if not GR.BLOCKED or GR.RELAX:
        raise SystemExit("set MINIMAL_BLOCKED=1 MINIMAL_RELAX=0 (the graph m3d4 was trained on)")


def load(path) -> CoordNet:
    """A CoordNet from a CoordNet checkpoint, or from a plain GNN checkpoint (m3d4: geometry off, new value head
    untrained). path: a file, or a run name under out/."""
    check_flags()
    p = Path(path)
    if not p.exists():
        p = OUT / str(path) / "model.pt"
    net = CoordNet()
    sd = torch.load(p, map_location="cpu")
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"geo.weight", "v2.0.weight", "v2.0.bias", "v2.2.weight",
                                               "v2.2.bias"}, (missing, unexpected)
    net.eval()
    return net


def load_anchor(path="m3d4") -> Net:
    """The frozen copy of the original GNN (no geometry): the anchor of the policy loss and the baseline."""
    check_flags()
    p = Path(path)
    if not p.exists():
        p = OUT / str(path) / "model.pt"
    net = Net()
    net.load_state_dict(torch.load(p, map_location="cpu"))
    net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return net


def collate(items: list[dict]) -> dict:
    """items: {x, edges, slots, geo, [pi]} -> batch for CoordNet (and for Net: it ignores geo)."""
    xs, geos, slots, cand_graph, node_graph, sizes, pis = [], [], [], [], [], [], []
    edges = {r: [] for r in range(GR.R_)}
    off = 0
    for g, b in enumerate(items):
        n = b["x"].shape[0]
        xs.append(b["x"])
        geos.append(b["geo"])
        for r, e in b["edges"].items():
            edges[r].append(e + off)
        sl = b["slots"].copy()
        sl[:, :, 1:4] = np.where(sl[:, :, 1:4] >= 0, sl[:, :, 1:4] + off, -1)
        slots.append(sl)
        cand_graph.append(np.full(len(sl), g))
        node_graph.append(np.full(n, g))
        sizes.append(n)
        pis.append(b["pi"] if b.get("pi") is not None else np.zeros(len(sl), np.float32))
        off += n
    E = {}
    for r, es in edges.items():
        e = np.concatenate(es) if es else np.zeros((0, 2), np.int64)
        E[r] = (torch.from_numpy(e[:, 0]), torch.from_numpy(e[:, 1]))
    return {"x": torch.from_numpy(np.concatenate(xs)), "geo": torch.from_numpy(np.concatenate(geos)), "edges": E,
            "slots": torch.from_numpy(np.concatenate(slots)),
            "cand_graph": torch.from_numpy(np.concatenate(cand_graph)),
            "node_graph": torch.from_numpy(np.concatenate(node_graph)),
            "graph_size": torch.tensor(sizes, dtype=torch.float32),
            "pi": torch.from_numpy(np.concatenate(pis).astype(np.float32))}


def value_cost(v: np.ndarray, lam: float, fail_pen: float) -> float:
    """The search's leaf estimate from the value outputs: remaining time + lam * interaction + fail_pen * P(fail)."""
    t, i, z = float(v[0]) * T_SCALE, float(v[1]) * I_SCALE, float(v[2])
    return max(t, 0.0) + lam * max(i, 0.0) + fail_pen / (1.0 + np.exp(z))
