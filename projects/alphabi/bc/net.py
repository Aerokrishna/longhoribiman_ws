"""Policy-value network over the scene graph.

Encoder: relational message passing. Each layer: per relation r, messages W_r h_src averaged over a node's
incoming r-edges; h ← LayerNorm(h + MLP([h, Σ_r m_r])). Pooled graph embedding: mean over nodes.

Policy: every legal joint step of the state is scored. A step is two slots (left, right), each embedded as
    e = E_kind + A h_arm + O h_object + T h_target          (absent object / target: zero)
and scored by MLP([e_left, e_right, g]). The softmax is over the state's legal steps, so illegal steps never get
probability and the pointer-style slot embeddings work for any number of nodes.
Value: MLP(g) → remaining optimal steps (scaled by 1/20).
"""
from __future__ import annotations

import torch
from torch import nn

import graph as GR


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class Net(nn.Module):
    def __init__(self, hidden: int = 128, layers: int = 5):
        super().__init__()
        self.inp = nn.Linear(GR.F, hidden)
        self.rel = nn.ModuleList(nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(GR.R))
                                 for _ in range(layers))
        self.upd = nn.ModuleList(mlp(2 * hidden, hidden, hidden) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.kind = nn.Embedding(len(GR.SLOT_KINDS), hidden)
        self.arm, self.obj, self.tgt = (nn.Linear(hidden, hidden, bias=False) for _ in range(3))
        self.score = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                   nn.Linear(hidden, 1))
        self.value = mlp(hidden, hidden, 1)

    def encode(self, x, edges, n_nodes):
        h = self.inp(x)
        live = [(r, src, dst) for r, (src, dst) in edges.items() if src.numel()]
        inv = {r: 1.0 / torch.zeros(h.shape[0], 1).index_add_(0, dst, torch.ones(len(dst), 1)).clamp(min=1)
               for r, src, dst in live}
        for rel, upd, norm in zip(self.rel, self.upd, self.norm):
            agg = torch.zeros_like(h)
            for r, src, dst in live:
                agg = agg + torch.zeros_like(h).index_add_(0, dst, rel[r](h[src])) * inv[r]
            h = norm(h + upd(torch.cat([h, agg], -1)))
        return h

    def forward(self, batch):
        """Scores of every candidate step (flat) and the value of every state."""
        h = self.encode(batch["x"], batch["edges"], batch["n"])
        n_graphs = batch["graph_ptr"].numel()
        g = torch.zeros(n_graphs, h.shape[1], device=h.device).index_add_(0, batch["node_graph"], h)
        g = g / batch["graph_size"].unsqueeze(1)
        hz = torch.cat([h, torch.zeros(1, h.shape[1], device=h.device)])     # index -1 → zero row
        sl = batch["slots"]                                                    # (C, 2, 4)
        pick = lambda col: hz[sl[:, :, col].clamp(min=-1)]                     # -1 → last (zero) row
        e = self.kind(sl[:, :, 0]) + self.arm(pick(1)) + self.obj(pick(2)) + self.tgt(pick(3))   # (C, 2, H)
        gc = g[batch["cand_graph"]]
        scores = self.score(torch.cat([e[:, 0], e[:, 1], gc], -1)).squeeze(-1)
        value = self.value(g).squeeze(-1)
        return scores, value
