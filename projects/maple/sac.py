"""MAPLE's hierarchical SAC (Nasiriany et al. 2022, §III-C and Algorithm 1), CPU PyTorch.

Networks
    task policy       pi_tsk(a | s): MLP -> k logits (categorical over the enabled primitive types)
    parameter policy  pi_p(x | s, a): one MLP sub-network per type (batched as one stacked network), each a
                      tanh-Gaussian over D_A dims; only the first d_a dims of type a are used (the rest are masked
                      out of the log-probability and of the critic input, i.e. truncated)
    critics           Q1, Q2 (s, one-hot(a), x masked to d_a), with Polyak-averaged targets
    Flat ablation     one parameter network shared by all types, sampled independently of the type (Lee et al. 2020,
                      Neunert et al. 2019)

Losses (the expectation over the discrete type is taken exactly over all k types instead of sampled):
    J_Q   = (Q(s,a,x) - [c r + gamma (1-d) sum_a' pi_tsk(a'|s') (min Qbar(s',a',x'_a') - alpha_t log pi_tsk(a'|s')
                                                                 - alpha_p[a'] log pi_p(x'_a'|s',a'))])^2
    J_tsk = sum_a pi_tsk(a|s) [alpha_t log pi_tsk(a|s) - Q(s,a,x_a)]               x_a ~ pi_p(.|s,a), no gradient to pi_p
    J_p   = mean_a [alpha_p[a] log pi_p(x_a|s,a) - Q(s,a,x_a)]                    reparameterised
J_p averages over all types (not weighted by pi_tsk): every type's parameters keep improving on every state, so the
task policy compares types at their best parameters rather than at the parameters it happened to train.

Entropy: alpha_t tuned to a target entropy 0.5 log k (MAPLE); one alpha_p per type tuned to -d_a (MAPLE: one alpha_p,
target -max d_a). Raised exploration targets (0.95 log k, 0 per dim) exist but are off by default (see targets()).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


def mlp(i: int, o: int, hidden=(256, 256)) -> nn.Sequential:
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class StackedMLP(nn.Module):
    """k independent MLPs evaluated together: input (B, i) -> output (k, B, o)."""

    def __init__(self, k: int, i: int, o: int, hidden=(256, 256)):
        super().__init__()
        dims = [i, *hidden, o]
        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        for a, b in zip(dims[:-1], dims[1:]):
            w = torch.empty(k, a, b)
            for j in range(k):
                nn.init.kaiming_uniform_(w[j].T, a=math.sqrt(5))     # as nn.Linear
            self.W.append(nn.Parameter(w))
            self.b.append(nn.Parameter(torch.empty(k, 1, b).uniform_(-1 / math.sqrt(a), 1 / math.sqrt(a))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(0).expand(self.W[0].shape[0], -1, -1)
        for n, (W, b) in enumerate(zip(self.W, self.b)):
            h = torch.baddbmm(b, h, W)
            if n < len(self.W) - 1:
                h = F.relu(h)
        return h


class Agent(nn.Module):
    def __init__(self, obs_dim: int, dims: list[int], d_a: int = 7, hidden=(256, 256), flat: bool = False,
                 lr: float = 3e-4, gamma: float = 0.99, tau: float = 5e-3, reward_scale: float = 5.0):
        super().__init__()
        self.k, self.D, self.flat = len(dims), d_a, flat
        self.gamma, self.tau, self.reward_scale = gamma, tau, reward_scale
        mask = torch.zeros(self.k, d_a)
        for j, d in enumerate(dims):
            mask[j, :d] = 1.0
        self.register_buffer("mask", mask)                                          # (k, D)
        self.register_buffer("d_a", torch.tensor(dims, dtype=torch.float32))
        self.task = mlp(obs_dim, self.k, hidden)
        self.param = StackedMLP(1 if flat else self.k, obs_dim, 2 * d_a, hidden)
        q_in = obs_dim + self.k + d_a
        self.q1, self.q2 = mlp(q_in, 1, hidden), mlp(q_in, 1, hidden)
        self.q1_t, self.q2_t = mlp(q_in, 1, hidden), mlp(q_in, 1, hidden)
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())
        for p in [*self.q1_t.parameters(), *self.q2_t.parameters()]:
            p.requires_grad_(False)
        self.log_alpha_t = nn.Parameter(torch.zeros(()))
        self.log_alpha_p = nn.Parameter(torch.zeros(self.k))
        self.opt_q = torch.optim.Adam([*self.q1.parameters(), *self.q2.parameters()], lr=lr)
        self.opt_pi = torch.optim.Adam([*self.task.parameters(), *self.param.parameters()], lr=lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha_t, self.log_alpha_p], lr=lr)
        self.explore = True
        self.raise_entropy = False   # raised targets while exploring (off: see targets())

    # ------------------------------------------------------------------ policies
    def targets(self) -> tuple[float, torch.Tensor]:
        """Target entropies (type, per-type params). The raised exploration targets are off by default: the type
        entropy never reached 0.95 log k, alpha_t grew to ~6, and the per-decision entropy bonus (~12) outweighed the
        task reward, so many short decisions (atomic moves) paid best (T1 runs 3-5)."""
        if self.explore and self.raise_entropy:
            return 0.95 * math.log(self.k), torch.zeros(self.k)
        return 0.5 * math.log(self.k), -self.d_a

    def params_all(self, obs: torch.Tensor, deterministic: bool = False):
        """Parameters for every type: u (k, B, D) in [-1, 1] (masked to d_a), log pi_p (k, B)."""
        out = self.param(obs)
        if self.flat:
            out = out.expand(self.k, -1, -1)
        mu, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        if deterministic:
            pre = mu
        else:
            pre = mu + log_std.exp() * torch.randn_like(mu)
        u = torch.tanh(pre)
        logp = (-0.5 * ((pre - mu) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
                - torch.log(1 - u.pow(2) + 1e-6))
        m = self.mask.unsqueeze(1)
        return u * m, (logp * m).sum(-1)

    def task_dist(self, obs: torch.Tensor):
        logits = self.task(obs)
        return F.softmax(logits, -1), F.log_softmax(logits, -1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False, eps_type: float = 0.0
            ) -> tuple[np.ndarray, np.ndarray]:
        """Type from pi_tsk (with probability eps_type a uniformly random type instead), params from pi_p(.|s, a)."""
        o = torch.as_tensor(obs, dtype=torch.float32).reshape(-1, obs.shape[-1])
        pi, _ = self.task_dist(o)
        a = pi.argmax(-1) if deterministic else torch.multinomial(pi, 1).squeeze(-1)
        if eps_type > 0.0:
            swap = torch.rand(len(a)) < eps_type
            a = torch.where(swap, torch.randint(0, self.k, (len(a),)), a)
        u, _ = self.params_all(o, deterministic)
        u = u[a, torch.arange(len(a))]
        return a.numpy(), u.numpy()

    # ------------------------------------------------------------------ critics
    def _q_all(self, nets, obs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Q for every type: obs (B, n), u (k, B, D) -> (B, k) for each net in `nets`."""
        k, B = u.shape[:2]
        o = obs.unsqueeze(0).expand(k, -1, -1)
        onehot = torch.eye(k).unsqueeze(1).expand(-1, B, -1)
        x = torch.cat([o, onehot, u], -1).reshape(k * B, -1)
        return [net(x).reshape(k, B).T for net in nets]

    def _q(self, nets, obs, a, u):
        x = torch.cat([obs, F.one_hot(a, self.k).float(), u * self.mask[a]], -1)
        return [net(x).squeeze(-1) for net in nets]

    # ------------------------------------------------------------------ update
    def update(self, batch: dict) -> dict:
        o, a, u, r, o2, d = (batch[k] for k in ("obs", "a", "u", "r", "obs2", "done"))
        alpha_t, alpha_p = self.log_alpha_t.exp().detach(), self.log_alpha_p.exp().detach()

        with torch.no_grad():
            pi2, logpi2 = self.task_dist(o2)
            u2, logp2 = self.params_all(o2)
            q1t, q2t = self._q_all((self.q1_t, self.q2_t), o2, u2)
            v2 = (pi2 * (torch.min(q1t, q2t) - alpha_t * logpi2 - alpha_p * logp2.T)).sum(-1)
            y = self.reward_scale * r + self.gamma * (1.0 - d) * v2
        q1, q2 = self._q((self.q1, self.q2), o, a, u)
        loss_q = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_q.zero_grad()
        loss_q.backward()
        self.opt_q.step()

        pi, logpi = self.task_dist(o)
        un, logp = self.params_all(o)
        for p in [*self.q1.parameters(), *self.q2.parameters()]:
            p.requires_grad_(False)
        qa1, qa2 = self._q_all((self.q1, self.q2), o, un)
        for p in [*self.q1.parameters(), *self.q2.parameters()]:
            p.requires_grad_(True)
        qmin = torch.min(qa1, qa2)                                                    # (B, k)
        loss_tsk = (pi * (alpha_t * logpi - qmin.detach())).sum(-1).mean()
        used = (self.d_a > 0).float()
        loss_p = ((alpha_p * logp.T - qmin) * used).sum(-1).mean() / used.sum()
        self.opt_pi.zero_grad()
        (loss_tsk + loss_p).backward()
        self.opt_pi.step()

        tgt_t, tgt_p = self.targets()
        ent_t = -(pi * logpi).sum(-1).detach()
        loss_alpha = (self.log_alpha_t * (ent_t - tgt_t)).mean()
        loss_alpha = loss_alpha - (self.log_alpha_p * (logp.T.detach() + tgt_p) * used).sum(-1).mean()
        self.opt_alpha.zero_grad()
        loss_alpha.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)
        return {"loss_q": loss_q.item(), "loss_tsk": loss_tsk.item(), "loss_p": loss_p.item(),
                "q": q1.mean().item(), "ent_t": ent_t.mean().item(), "alpha_t": alpha_t.item(),
                "alpha_p": alpha_p[self.d_a > 0].mean().item()}


class Replay:
    def __init__(self, obs_dim: int, d_a: int, size: int):
        self.size, self.n, self.i = size, 0, 0
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.obs2 = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros(size, np.int64)
        self.u = np.zeros((size, d_a), np.float32)
        self.r = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)

    def add(self, o, a, u, r, o2, d):
        j = self.i
        self.obs[j], self.a[j], self.u[j], self.r[j], self.obs2[j], self.done[j] = o, a, u, r, o2, d
        self.i = (self.i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, b: int, rng) -> dict:
        idx = rng.integers(0, self.n, b)
        return {k: torch.as_tensor(getattr(self, k)[idx]) for k in ("obs", "a", "u", "r", "obs2", "done")}
