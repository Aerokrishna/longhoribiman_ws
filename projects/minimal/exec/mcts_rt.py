#!/usr/bin/env python
"""MCTS + expert iteration in the real-time executor (coordination_policy_ideas.md §3; §5 steps 2-3), 2026-11-19.

One job = one episode on one scene. The episode runs in run_sim.run_realtime (unchanged executor); its decisions
(run_sim.choose) are taken over:

    node       a process paused at a decision (MuJoCo + executor state), waiting for commands from the job's
               coordinator on a unix socket: expand i (fork; the child takes candidate i and runs to the next
               decision, where it pauses as a new node), rollout (fork; the child plays to the end with the current
               policy, greedy), kill
    edge cost  measured between two decisions: sim seconds + lam * interaction cost
    interaction cost (measured, per tick, from the hands' positions): time the two hands are closer than D_SAFE,
               weighted by (D_SAFE - d) / D_SAFE; plus BACKOUT s per back-out of the executor. Exempt while a two-arm
               action runs, both arms go to the same node (a deliberate meeting), or an arm works on what the other holds.
    leaf       rollout (round 0: no value head yet) or the value head (coord_net.value_cost)

Modes:
    sweep      round 0: at every decision each of the top-k candidates is expanded once and evaluated by a rollout;
               the episode takes the cheapest (one-step lookahead with rollouts). Policy target: softmax of minus
               cost / TAU over the candidates. Every state of every rollout is a value example.
    search     PUCT over the top-k candidates with the network's prior, --sims expansions per decision, value-head
               leaves; the episode takes the most visited; policy target = visit shares.
    puct       (2026-12-10) classical PUCT: every expanded node's children are the network's top-k (default 3),
               prior = their renormalised scores. The sim is deterministic, so a subtree with nothing left to expand
               is skipped, and the top-1 child of a rolled-out node takes that rollout's cost (no new rollout).
               --sims counts rollouts in the tree, kept subtree included. Selection per node: Q scaled within the node (range at least
               Q_SCALE s), unvisited children start at the node's own mean (first-play urgency), so a sibling is
               tried only when the visited line looks worse than average or its prior bonus wins. All root children
               are tried once. Each simulation expands one new child and plays it out to the end with the policy
               (greedy); the cost (sim s + lam * interaction + FAIL_PEN on failure) is backed up. The kept subtree's
               visits count toward --sims. Edges also keep the best cost found below them (B); selection uses
               B, and the episode plays the root child with the lowest B (deterministic sim: that path replays
               exactly). A rollout stops early once its path costs --cut-margin s more than the root's best (it
               can no longer change the choice or the target). Policy target (best_target): softmax(-(B - min B)
               / TAU), children within TIE s of the best share by the prior. Trace: pi (target), visits, Q, B.
               Memory: an episode starts only with --mem-start GB free; a decision stops simulating below
               --mem-floor GB (counted in meta mem_limited), so a run degrades instead of running out of RAM.
    eval       the network's policy alone (greedy, no search), for the comparison.

Scenes (step 3): seed 0 is the scene as built; seed > 0 moves every surface region on the table (and what stands on
it) by up to --jitter m in x and y.

Output: <out>/<env>_s<seed>.pkl ({"meta", "policy": [examples], "value": [examples]}), one line of JSON per job on
stdout. Run with MINIMAL_BLOCKED=1 in the armos venv:

    MINIMAL_BLOCKED=1 python exec/mcts_rt.py --mode sweep --net m3d4 --envs env6 --seeds 0 1 2 --out out/coord/r0 -j 3
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import signal
import socket
import sys
import time
import traceback
import types
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_sim as RS                                   # noqa: E402  (puts projects/minimal and the workspace on sys.path)
import sim_exec as X                                   # noqa: E402

import mujoco                                          # noqa: E402
import torch                                           # noqa: E402

import coord_net as CN                                 # noqa: E402
import graph as GR                                     # noqa: E402
import train as TR                                     # noqa: E402
from task import ARMS                                  # noqa: E402

D_SAFE = 0.18          # [m] hands closer than this cost interaction
BACKOUT = 1.0          # [s] interaction cost of one executor back-out
FAIL_PEN = 60.0        # [s] cost of a failed episode
TAU = 1.0              # [s] temperature of the sweep's policy target
Q_SCALE = 1.0          # [s] puct: smallest Q range a node is scaled by (sub-second gaps stay small)
TIE = 0.5              # [s] puct target: root children within this of the best are a tie (shared by the prior)
TICK_EVERY = 10        # proximity sampled every 10 control ticks
WAIT_S = 1800.0        # [s wall] a child that does not report within this is taken as failed

G = types.SimpleNamespace(robot=None, sc=None, running={}, inter=0.0, k=0, mode="node", conn=None, addr=None,
                          t_mark=0.0, i_mark=0.0, net=None, rec=None, jitter=0.0, seed=0, topk=6, horizon=None,
                          bound=None, t0=0.0, i0=0.0, lam=1.0)


def mem_free_gb() -> float:
    """MemAvailable of the machine [GB] (Linux)."""
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) / 1048576
    except OSError:
        pass
    return float("inf")


# ------------------------------------------------------------------------------------------------ hooks in the sim
def cut_check():
    """puct: a rollout stops as soon as its cost from its start passes G.bound (it can no longer be the best path;
    it reports the cost so far, a lower bound of its true cost, as `cut`)."""
    rb = G.robot
    if G.mode == "free" and G.bound is not None and (rb.t - G.t0) + G.lam * (G.inter - G.i0) > G.bound:
        G.conn.send({"kind": "rollout", "ok": False, "cut": True, "t": rb.t, "I": G.inter, "rec": []})
        os._exit(0)


def tick(robot, sc, running):
    G.robot, G.sc, G.running = robot, sc, running
    G.k += 1
    if G.bound is not None and G.k % TICK_EVERY == 0:
        cut_check()
    if G.k % TICK_EVERY:
        return
    recs = list({id(v): v for v in running.values()}.values())
    if any(len(r["x"].arms) == 2 for r in recs):
        return
    tg = [r["x"].target for r in recs if r["x"].target is not None]
    if len(tg) == 2 and tg[0] == tg[1]:
        return
    T = sc.T                                            # working on what the other hand holds (hold-and-insert)
    for r in recs:
        x = r["x"]
        ho = sc.held_obj.get("right" if x.arms[0] == "left" else "left")
        if ho is not None and ho in (x.obj, x.target, T.owner.get(x.target), T.owner.get(x.obj)):
            return
    d = float(np.linalg.norm(robot.tcp("left")[0] - robot.tcp("right")[0]))
    if d < D_SAFE:
        G.inter += (D_SAFE - d) / D_SAFE * TICK_EVERY * robot.dt


_backout = X.Executor.backout


def backout(self, arm):
    G.inter += BACKOUT
    return _backout(self, arm)


_scene_init = X.Scene.__init__


def scene_init(self, robot, bind, T):
    _scene_init(self, robot, bind, T)
    G.robot, G.sc = robot, self
    if G.seed > 0 and G.jitter > 0:
        randomise(self, robot, T, np.random.default_rng(G.seed))


def randomise(sc, robot, T, rng):
    """Move every surface region on the table (a world site), and the objects standing on it, by up to G.jitter m in
    x and y; regions on a push path stay. The symbolic task is unchanged."""
    m, d = robot.m, robot.d
    pushed = {r for pp in T.push_paths for r in pp}    # push paths stay as built (their ends must stay aligned)
    for r, info in sc.regions.items():
        if info.get("kind") != "surface" or r in pushed:
            continue
        sid = m.site(info["site"]).id
        if m.site_bodyid[sid] != 0:
            continue
        off = np.r_[rng.uniform(-G.jitter, G.jitter, 2), 0.0]
        m.site_pos[sid] += off
        for o, at in T.init.loc.items():
            if at != r or o not in sc.objects:
                continue
            b = m.body(sc.objects[o]["body"]).id
            j = m.body_jntadr[b]
            if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                a = m.jnt_qposadr[j]
                d.qpos[a:a + 3] += off
    mujoco.mj_forward(m, d)


def pos(n):
    sc, rb = G.sc, G.robot
    try:
        if n in ARMS:
            return rb.tcp(n)[0]
        if n in sc.objects and sc.objects[n].get("body"):
            return sc.pose(sc.objects[n]["body"])[0]
        if n in sc.regions:
            return sc.region_site(n)
        if n in sc.grasps:
            return sc.site(sc.grasps[n]["site"])
    except Exception:                                   # noqa: BLE001  (a node without a pose)
        return None
    return None


def geometry(st) -> np.ndarray:
    g = np.zeros((len(st.names), CN.GEO), np.float32)
    for i, n in enumerate(st.names):
        p = pos(n)
        if p is not None:
            g[i, :3] = np.asarray(p, np.float32) - CN.ORIGIN
            g[i, 3] = 1
    hands = {a: G.robot.tcp(a)[0] for a in ARMS}
    hd = float(np.linalg.norm(hands["left"] - hands["right"]))
    for a in ARMS:
        i = st.idx[a]
        g[i, 7] = hd
        r = G.running.get(a)
        if r is None:
            continue
        g[i, 4] = 1
        g[i, 5] = min(G.robot.t - r["t"], 20.0) / 10.0
        p = pos(r["x"].target) if r["x"].target is not None else None
        if p is not None:
            g[i, 8:11] = p - hands[a]
            g[i, 6] = float(np.linalg.norm(p - hands[a]))
    return g


def evaluate(st, s, cands):
    """The network at a decision: the top-k candidates (indices into cands), their renormalised prior, the example
    (graph, geometry, top-k slots) and the value outputs."""
    if None in s.loc:                                   # run_sim applies the other arm's running action to the observed
        s = s.copy()                                    # state; after a drop that can leave loc[None] (a branch the
        s.loc.pop(None)                                 # search explores, not the GNN's usual path)
    f = GR.featurize(st, s, cands)
    geo = geometry(st)
    with torch.no_grad():
        scores, v = G.net(CN.collate([{**f, "geo": geo}]))
    p = torch.softmax(scores, 0).numpy()
    top = np.argsort(-p, kind="stable")[:G.topk]          # ties: the first, as run_sim (argmax)
    P = p[top] / p[top].sum()
    ex = {"x": f["x"], "edges": f["edges"], "slots": f["slots"][top], "geo": geo}
    return top, P, ex, v[0].numpy()


def label(y) -> str:
    return " ‖ ".join(str(x) for x in sorted(y, key=str) if x.kind != "hold") or "wait"


def connect(addr) -> Connection:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(addr)
    return Connection(s.detach())


def choose(args, net, st, T, s, cands, seen, joint=True):
    """Replaces run_sim.choose in every sim process of a job."""
    top, P, ex, v = evaluate(st, s, cands)
    rb = G.robot
    if G.mode == "free":                                # rollout / eval: the policy, greedy
        if G.horizon is not None:                       # a short rollout: stop here, report the value head's estimate
            G.horizon -= 1
            if G.horizon <= 0:
                G.conn.send({"kind": "partial", "t": rb.t, "I": G.inter, "v": v})
                os._exit(0)
        cut_check()
        G.rec.append({"ex": ex, "t": rb.t, "I": G.inter})
        return cands[top[0]]
    G.conn.send({"kind": "node", "pid": os.getpid(), "dt": rb.t - G.t_mark, "inter": G.inter - G.i_mark,
                 "t": rb.t, "I": G.inter, "P": P, "v": v, "ex": ex, "cands": [label(cands[i]) for i in top]})
    G.t_mark, G.i_mark = rb.t, G.inter
    while True:
        try:
            cmd = G.conn.recv()
        except EOFError:
            os._exit(0)
        if cmd[0] == "kill":
            os._exit(0)
        if os.fork():
            continue
        G.conn = connect(G.addr)                        # the child: its own channel to the coordinator
        if cmd[0] == "expand":
            return cands[top[cmd[1]]]
        G.mode, G.rec = "free", []                      # rollout from this node (cmd[1]: decisions, None = to the end)
        G.horizon = cmd[1] if len(cmd) > 1 else None
        G.bound = cmd[2] if len(cmd) > 2 else None
        G.t0, G.i0 = rb.t, G.inter
        return cands[top[0]]


def sim_main(env, args, addr, mode):
    """Body of the episode's first sim process (forked from the job)."""
    log = os.environ.get("COORD_LOG")                   # debug: the first sim process's log goes to this directory
    fd = (os.open(f"{log}/{env}_s{G.seed}_{mode}.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644) if log
          else os.open(os.devnull, os.O_WRONLY))
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)      # forked nodes are reaped automatically
    G.addr, G.mode, G.rec = addr, mode, []
    G.conn = connect(addr)
    ok = False
    try:
        ok = RS.run_realtime(env, args, (G.net, GR, TR))
    except Exception:                                   # noqa: BLE001
        G.conn.send({"kind": "error", "tb": traceback.format_exc()})
    rb = G.robot
    if G.mode == "free":
        G.conn.send({"kind": "rollout", "ok": ok, "t": rb.t, "I": G.inter, "rec": G.rec})
    else:
        G.conn.send({"kind": "terminal", "ok": ok, "dt": rb.t - G.t_mark, "inter": G.inter - G.i_mark, "t": rb.t,
                     "I": G.inter})
    os._exit(0)


# ------------------------------------------------------------------------------------------------ the coordinator
class Node:
    def __init__(self, rep, conn):
        self.terminal = rep["kind"] != "node"
        self.ok = rep.get("ok", False)
        self.pid = rep.get("pid")
        self.conn = conn if not self.terminal else None
        self.dt, self.inter, self.t, self.I = rep["dt"], rep["inter"], rep["t"], rep["I"]
        self.P = rep.get("P", np.zeros(0))
        self.n = len(self.P)
        self.N, self.W = np.zeros(self.n), np.zeros(self.n)
        self.B = np.full(self.n, np.inf)                # puct: best (lowest) cost-to-go found through each child
        self.child: dict[int, Node] = {}
        self.v, self.ex, self.cands = rep.get("v"), rep.get("ex"), rep.get("cands", [])
        self.leaf = None                                # the leaf estimate of the remaining cost, once evaluated
        self.done = self.terminal or self.n == 0        # puct: nothing left to expand below (deterministic sim)
        self.R = 0                                      # puct: rollouts run in this node's subtree


def best_target(B: np.ndarray, P: np.ndarray) -> np.ndarray:
    """puct policy target from the best cost found through each root child: softmax(-(B - min B) / TAU); children
    within TIE s of the best are a tie, and their total share is split by the network's prior (all tied: the prior,
    no signal). Children never evaluated (inf) get 0."""
    B = np.asarray(B, float)
    ok = np.isfinite(B)
    d = np.where(ok, B - B[ok].min(), np.inf)
    w = np.where(ok, np.exp(-d / TAU), 0.0)
    tie = d < TIE
    if tie.sum() > 1:
        pt = P[tie] / P[tie].sum()
        w[tie] = w[tie].sum() * pt
    return w / w.sum()


def tdepth(n: Node) -> int:
    """Decisions below n in the search tree (non-terminal children only)."""
    kids = [c for c in n.child.values() if not c.terminal]
    return 1 + max(tdepth(c) for c in kids) if kids else 0


class Job:
    def __init__(self, a, env, seed):
        self.a, self.env, self.seed = a, env, seed
        self.addr = f"\0coord-{os.getpid()}-{env}-{seed}-{time.time_ns()}"
        self.lst = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.lst.bind(self.addr)
        self.lst.listen(64)
        self.lst.settimeout(WAIT_S)
        self.lo, self.hi = np.inf, -np.inf
        self.value_ex: list = []
        self.expansions = self.rollouts = 0
        self.reused, self.reuse_err, self.depths, self.tree_depth, self.cuts = 0, [], [], [], 0
        self.mem_limited, self.mem_min = 0, float("inf")

    def cost(self, c: Node) -> float:
        return c.dt + self.a.lam * c.inter

    def recv(self) -> tuple[dict, Connection | None]:
        try:
            s, _ = self.lst.accept()
        except socket.timeout:
            return {"kind": "error", "tb": "no child connected"}, None
        s.settimeout(None)
        conn = Connection(s.detach())
        if not conn.poll(WAIT_S):
            return {"kind": "error", "tb": "child silent"}, None
        try:
            rep = conn.recv()
        except EOFError:
            return {"kind": "error", "tb": "child died"}, None
        if rep["kind"] == "error":                      # followed by its terminal / rollout report
            print(f"   [{self.env} s{self.seed}] child error: " + " | ".join(rep["tb"].strip().splitlines()[-5:]),
                  file=sys.stderr)
            try:
                rep = conn.recv() if conn.poll(60) else rep
            except EOFError:
                pass
        return rep, conn

    def node(self, rep, conn, parent: Node | None) -> Node:
        if rep["kind"] == "error":                      # count as a failed terminal right after the parent
            t, I = (parent.t, parent.I) if parent else (0.0, 0.0)
            rep = {"kind": "terminal", "ok": False, "dt": 0.0, "inter": 0.0, "t": t, "I": I}
        return Node(rep, conn)

    def expand(self, n: Node, i: int) -> Node:
        n.conn.send(("expand", i))
        rep, conn = self.recv()
        self.expansions += 1
        c = self.node(rep, conn, n)
        n.child[i] = c
        if self.a.mode == "puct" and len(n.child) == n.n and n.conn is not None:
            n.conn.send(("kill",))                      # every child exists: n's paused process is never used again
            n.conn.close()
            n.conn, n.pid = None, None
        return c

    def evaluate(self, c: Node, bound: float | None = None) -> float:
        if c.leaf is not None:
            return c.leaf
        if c.terminal:
            c.leaf = 0.0 if c.ok else FAIL_PEN
        elif self.a.leaf in ("rollout", "mixed"):       # to the end, or `horizon` decisions + the value head
            cmd = ("rollout", None if self.a.leaf == "rollout" else self.a.horizon)
            c.conn.send(cmd + (bound,) if bound is not None else cmd)
            rep, conn = self.recv()
            self.rollouts += 1
            if conn is not None:
                conn.close()
            if rep.get("cut"):                          # stopped early: cost so far, a lower bound above `bound`
                self.cuts += 1
                c.leaf = (rep["t"] - c.t) + self.a.lam * (rep["I"] - c.I)
            elif rep["kind"] == "rollout":
                self.add_values(rep["rec"], rep["t"], rep["I"], rep["ok"])
                c.leaf = (rep["t"] - c.t) + self.a.lam * (rep["I"] - c.I) + (0.0 if rep["ok"] else FAIL_PEN)
            elif rep["kind"] == "partial":
                c.leaf = ((rep["t"] - c.t) + self.a.lam * (rep["I"] - c.I)
                          + CN.value_cost(rep["v"], self.a.lam, FAIL_PEN))
            else:
                c.leaf = FAIL_PEN
        else:
            c.leaf = CN.value_cost(c.v, self.a.lam, FAIL_PEN)
        return c.leaf

    def add_values(self, rec, t_end, I_end, ok):
        for r in rec:
            self.value_ex.append({**r["ex"], "pi": None, "ttg": t_end - r["t"], "itg": I_end - r["I"], "ok": ok})

    def backup(self, path, v):
        for n, i in reversed(path):
            v = self.cost(n.child[i]) + v
            n.N[i] += 1
            n.W[i] += v
            self.lo, self.hi = min(self.lo, v), max(self.hi, v)

    def select(self, n: Node) -> int:
        q = np.zeros(n.n)
        seen = n.N > 0
        if seen.any() and self.hi > self.lo:
            q[seen] = (self.hi - n.W[seen] / n.N[seen]) / (self.hi - self.lo)
        u = self.a.c_puct * n.P * np.sqrt(n.N.sum() + 1) / (1 + n.N)
        return int(np.argmax(q + u))

    def simulate(self, root: Node):
        n, path = root, []
        while True:
            i = self.select(n)
            path.append((n, i))
            if i in n.child:
                c = n.child[i]
                if c.terminal or c.n == 0:
                    v = self.evaluate(c)
                    break
                n = c
                continue
            c = self.expand(n, i)
            v = self.evaluate(c)
            break
        self.backup(path, v)

    # ---------------------------------------------------------------------------------------------- puct mode
    def q_scaled(self, n: Node) -> np.ndarray:
        """Per child, in [0, 1] (1 = cheapest), from the best cost found through it (the sim is deterministic, so a
        found path replays exactly; a mean would punish a child for its explored bad branches). The node's visited
        children set the range (at least Q_SCALE s); an unvisited child gets their mean (first-play urgency)."""
        seen = n.N > 0
        if not seen.any():
            return np.full(n.n, 0.5)
        Q = np.where(seen, n.B, n.B[seen].mean())
        lo, hi = Q.min(), Q.max()
        return (lo + max(hi - lo, Q_SCALE) - Q) / max(hi - lo, Q_SCALE)

    def select_puct(self, n: Node) -> int:
        """PUCT among the children that still have something to expand (the sim is deterministic: walking again
        into a finished subtree, e.g. down to a terminal, adds no information)."""
        u = self.a.c_puct * n.P * np.sqrt(n.N.sum() + 1) / (1 + n.N)
        score = self.q_scaled(n) + u
        for i, c in n.child.items():
            if c.done:
                score[i] = -np.inf
        return int(np.argmax(score))

    def leaf_puct(self, parent: Node, i: int, c: Node, bound: float | None = None) -> float:
        """Cost-to-go of a new child by a rollout to the end. The sim is deterministic and the rollout greedy, so for
        the top-1 child of a node whose own rollout is known it is that rollout minus the edge (checked with
        --check-reuse)."""
        if i == 0 and parent.leaf is not None and not c.terminal and not self.a.no_reuse:
            known = parent.leaf - self.cost(c)
            if self.a.check_reuse:
                v = self.evaluate(c, bound)
                self.reuse_err.append(round(v - known, 3))
                return v
            self.reused += 1
            c.leaf = known
            return known
        return self.evaluate(c, bound)

    def simulate_puct(self, root: Node, force: int | None = None):
        """Walk down by select_puct to a child not yet expanded, expand it, take its rollout cost (a fresh rollout,
        or the parent's minus the edge for a top-1 child), back up. Only fresh rollouts count toward the budget."""
        n, path = root, []
        while True:
            i = force if (force is not None and n is root) else self.select_puct(n)
            path.append((n, i))
            if i in n.child:
                n = n.child[i]
                continue
            r0 = self.rollouts
            c = self.expand(n, i)
            bound = None                                # early stop: only a path within cut_margin of the root's
            if self.a.cut_margin >= 0 and np.isfinite(root.B).any():   # best can matter (choice and target)
                g = sum(self.cost(m.child[j]) for m, j in path)          # cost root -> c
                bound = max(float(root.B.min()) + self.a.cut_margin - g, 0.0)
            v = self.leaf_puct(n, i, c, bound)
            fresh = self.rollouts - r0
            break
        self.depths.append(len(path))
        self.backup(path, v)
        for m, j in reversed(path):                     # best cost-to-go through each edge
            v = self.cost(m.child[j]) + v
            m.B[j] = min(m.B[j], v)
        c.R += fresh
        for m, _ in path:
            m.R += fresh
        for m, _ in reversed(path):                     # a node is done once all its children exist and are done
            if len(m.child) == m.n and all(x.done for x in m.child.values()):
                m.done = True
            else:
                break

    def kill(self, n: Node, keep: Node | None = None):
        if n is keep:
            return
        for c in n.child.values():
            self.kill(c, keep)
        if n.pid and not n.terminal:
            try:
                os.kill(n.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if n.conn is not None:
            n.conn.close()
            n.conn = None

    def run(self) -> dict:
        a = self.a
        self.max_steps = max_steps(self.env, a)
        args = argparse.Namespace(viewer=False, perturb=None, decide="greedy", max_steps=self.max_steps,
                                  time_budget=a.time_budget, no_preempt=False, debug=False, early=False,
                                  conflict="moves", run="coord", linger=0.0, lockstep=False, plan=False)
        G.seed = self.seed
        t_wall = time.time()
        mode = "free" if a.mode == "eval" else "node"
        root_pid = os.fork()
        if root_pid == 0:
            self.lst.close()
            sim_main(self.env, args, self.addr, mode)
        rng = np.random.default_rng(1000 + self.seed)
        policy_ex, decisions = [], []
        if a.mode == "eval":
            rep, conn = self.recv()
            ok = rep.get("ok", False)
            if rep["kind"] == "rollout":
                self.add_values(rep["rec"], rep["t"], rep["I"], ok)
            t_end, I_end = rep.get("t", 0.0), rep.get("I", 0.0)
        else:
            rep, conn = self.recv()
            root = self.node(rep, conn, None)
            while not root.terminal:
                if root.n > 1:
                    if a.mode == "sweep":
                        for i in range(root.n):
                            if i not in root.child:
                                self.expand(root, i)
                            self.backup([(root, i)], self.evaluate(root.child[i]))
                        Q = root.W / np.maximum(root.N, 1)
                        pi = np.exp(-(Q - Q.min()) / TAU)
                        pi /= pi.sum()
                        i = int(np.argmin(Q))
                    elif a.mode == "puct":
                        for i in range(root.n):             # every root child once
                            if i not in root.child:
                                self.simulate_puct(root, force=i)
                        while root.R < a.sims and not root.done:   # budget: rollouts in the tree (kept ones count)
                            free = mem_free_gb()
                            self.mem_min = min(self.mem_min, free)
                            if free < a.mem_floor:              # memory pressure: decide with the tree so far
                                self.mem_limited += 1
                                break
                            self.simulate_puct(root)
                        visits = root.N / root.N.sum()
                        pi = best_target(root.B, root.P)
                        i = int(np.argmin(root.B))          # the best path found (replays exactly)
                        self.tree_depth.append(tdepth(root))
                    else:
                        if a.noise > 0:
                            root.P = (1 - a.noise) * root.P + a.noise * rng.dirichlet([0.3] * root.n)
                        for _ in range(a.sims):
                            self.simulate(root)
                        pi = root.N / root.N.sum()
                        i = int(np.argmax(root.N))
                    if a.mode != "puct":
                        visits = pi
                    policy_ex.append({**root.ex, "pi": pi.astype(np.float32), "t": root.t, "I": root.I})
                    decisions.append({"t": round(root.t, 2), "cands": root.cands, "pi": np.round(pi, 3).tolist(),
                                      "visits": np.round(visits, 3).tolist(),
                                      "Q": np.round(root.W / np.maximum(root.N, 1), 2).tolist(),
                                      "B": np.round(root.B, 2).tolist(), "R": root.R, "chosen": i})
                else:
                    i = 0
                    self.value_ex.append({**root.ex, "pi": None, "t": root.t, "I": root.I})
                nxt = root.child.get(i) or self.expand(root, i)
                self.kill(root, keep=nxt)
                root = nxt
            ok, t_end, I_end = root.ok, root.t, root.I
            for e in policy_ex + [e for e in self.value_ex if "t" in e]:
                e.update(ttg=t_end - e.pop("t"), itg=I_end - e.pop("I"), ok=ok)
        try:
            os.waitpid(root_pid, os.WNOHANG)
        except ChildProcessError:
            pass
        self.lst.close()
        out = Path(a.out)
        meta = {"env": self.env, "seed": self.seed, "mode": a.mode, "net": a.net, "ok": bool(ok),
                "makespan": round(t_end, 2), "interaction": round(I_end, 2), "cost": round(t_end + a.lam * I_end, 2),
                "decisions": len(decisions), "expansions": self.expansions, "rollouts": self.rollouts,
                "policy_ex": len(policy_ex), "value_ex": len(self.value_ex), "max_steps": self.max_steps,
                "wall": round(time.time() - t_wall, 1)}
        if a.mode == "puct":
            meta.update(reused=self.reused, cuts=self.cuts, mem_limited=self.mem_limited,
                        mem_min_gb=round(self.mem_min, 2) if np.isfinite(self.mem_min) else None, sim_depth_med=float(np.median(self.depths)) if self.depths else 0,
                        sim_depth_max=max(self.depths, default=0), tree_depth=self.tree_depth,
                        overrides=sum(d["chosen"] != 0 for d in decisions),
                        root_n=[len(d["cands"]) for d in decisions])
            if a.check_reuse:
                meta["reuse_err"] = self.reuse_err
        with open(out / f"{self.env.replace('/', '_')}_s{self.seed}.pkl", "wb") as f:
            pickle.dump({"meta": {**meta, "trace": decisions}, "policy": policy_ex, "value": self.value_ex}, f)
        return meta


def plan_steps(env: str) -> int | None:
    """Joint steps of the scene's CP-SAT plan: gen/<name>.meta.json, or exec/plans/<env>.json (None if neither)."""
    try:
        if env.startswith("gen/"):
            f = X.ROOT / "sim" / "envs" / "gen" / f"{env[4:]}.meta.json"
            return int(json.loads(f.read_text())["steps"])
        f = HERE / "plans" / f"{env}.json"
        return len(json.loads(f.read_text())["plan"]) if f.exists() else None
    except (OSError, KeyError, ValueError):
        return None


def max_steps(env: str, a) -> int:
    """Decision budget of an episode: --max-steps-factor x the plan's joint steps (at least --min-steps, at most
    --max-steps); --max-steps when the factor is 0 or the scene has no plan. A compute budget only: an episode over it
    fails and pays FAIL_PEN like any other failure (m3d4 needs about 2.1 decisions per plan step)."""
    n = plan_steps(env) if a.max_steps_factor > 0 else None
    if n is None:
        return a.max_steps
    return int(min(a.max_steps, max(a.min_steps, round(a.max_steps_factor * n))))


def job(spec):
    a, env, seed = spec
    waited = 0.0
    while a.mem_start > 0 and mem_free_gb() < a.mem_start:   # admission: start only with enough free memory
        if waited % 300 == 0:
            print(f"   [{env} s{seed}] waiting for memory ({mem_free_gb():.1f} GB free < {a.mem_start} GB)",
                  file=sys.stderr, flush=True)
        time.sleep(10)
        waited += 10
    try:
        return Job(a, env, seed).run()
    except Exception:                                   # noqa: BLE001
        return {"env": env, "seed": seed, "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("sweep", "search", "puct", "eval"), required=True)
    ap.add_argument("--net", default="m3d4", help="CoordNet checkpoint, or a run under out/ (m3d4: the plain GNN)")
    ap.add_argument("--envs", nargs="+", default=["env2", "env4", "env5", "env6", "drawer"],
                    help="scenes: env1 .. env6, drawer, gen/<name> (generated), or @file (one name per line)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--jitter", type=float, default=0.03, help="[m] scene randomisation for seeds > 0")
    ap.add_argument("--topk", type=int, default=None, help="children per node (default: puct 3, else 6)")
    ap.add_argument("--sims", type=int, default=None, help="per decision (default: puct 128, search 32)")
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--noise", type=float, default=0.25, help="Dirichlet share at the root (search)")
    ap.add_argument("--lam", type=float, default=1.0, help="interaction weight [s per unit]")
    ap.add_argument("--leaf", choices=("rollout", "mixed", "value"), default=None,
                    help="leaf estimate (default: sweep rollout, search mixed): to the end / --horizon decisions + "
                         "the value head / the value head")
    ap.add_argument("--horizon", type=int, default=3, help="decisions of a short (mixed) rollout")
    ap.add_argument("--max-steps", type=int, default=120, help="decision budget (the cap, see --max-steps-factor)")
    ap.add_argument("--max-steps-factor", type=float, default=0.0,
                    help="decision budget = this x the plan's joint steps (0: --max-steps for every scene)")
    ap.add_argument("--min-steps", type=int, default=30, help="floor of the per-scene decision budget")
    ap.add_argument("--time-budget", type=float, default=300.0, help="[s sim]")
    ap.add_argument("--out", required=True)
    ap.add_argument("-j", type=int, default=4, help="jobs (episodes) in parallel")
    ap.add_argument("--no-reuse", action="store_true", help="puct: always roll out, even the top-1 child")
    ap.add_argument("--check-reuse", action="store_true", help="puct: roll out the top-1 child and record the error")
    ap.add_argument("--mem-start", type=float, default=4.0,
                    help="[GB free] an episode starts only above this (0: no check); one 128-sim puct episode "
                         "holds about 1.5 GB of paused sim processes")
    ap.add_argument("--mem-floor", type=float, default=2.0,
                    help="[GB free] puct: below this a decision stops simulating and uses its tree so far")
    ap.add_argument("--cut-margin", type=float, default=5.0,
                    help="puct: stop a rollout once its path costs this many s more than the root's best (<0: never)")
    a = ap.parse_args()
    a.leaf = a.leaf or ("rollout" if a.mode in ("sweep", "puct") else "mixed")
    a.topk = a.topk or (3 if a.mode == "puct" else 6)
    a.sims = a.sims or (128 if a.mode == "puct" else 32)
    if len(a.envs) == 1 and a.envs[0].startswith("@"):
        a.envs = [ln.strip() for ln in Path(a.envs[0][1:]).read_text().splitlines() if ln.strip()]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    G.net, G.jitter, G.topk, G.lam = CN.load(a.net), a.jitter, a.topk, a.lam
    RS.choose, RS.TICK = choose, tick
    X.Executor.backout, X.Scene.__init__ = backout, scene_init
    specs = [(a, e, s) for s in a.seeds for e in a.envs]
    specs.sort(key=lambda t: -{"env5": 5, "env2": 4, "env3": 3, "env1": 3, "env4": 2}.get(t[1], 1))   # long first
    print(f"== {a.mode} net {a.net}: {len(specs)} episodes, {a.j} at a time -> {a.out}", flush=True)
    res = []
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, specs):
            res.append(r)
            print(json.dumps(r), flush=True)
    good = [r for r in res if "error" not in r]
    ok = [r for r in good if r["ok"]]
    print(f"   all     success {len(ok)}/{len(good)}  makespan mean "
          f"{np.mean([r['makespan'] for r in ok]) if ok else float('nan'):6.1f} s  interaction mean "
          f"{np.mean([r['interaction'] for r in good]) if good else float('nan'):5.2f}", flush=True)
    for e in (a.envs if len(a.envs) <= 10 else []):
        rs = [r for r in good if r["env"] == e]
        if rs:
            ms = [r["makespan"] for r in rs if r["ok"]]
            print(f"   {e:<7} success {sum(r['ok'] for r in rs)}/{len(rs)}  makespan mean "
                  f"{np.mean(ms) if ms else float('nan'):6.1f} s  interaction mean "
                  f"{np.mean([r['interaction'] for r in rs]):5.2f}  (seed 0: "
                  + ", ".join(f"{r['makespan']} s {'ok' if r['ok'] else 'FAIL'}" for r in rs if r["seed"] == 0) + ")",
                  flush=True)
    (Path(a.out) / f"summary_{a.mode}.json").write_text(json.dumps(res, indent=1))
    if len(good) < len(res):
        print(f"   {len(res) - len(good)} job(s) failed with an exception (see summary_{a.mode}.json)", flush=True)


if __name__ == "__main__":
    main()
