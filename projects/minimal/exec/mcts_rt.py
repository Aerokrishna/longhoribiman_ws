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
TICK_EVERY = 10        # proximity sampled every 10 control ticks
WAIT_S = 1800.0        # [s wall] a child that does not report within this is taken as failed

G = types.SimpleNamespace(robot=None, sc=None, running={}, inter=0.0, k=0, mode="node", conn=None, addr=None,
                          t_mark=0.0, i_mark=0.0, net=None, rec=None, jitter=0.0, seed=0, topk=6, horizon=None)


# ------------------------------------------------------------------------------------------------ hooks in the sim
def tick(robot, sc, running):
    G.robot, G.sc, G.running = robot, sc, running
    G.k += 1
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
        self.child: dict[int, Node] = {}
        self.v, self.ex, self.cands = rep.get("v"), rep.get("ex"), rep.get("cands", [])
        self.leaf = None                                # the leaf estimate of the remaining cost, once evaluated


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
        return c

    def evaluate(self, c: Node) -> float:
        if c.leaf is not None:
            return c.leaf
        if c.terminal:
            c.leaf = 0.0 if c.ok else FAIL_PEN
        elif self.a.leaf in ("rollout", "mixed"):       # to the end, or `horizon` decisions + the value head
            c.conn.send(("rollout", None if self.a.leaf == "rollout" else self.a.horizon))
            rep, conn = self.recv()
            self.rollouts += 1
            if conn is not None:
                conn.close()
            if rep["kind"] == "rollout":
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
                    else:
                        if a.noise > 0:
                            root.P = (1 - a.noise) * root.P + a.noise * rng.dirichlet([0.3] * root.n)
                        for _ in range(a.sims):
                            self.simulate(root)
                        pi = root.N / root.N.sum()
                        i = int(np.argmax(root.N))
                    policy_ex.append({**root.ex, "pi": pi.astype(np.float32), "t": root.t, "I": root.I})
                    decisions.append({"t": round(root.t, 2), "cands": root.cands, "pi": np.round(pi, 3).tolist(),
                                      "Q": np.round(root.W / np.maximum(root.N, 1), 2).tolist(), "chosen": i})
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
    try:
        return Job(a, env, seed).run()
    except Exception:                                   # noqa: BLE001
        return {"env": env, "seed": seed, "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("sweep", "search", "eval"), required=True)
    ap.add_argument("--net", default="m3d4", help="CoordNet checkpoint, or a run under out/ (m3d4: the plain GNN)")
    ap.add_argument("--envs", nargs="+", default=["env2", "env4", "env5", "env6", "drawer"],
                    help="scenes: env1 .. env6, drawer, gen/<name> (generated), or @file (one name per line)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--jitter", type=float, default=0.03, help="[m] scene randomisation for seeds > 0")
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--sims", type=int, default=32)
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
    a = ap.parse_args()
    a.leaf = a.leaf or ("rollout" if a.mode == "sweep" else "mixed")
    if len(a.envs) == 1 and a.envs[0].startswith("@"):
        a.envs = [ln.strip() for ln in Path(a.envs[0][1:]).read_text().splitlines() if ln.strip()]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    G.net, G.jitter, G.topk = CN.load(a.net), a.jitter, a.topk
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
