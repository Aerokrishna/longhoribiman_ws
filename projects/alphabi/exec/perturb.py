"""Perturbations injected between joint steps.

Spec "<when>:<kind>:<obj>[:<where>]". <when> is either a number of joint steps run, or a symbolic fact
"pred,arg,arg..." (the perturbation fires the first time the fact holds after a step):
    move    obj -> region `where`: the body is put there (an arm holding it lets go first)
    remove  obj leaves the table (put on the floor)
    drop    the arm holding obj opens its hand and obj falls wherever it is (physics decides where it lands)
    nudge   obj is shifted on the table by `where` = "dx,dy[,yaw_deg]" [m, m, deg] (an arm holding it lets go)
    block   arm `obj` can no longer reach region `where` (its `reachable` fact is dropped)
    shift   a container `obj` (a mocap or free body) slides by `where` = "dx,dy[,seconds]" [m, m, s] with the items in
            it; the runners then recompute which arms reach its openings (state.rereach)
    displace  (abstract simulator only) a random loose item moves to a random clear surface; obj is "*"

    2:move:basket:b-l                       after step 2 the basket stands at b-l
    3:move:x:xr                             after step 3 the bar is back at xr (dropped if held)
    0:block:right:bm                        from the start, the right arm cannot reach bm
    hand-at,right,mid:drop:h                the right arm reaches mid (with the bar, before the handover): drop it
    hand-at,right,handle-r:nudge:tray:0.03,-0.02,8    the hands are over the tray handles: shift and turn the tray
    in,y1,bin:shift:bin:0.04,-0.30           once y1 is in the bin, the bin slides to the right arm's side (env3)
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

OFF_TABLE = (0.1, 1.0, 0.05)        # on the floor beside the table [m]
KINDS = ("move", "remove", "block", "displace", "drop", "nudge", "shift")


@dataclass
class Perturbation:
    after: int | None
    kind: str
    obj: str
    where: str | None = None
    when: tuple | None = None        # fire the first time this fact holds (instead of after a step count)

    def __str__(self) -> str:
        first = ",".join(self.when) if self.when else self.after
        return ":".join(str(x) for x in (first, self.kind, self.obj, self.where) if x is not None)


def parse(spec: str) -> Perturbation:
    parts = spec.split(":")
    if len(parts) not in (3, 4) or parts[1] not in KINDS:
        raise ValueError(f"bad perturbation {spec!r}; expected <steps|pred,args>:<{'|'.join(KINDS)}>:<obj>[:<where>]")
    where = parts[3] if len(parts) == 4 else None
    if parts[0].lstrip("-").isdigit():
        return Perturbation(int(parts[0]), parts[1], parts[2], where)
    return Perturbation(None, parts[1], parts[2], where, tuple(parts[0].split(",")))


def due(p: Perturbation, executed: int, state) -> bool:
    """Should `p` fire now, after `executed` joint steps, in the symbolic state `state`?"""
    return p.after == executed if p.when is None else p.when in state


def teleport(robot, body: str, pos, quat=(1.0, 0.0, 0.0, 0.0)) -> None:
    """Put a free body at `pos` (orientation `quat`, at rest)."""
    j = robot.m.joint(body).id
    qa, va = robot.m.jnt_qposadr[j], robot.m.jnt_dofadr[j]
    robot.d.qpos[qa:qa + 3] = pos
    robot.d.qpos[qa + 3:qa + 7] = quat
    robot.d.qvel[va:va + 6] = 0.0
    mujoco.mj_forward(robot.m, robot.d)


def _nudge(robot, body: str, spec: str) -> None:
    vals = [float(v) for v in spec.split(",")]
    dx, dy, yaw = vals[0], vals[1], np.radians(vals[2] if len(vals) > 2 else 0.0)
    j = robot.m.joint(body).id
    qa = robot.m.jnt_qposadr[j]
    pos, q = robot.d.qpos[qa:qa + 3].copy(), robot.d.qpos[qa + 3:qa + 7].copy()
    dq = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    quat = np.empty(4)
    mujoco.mju_mulQuat(quat, dq, q)
    teleport(robot, body, pos + np.array([dx, dy, 0.0]), quat)


def _shift(robot, g, body: str, spec: str) -> None:
    """Slide `body` by (dx, dy) over `seconds` (default 1.5 s), kinematically, carrying the items that lie in it. The
    arms hold their poses meanwhile."""
    vals = [float(v) for v in spec.split(",")]
    delta, seconds = np.array([vals[0], vals[1], 0.0]), (vals[2] if len(vals) > 2 else 1.5)
    m, d = robot.m, robot.d
    mocap = m.body_mocapid[m.body(body).id]
    inside = [o for o in g.items if o != body and g.holds(("in", o, body))]
    adr = {o: (m.jnt_qposadr[m.joint(o).id], m.jnt_dofadr[m.joint(o).id]) for o in inside}
    if mocap < 0:                                     # a free body: move it through its joint like the items
        adr[body] = (m.jnt_qposadr[m.joint(body).id], m.jnt_dofadr[m.joint(body).id])
    p0 = {o: d.qpos[qa:qa + 3].copy() for o, (qa, _) in adr.items()}
    m0 = d.mocap_pos[mocap].copy() if mocap >= 0 else None
    n = max(int(round(seconds / robot.dt)), 1)
    for k in range(1, n + 1):
        f = k / n
        if mocap >= 0:
            d.mocap_pos[mocap] = m0 + f * delta
        for o, (qa, va) in adr.items():
            d.qpos[qa:qa + 3] = p0[o] + f * delta
            d.qvel[va:va + 6] = 0.0
        robot.step()
    print(f"  [shift] {body} moved by {np.round(delta[:2], 3).tolist()} m with {inside or 'nothing'} in it", flush=True)


def apply_sim(p: Perturbation, robot, g, run, open_skill) -> tuple[str, str] | None:
    """Apply `p` to the MuJoCo scene; returns an (arm, region) pair to block, if any."""
    from sim.skills import Wait     # the callers have put the workspace root on the path
    if p.kind == "block":
        return p.obj, p.where
    for arm in g.map["arms"]:
        if g.touching(arm, p.obj):
            run(robot, open_skill(arm))
            g.held.pop(arm, None)
    if p.kind == "drop":
        run(robot, Wait(1.5))         # let it fall and come to rest
        return None
    if p.kind == "shift":
        _shift(robot, g, p.obj, p.where)
        run(robot, Wait(0.3))
        return None
    if p.kind == "nudge":
        _nudge(robot, p.obj, p.where)
        run(robot, Wait(0.5))
        return None
    if p.kind == "move":
        pos = g.site(p.where) + np.array([0.0, 0.0, g.rest_z(p.obj) + 0.002])
    else:
        pos = np.array(OFF_TABLE)
    teleport(robot, p.obj, pos)
    return None
