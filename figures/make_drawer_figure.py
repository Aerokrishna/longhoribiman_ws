"""Drawer running example, two panels for the paper: (a) the MuJoCo scene after two joint steps with its
nodes labelled, (b) the scene graph of the same state (make_drawer_graph.py). Same node colours and shapes in both.

(a) is figures/drawer_two_steps.png (projects/minimal/exec/snapshot_drawer.py: azimuth 40, elevation -48, distance
1.8, lookat (0.55, 0.08, 1.0), 1600 x 1200). The labels sit at the scene's sites / bodies (env5_drawer_example),
projected with the same MuJoCo camera (the mean of its two stereo eyes, as the mono render).
Scene names -> paper names: strawberry -> item, drawer_unit -> cabinet, drawer-in -> drawer, drawer-h -> handle,
m1 -> m, mid -> h.

    ~/.venvs/armos_ws/bin/python figures/make_drawer_figure.py          -> figures/drawer_scene.pdf / .png
    ~/.venvs/armos_ws/bin/python figures/make_drawer_figure.py --wide   -> figures/drawer_scene_wide.pdf / .png
    (default: stacked for one column; --wide: side by side for figure*)
"""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, RegularPolygon  # noqa: E402

import make_drawer_graph as G  # noqa: E402

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SCENE = ROOT / "sim" / "envs" / "ycb_benchmark" / "env5_drawer_example.xml"
SHOT = OUT / "drawer_two_steps.png"
CAM = dict(lookat=(0.55, 0.08, 1.0), azimuth=40.0, elevation=-48.0, distance=1.8)
CROP = (170, 110, 1490, 1030)            # x0, y0, x1, y1 of the snapshot [px]


def projector(W: int, H: int):
    """World point -> pixel of the snapshot camera."""
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("init").id)
    mujoco.mj_forward(m, d)
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.azimuth, cam.elevation, cam.distance = CAM["lookat"], CAM["azimuth"], CAM["elevation"], CAM["distance"]
    with mujoco.Renderer(m, H, W) as r:
        r.update_scene(d, camera=cam)
        c0, c1 = r.scene.camera[0], r.scene.camera[1]
        pos = (np.array(c0.pos) + np.array(c1.pos)) / 2           # the mono render uses the mean of both eyes
        fwd, up = np.array(c0.forward), np.array(c0.up)
        near, top, bot, ctr = c0.frustum_near, c0.frustum_top, c0.frustum_bottom, c0.frustum_center
    right = np.cross(fwd, up)
    hw = (top - bot) * W / H / 2

    def px(p):
        v = np.asarray(p, float) - pos
        x, y, z = v @ right, v @ up, v @ fwd
        return (x * near / z - (ctr - hw)) / (2 * hw) * W, (top - y * near / z) / (top - bot) * H
    return px, d


def marker(ax, x, y, kind, label=None, s=1.0, blocked=False):
    """A node marker in the style of the scene graph, in pixel coordinates."""
    col = G.C[kind]
    if kind == "arm":
        w = 44 * s
        ax.add_patch(FancyBboxPatch((x - w / 2, y - w / 2), w, w, boxstyle="round,pad=0,rounding_size=6",
                                    fc=col, ec="white", lw=0.9, zorder=6))
        ax.text(x, y + 1, label, ha="center", va="center", color="white", fontsize=8.5, zorder=7)
    elif kind in ("object", "container"):
        ax.add_patch(Circle((x, y), 15 * s, fc=col, ec="white", lw=0.9, zorder=6))
        if kind == "container":
            ax.add_patch(Circle((x, y), 20 * s, fc="none", ec=col, lw=0.9, zorder=6))
    elif kind == "grasp":
        ax.add_patch(RegularPolygon((x, y), 4, radius=19 * s, fc=col, ec="white", lw=0.9, zorder=6))
    else:
        ax.add_patch(FancyBboxPatch((x - 16 * s, y - 11 * s), 32 * s, 22 * s, boxstyle="round,pad=0,rounding_size=5",
                                    fc="white" if s < 1.5 else "none", ec=G.C["blocked"] if blocked else col,
                                    lw=1.3, zorder=6))


def tag(ax, xy, text, dxy, ha="left", va="center", icon=None, size=7.4):
    """Label `text` at xy + dxy [px] with a thin leader line to xy; icon: (kind, label) of a node marker drawn
    before the text (left of it for ha="left", right of it for ha="right")."""
    x, y = xy
    tx, ty = x + dxy[0], y + dxy[1]
    ax.plot([x, tx], [y, ty], color=G.INK, lw=0.6, zorder=5, solid_capstyle="round")
    if icon is not None:
        sgn = 1 if ha == "left" else -1
        marker(ax, tx + sgn * 8, ty, icon[0], icon[1], s=1.0)
        tx += sgn * 38
    if text:
        ax.text(tx, ty, text, ha=ha, va=va, fontsize=size, color=G.INK, zorder=7,
                bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.25", fc="white", ec="none", alpha=0.88))


def panel_scene(ax):
    img = imageio.imread(SHOT)
    H, W = img.shape[:2]
    px, d = projector(W, H)
    x0, y0, x1, y1 = CROP
    ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0), interpolation="lanczos")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis("off")
    P = {n: px(d.site(s).xpos) for n, s in (("l1", "l1"), ("l2", "l2"), ("m", "m1"), ("h", "mid"), ("r1", "r1"),
                                            ("r2", "r2"), ("drawer", "drawer-in"), ("handle", "drawer-h"))}
    P["item"] = px(d.body("strawberry").xpos + [0.0, 0.0, 0.01])
    P["cabinet"] = px([0.78, 0.04, 1.452])                         # on the cabinet's top, near its front
    P["L"] = px(d.body("strawberry").xpos + [0.0, 0.0, 0.3])        # the left wrist, above the item at l1
    P["R"] = px([0.49, -0.03, 1.2])                                 # the right wrist, its hand on the handle
    # regions on the table and the handover point: a marker where the region is (l1: around the item standing on it)
    marker(ax, *P["l1"], "region", s=2.0)
    tag(ax, (P["l1"][0] - 30, P["l1"][1] + 14), "$l_1$", (-40, 34), ha="right")
    for n, lab, dxy, ha in (("l2", "$l_2$", (-50, -36), "right"), ("m", "$m$", (-62, 34), "right"),
                            ("h", "$h$", (-58, -34), "right"), ("r1", "$r_1$", (48, -26), "left"),
                            ("r2", "$r_2$", (48, 24), "left")):
        marker(ax, *P[n], "region")
        tag(ax, P[n], lab, dxy, ha=ha)
    marker(ax, *P["drawer"], "region", blocked=True)
    tag(ax, P["drawer"], "drawer (closed)", (60, 115), ha="left")
    tag(ax, P["handle"], "handle", (215, 5), ha="left", icon=("grasp", None))
    tag(ax, P["item"], "item", (85, -60), ha="left", icon=("object", None))
    tag(ax, P["cabinet"], "cabinet", (190, -40), ha="left", icon=("container", None))
    tag(ax, P["L"], "", (-120, -10), ha="right", icon=("arm", "$L$"))
    tag(ax, P["R"], "", (-150, 95), ha="right", icon=("arm", "$R$"))


def panel_graph(ax):
    ax.set_xlim(-3.15, 3.25)
    ax.set_ylim(-1.55, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")
    for rel in ("reach", "part", "loc", "at", "hold", "goal"):
        for a, b in G.E[rel]:
            G.edge(ax, rel, a, b)
    for k in G.N:
        G.node(ax, k)
    ax.text(G.N["drawer"][0], G.N["drawer"][1] - 0.2, "accessible = 0", ha="center", va="top", fontsize=6.2,
            color=G.C["blocked"], style="italic", zorder=6)
    ax.text(G.N["l1"][0], G.N["l1"][1] - 0.18, "empty = 0", ha="center", va="top", fontsize=6.2, color=G.MUTED,
            style="italic", zorder=6)


def legend_handles():
    nodes = [Line2D([], [], marker="s", ls="", ms=6, mfc=G.C["arm"], mec="white", label="arm"),
             Line2D([], [], marker="o", ls="", ms=6, mfc=G.C["object"], mec="white", label="object"),
             Line2D([], [], marker="o", ls="", ms=6, mfc=G.C["container"], mec=G.C["container"], label="container"),
             Line2D([], [], marker="s", ls="", ms=6, mfc="white", mec=G.C["region"], label="region"),
             Line2D([], [], marker="D", ls="", ms=5, mfc=G.C["grasp"], mec="white", label="grasp point")]
    rels = [Line2D([], [], color=G.STYLE[r][0], lw=max(G.STYLE[r][1], 0.9), ls=G.STYLE[r][2], label=r)
            for r in ("loc", "hold", "at", "reach", "part", "goal")]
    return nodes, rels


def panel_labels(*axes):
    for ax, lab in zip(axes, ("(a)", "(b)")):
        ax.text(0.012, 0.985, lab, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=G.INK, zorder=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))


def tall():
    """One column (figure): the scene above, the graph below, the legend in two rows."""
    W, h_img, h_graph, h_leg = 3.45, 3.45 * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0]), 2.2, 0.36
    H = h_img + h_graph + h_leg + 0.04
    fig = plt.figure(figsize=(W, H))
    a = fig.add_axes([0, (h_graph + h_leg + 0.04) / H, 1, h_img / H])
    b = fig.add_axes([0, h_leg / H, 1, h_graph / H])
    panel_scene(a)
    panel_graph(b)
    panel_labels(a, b)
    lg = fig.add_axes([0, 0, 1, h_leg / H])
    lg.axis("off")
    nodes, rels = legend_handles()
    l1 = lg.legend(handles=nodes, loc="upper center", ncol=5, fontsize=6.6, frameon=False, handletextpad=0.2,
                   columnspacing=0.9, bbox_to_anchor=(0.5, 1.02))
    lg.add_artist(l1)
    lg.legend(handles=rels, loc="upper center", ncol=6, fontsize=6.6, frameon=False, handlelength=1.8,
              handletextpad=0.3, columnspacing=0.8, bbox_to_anchor=(0.5, 0.52))
    return fig


def wide():
    """Two columns (figure*): the scene left, the graph right, the legend in one row."""
    fig = plt.figure(figsize=(7.16, 2.78))
    a = fig.add_axes([0.0, 0.135, 0.485, 0.865])
    b = fig.add_axes([0.495, 0.135, 0.505, 0.865])
    panel_scene(a)
    panel_graph(b)
    panel_labels(a, b)
    lg = fig.add_axes([0, 0, 1, 0.13])
    lg.axis("off")
    nodes, rels = legend_handles()
    lg.legend(handles=nodes + rels, loc="center", ncol=11, fontsize=6.8, frameon=False, handletextpad=0.25,
              columnspacing=0.85, handlelength=1.6, bbox_to_anchor=(0.5, 0.5))
    return fig


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wide", action="store_true", help="side by side for figure* (default: stacked, one column)")
    args = ap.parse_args()
    fig, name = (wide(), "drawer_scene_wide") if args.wide else (tall(), "drawer_scene")
    fig.savefig(OUT / f"{name}.pdf", dpi=400)
    fig.savefig(OUT / f"{name}.png", dpi=300)


if __name__ == "__main__":
    main()
