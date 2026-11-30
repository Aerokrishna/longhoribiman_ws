"""Scene graph of the drawer task after two joint steps (RAL_draft.tex, Sec. III-C, same state as Table tab:legal).

Nodes and edges are exactly those of projects/minimal/graph.encode for tests/scenes.drawer() after the first two
steps of the teacher's plan (right arm holds the handle, left hand at the item). Code names -> paper names:
o1 -> item, cab -> cabinet, cab-in -> drawer, m1 -> m, mid -> h, handle:closed/open -> closed/open.

    ~/miniconda3/envs/dqn/bin/python figures/make_drawer_graph.py
    -> figures/drawer_scene_graph.pdf (paper) and .png (preview)
"""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, RegularPolygon, Circle  # noqa: E402

mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})
OUT = Path(__file__).resolve().parent

INK, MUTED = "#1F2328", "#57606A"
C = {"arm": "#3B5B7A", "object": "#D98E2B", "container": "#B5651D", "region": "#4F7FB0", "grasp": "#8E5A9B",
     "blocked": "#C0392B"}

# node: (x, y, type, label)
N = {
    "L": (-2.75, 0.05, "arm", "$L$"), "R": (2.75, 0.05, "arm", "$R$"),
    "item": (-1.75, 1.15, "object", "item"),
    "cab": (1.45, 2.15, "container", "cabinet"),
    "drawer": (0.35, 1.35, "region", "drawer"),
    "handle": (1.45, 1.05, "grasp", "handle"),
    "closed": (2.45, 1.75, "region", "closed"), "open": (2.55, 1.05, "region", "open"),
    "l1": (-2.15, -1.15, "region", "$l_1$"), "l2": (-1.3, -1.15, "region", "$l_2$"),
    "m": (-0.45, -1.15, "region", "$m$"), "h": (0.4, -1.15, "region", "$h$"),
    "r1": (1.25, -1.15, "region", "$r_1$"), "r2": (2.1, -1.15, "region", "$r_2$"),
}
E = {   # relation: edges (from graph.encode; inverse edges are implied)
    "reach": [("L", n) for n in ("l1", "l2", "m", "h")] +
             [("R", n) for n in ("m", "h", "r1", "r2", "drawer", "closed", "open", "handle")],
    "part": [(n, "cab") for n in ("drawer", "closed", "open", "handle")],
    "loc": [("item", "l1"), ("handle", "closed")],
    "at": [("L", "l1"), ("R", "handle")],
    "hold": [("R", "handle")],
    "goal": [("item", "drawer")],
}
STYLE = {   # colour, width, linestyle, arrow, curvature
    "reach": ("#C9CED6", 0.55, "-", "-", 0.0),
    "part": ("#8C959F", 0.8, (0, (2.5, 1.5)), "-", 0.0),
    "loc": (INK, 0.9, "-", "-|>", 0.0),
    "at": ("#2E86AB", 1.0, (0, (1, 1.2)), "-|>", 0.18),
    "hold": ("#D98E2B", 1.8, "-", "-|>", -0.18),
    "goal": ("#2E8B57", 1.1, (0, (4, 2)), "-|>", -0.28),
}
SIZE = {"arm": 0.21, "object": 0.2, "container": 0.22, "region": 0.2, "grasp": 0.2}


def node(ax, key):
    x, y, t, label = N[key]
    col = C[t]
    if t == "arm":
        ax.add_patch(FancyBboxPatch((x - 0.19, y - 0.19), 0.38, 0.38, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=col, ec="white", lw=0.8, zorder=5))
        ax.text(x, y, label, ha="center", va="center", color="white", fontsize=9, zorder=6)
        return
    if t in ("object", "container"):
        ax.add_patch(Circle((x, y), 0.17, fc=col, ec="white", lw=0.8, zorder=5))
        if t == "container":
            ax.add_patch(Circle((x, y), 0.215, fc="none", ec=col, lw=0.8, zorder=5))
    elif t == "grasp":
        ax.add_patch(RegularPolygon((x, y), 4, radius=0.2, fc=col, ec="white", lw=0.8, zorder=5))
    else:
        blocked = key == "drawer"
        ax.add_patch(FancyBboxPatch((x - 0.17, y - 0.12), 0.34, 0.24, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="white", ec=C["blocked"] if blocked else col, lw=1.3 if blocked else 1.0,
                                    zorder=5))
    dy = 0.3
    if t == "region" and y < 0:                       # table surfaces: label inside the box
        ax.text(x, y - 0.005, label, ha="center", va="center", fontsize=7.4, color=INK, zorder=6)
    elif key in ("closed", "open"):
        ax.text(x + 0.26, y, label, ha="left", va="center", fontsize=7.2, color=INK, zorder=6)
    elif key == "drawer":
        ax.text(x, y + 0.27, label, ha="center", va="bottom", fontsize=7.2, color=INK, zorder=6)
    elif key == "handle":
        ax.text(x - 0.05, y - 0.27, label, ha="center", va="top", fontsize=7.2, color=INK, zorder=6)
    else:
        ax.text(x, y + dy, label, ha="center", va="center", fontsize=7.6, color=INK, zorder=6)


def edge(ax, rel, a, b):
    col, lw, ls, arrow, rad = STYLE[rel]
    (xa, ya, ta, _), (xb, yb, tb, _) = N[a], N[b]
    p = FancyArrowPatch((xa, ya), (xb, yb), arrowstyle=arrow, mutation_scale=6, lw=lw, color=col, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=SIZE[ta] * 38, shrinkB=SIZE[tb] * 38,
                        zorder={"reach": 1, "part": 2}.get(rel, 3))
    ax.add_patch(p)


def main():
    fig = plt.figure(figsize=(3.45, 2.95))
    ax = fig.add_axes([0, 0.16, 1, 0.84])
    ax.set_xlim(-3.15, 3.25)
    ax.set_ylim(-1.55, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")
    for rel in ("reach", "part", "loc", "at", "hold", "goal"):
        for a, b in E[rel]:
            edge(ax, rel, a, b)
    for k in N:
        node(ax, k)
    # flags: the only region with accessible = 0, and the only full one
    ax.text(N["drawer"][0], N["drawer"][1] - 0.2, "accessible = 0", ha="center", va="top", fontsize=6.2,
            color=C["blocked"], style="italic", zorder=6)
    ax.text(N["l1"][0], N["l1"][1] - 0.18, "empty = 0", ha="center", va="top", fontsize=6.2, color=MUTED,
            style="italic", zorder=6)

    # legends: node types and relations
    lg = fig.add_axes([0, 0, 1, 0.17])
    lg.axis("off")
    nodes = [Line2D([], [], marker="s", ls="", ms=6, mfc=C["arm"], mec="white", label="arm"),
             Line2D([], [], marker="o", ls="", ms=6, mfc=C["object"], mec="white", label="object"),
             Line2D([], [], marker="o", ls="", ms=6, mfc=C["container"], mec=C["container"], label="container"),
             Line2D([], [], marker="s", ls="", ms=6, mfc="white", mec=C["region"], label="region"),
             Line2D([], [], marker="D", ls="", ms=5, mfc=C["grasp"], mec="white", label="grasp point")]
    rels = [Line2D([], [], color=STYLE[r][0], lw=max(STYLE[r][1], 0.9), ls=STYLE[r][2], label=r)
            for r in ("loc", "hold", "at", "reach", "part", "goal")]
    l1 = lg.legend(handles=nodes, loc="upper center", ncol=5, fontsize=6.6, frameon=False, handletextpad=0.2,
                   columnspacing=0.9, bbox_to_anchor=(0.5, 1.05))
    lg.add_artist(l1)
    lg.legend(handles=rels, loc="upper center", ncol=6, fontsize=6.6, frameon=False, handlelength=1.8,
              handletextpad=0.3, columnspacing=0.8, bbox_to_anchor=(0.5, 0.55))
    fig.savefig(OUT / "drawer_scene_graph.pdf")
    fig.savefig(OUT / "drawer_scene_graph.png", dpi=300)


if __name__ == "__main__":
    main()
