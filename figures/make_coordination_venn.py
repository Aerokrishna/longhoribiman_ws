"""Bimanual coordination taxonomy as a three-set Venn diagram (Fig. for RAL_draft.tex, Sec. II).

Sets: spatial coordination, temporal coordination, task/physical dependency. Every region is tied to the
coordination classes A-E of the paper and to an example built from the primitives of Table II.

    ~/miniconda3/envs/dqn/bin/python figures/make_coordination_venn.py
    -> figures/coordination_venn.pdf (vector, for the paper) and figures/coordination_venn.png (preview)
"""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

mpl.rcParams.update({
    "font.family": "STIXGeneral",          # Times-like, matches IEEEtran
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OUT = Path(__file__).resolve().parent
W, H = 3.45, 3.35                          # IEEE single column (inches)
R = 1.0

INK, MUTED, PRIM = "#1F2328", "#57606A", "#5A3E6B"
BADGE = {"A": "#8C959F", "B": "#4F7FB0", "C": "#D98E2B", "D": "#4E9A7A", "E": "#8E5A9B"}

# set: (centre, colour, title, title position)
SETS = [
    ((-0.56, 0.30), BADGE["B"], "Spatial\ncoordination", (-1.36, 1.40)),
    ((0.56, 0.30), BADGE["C"], "Temporal\ncoordination", (1.36, 1.40)),
    ((0.00, -0.64), BADGE["D"], "Task / physical\ndependency", (1.30, -1.62)),
]

# region: (x, y, classes, heading, example or None, primitives or None)
REGIONS = [
    (-1.02, 0.50, "B", "Shared workspace", "two items, one bin", "release ∥ release"),
    (1.02, 0.50, "C", "Simultaneous", "both arms move at once", "move ∥ move"),
    (0.00, 0.80, "BC", "Synchronous,\nshared space", None, "release ∥ release"),
    (0.00, 0.07, "E", "Coupled", "carry a tray", "carry, handover"),
    (-0.60, -0.26, "D", "Indirect\nhandover", None, "release → grasp"),
    (0.60, -0.26, "E", "Hold and\nact", None, "hold ∥ turn"),
    (0.00, -1.06, "D", "Enabling, in sequence", "push a box into reach", "push → grasp"),
]


def badge(ax, x, y, letters):
    """Small round class tags, centred on (x, y)."""
    step = 0.15
    x0 = x - step * (len(letters) - 1) / 2
    for i, c in enumerate(letters):
        ax.add_patch(Circle((x0 + i * step, y), 0.062, fc=BADGE[c], ec="white", lw=0.6, zorder=5))
        ax.text(x0 + i * step, y - 0.004, c, ha="center", va="center", fontsize=6.4, color="white",
                fontweight="bold", zorder=6)


def region(ax, x, y, cls, head, ex, prim):
    badge(ax, x, y + 0.20, cls)
    ax.text(x, y + 0.06, head, ha="center", va="top", fontsize=6.6, color=INK, fontweight="bold",
            linespacing=0.9, zorder=4)
    yy = y + 0.06 - 0.105 * (head.count("\n") + 1) - 0.015
    if ex:
        ax.text(x, yy, ex, ha="center", va="top", fontsize=6.2, color=MUTED, style="italic", zorder=4)
        yy -= 0.12
    if prim:
        ax.text(x, yy, prim, ha="center", va="top", fontsize=6.0, color=PRIM, zorder=4)


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.98, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")

    for c, col, title, tpos in SETS:
        ax.add_patch(Circle(c, R, fc=col, alpha=0.13, ec="none", zorder=1))
        ax.add_patch(Circle(c, R, fc="none", ec=col, lw=1.1, zorder=2))
        ax.text(*tpos, title, ha="center", va="center", fontsize=8, color=col, fontweight="bold",
                linespacing=0.95)

    for r in REGIONS:
        region(ax, *r)

    # class A lives outside every set
    bx, by = -1.29, -1.58
    ax.add_patch(FancyBboxPatch((bx - 0.44, by - 0.30), 0.88, 0.62, boxstyle="round,pad=0.0,rounding_size=0.06",
                                fc="white", ec=BADGE["A"], lw=0.7, ls=(0, (2, 1.5)), zorder=3))
    badge(ax, bx, by + 0.20, "A")
    ax.text(bx, by + 0.08, "Independent,\nasynchronous", ha="center", va="top", fontsize=6.6, color=INK,
            fontweight="bold", linespacing=0.9, zorder=4)
    ax.text(bx, by - 0.17, "each arm, its own item", ha="center", va="top", fontsize=5.8, color=MUTED,
            style="italic", zorder=4)

    fig.savefig(OUT / "coordination_venn.pdf")
    fig.savefig(OUT / "coordination_venn.png", dpi=300)


if __name__ == "__main__":
    main()
