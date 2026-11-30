"""Overview figure (RAL_draft.tex, Method): (a) offline learning from the teacher, (b) event-driven runtime loop.

The task facts Phi (red, dashed) are read by the teacher and, at runtime, by the legal action set and the scene graph
(reach edges, accessible, empty); in simulation from the generator, on the robot from a VLM + IK. The drawer
running example appears with its real numbers (26 grounded primitives, 14 legal joint steps, 10-step plan).

    ~/miniconda3/envs/dqn/bin/python figures/make_overview.py
    -> figures/overview.pdf (paper, full width) and figures/overview.png (preview)
"""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})
OUT = Path(__file__).resolve().parent

INK, MUTED = "#1F2328", "#57606A"
COL = {"gen": "#4E9A7A", "teacher": "#D98E2B", "label": "#6E7781", "gnn": "#8E5A9B", "scene": "#3B5B7A",
       "graph": "#4F7FB0", "legal": "#2E6F9E", "step": "#8E5A9B", "exec": "#3B5B7A", "phi": "#C0392B"}


def box(ax, x, y, w, h, key, title, lines, fs=6.4, title_fs=7.4, dashed=False, fill_alpha=0.10):
    c = COL[key]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=c, alpha=fill_alpha,
                                ec="none", zorder=1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="none", ec=c,
                                lw=0.9, ls=(0, (3, 2)) if dashed else "-", zorder=2))
    ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", fontsize=title_fs, color=c, fontweight="bold",
            zorder=3)
    ax.text(x + w / 2, y + h - 4.6, "\n".join(lines), ha="center", va="top", fontsize=fs, color=INK,
            linespacing=1.18, zorder=3)


def arrow(ax, p, q, col=INK, ls="-", lw=0.9, rad=0.0, label=None, lpos=0.5, loff=(0, 1.2), lcol=None, fs=6.0,
          ha="center"):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=lw, color=col, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=4, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    if label:
        x = p[0] + (q[0] - p[0]) * lpos + loff[0]
        y = p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(x, y, label, ha=ha, va="center", fontsize=fs, color=lcol or col, style="italic", zorder=5)


def panel(ax, y0, y1, label):
    ax.add_patch(FancyBboxPatch((0.4, y0), 99.2, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5", fc="#F6F8FA",
                                ec="#D0D7DE", lw=0.6, zorder=0))
    ax.text(1.6, y1 - 1.0, label, ha="left", va="top", fontsize=7.6, color=INK, fontweight="bold", zorder=3)


def main():
    fig = plt.figure(figsize=(7.16, 4.25))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(-1, 58.6)
    ax.axis("off")

    # ------------------------------------------------------------------ (a) offline
    panel(ax, 36.1, 58.1, "(a) Offline: learning from the teacher")
    ya, ha = 38.1, 12.0
    box(ax, 2.0, ya, 19, ha, "gen", "Task context generator",
        ["modules: items, heavy, carry,", "container$(j,\\kappa)$, stack,", "assembly, nested $\\to$ context",
         "$(\\mathcal{O},\\mathcal{R},\\mathcal{G},\\Phi,s_0,g)$"])
    box(ax, 26.5, ya, 20, ha, "teacher", "CP-SAT teacher",
        ["rules R1–R8 as Boolean", "constraints over joint steps;", "fewest joint steps, then actions",
         "(drawer task: 10-step plan)"])
    box(ax, 52.0, ya, 19, ha, "label", "Labels",
        ["state $s$ (lockstep and async)", "all optimal first steps $Y^*(s)$", "cost-to-go $c^*(s)$"])
    box(ax, 76.5, ya, 21.5, ha, "gnn", "Behaviour cloning",
        ["$-\\log\\sum_{y\\in Y^*}\\pi_\\theta(y\\,|\\,s)+\\lambda\\,(V_\\theta(s)-c^*(s)/20)^2$",
         "$\\to$ GNN policy $\\pi_\\theta$, value $V_\\theta$"], fs=6.0)
    ym = ya + ha / 2
    arrow(ax, (21.0, ym), (26.5, ym), label="context", loff=(0, 1.3))
    arrow(ax, (46.5, ym), (52.0, ym), label="plans", loff=(0, 1.3))
    arrow(ax, (71.0, ym), (76.5, ym), label="data", loff=(0, 1.3))
    arrow(ax, (87.2, ya + ha), (36.5, ya + ha), col=COL["gnn"], ls=(0, (3, 2)), rad=0.16,
          label="DAgger: roll out $\\pi_\\theta$ with asynchrony and perturbations; the teacher labels the new states",
          lpos=0.5, loff=(4.0, 5.4), fs=6.2)

    # ------------------------------------------------------------------ task facts
    fx, fy, fw, fh = 23.0, 25.3, 27.0, 9.6
    ax.add_patch(FancyBboxPatch((fx, fy), fw, fh, boxstyle="round,pad=0,rounding_size=1.2", fc=COL["phi"],
                                alpha=0.06, ec="none", zorder=1))
    ax.add_patch(FancyBboxPatch((fx, fy), fw, fh, boxstyle="round,pad=0,rounding_size=1.2", fc="none",
                                ec=COL["phi"], lw=0.9, ls=(0, (3, 2)), zorder=2))
    ax.text(fx + fw / 2, fy + fh - 1.2, "Task facts $\\Phi$, drawer task", ha="center", va="top",
            fontsize=7.0, color=COL["phi"], fontweight="bold", zorder=3)
    facts = [("gates(handle $\\to$ drawer interior)", "R1"),
             ("capacity(drawer interior) = 1", "R7"),
             ("reach(handle), reach(drawer): $R$ only", "pre")]
    for i, (fact, rule) in enumerate(facts):
        y = fy + fh - 4.4 - 1.75 * i
        ax.text(fx + 1.6, y, fact, ha="left", va="center", fontsize=6.1, color=INK, zorder=3)
        ax.text(fx + fw - 1.4, y, rule, ha="right", va="center", fontsize=6.1, color=COL["phi"],
                fontweight="bold", zorder=3)
    arrow(ax, (36.5, fy + fh), (36.5, ya), col=COL["phi"], ls=(0, (3, 2)))
    arrow(ax, (36.5, fy), (36.5, 22.4), col=COL["phi"], ls=(0, (3, 2)))
    ax.text(37.4, (fy + fh + ya) / 2, "training: from the generator", ha="left", va="center", fontsize=5.9,
            color=COL["phi"], style="italic")
    ax.text(37.4, (fy + 22.4) / 2 + 0.1, "deployment: from a VLM + IK (future)", ha="left", va="center",
            fontsize=5.9, color=COL["phi"], style="italic")
    ax.text(fx + fw + 1.5, fy + fh / 2 + 2.2, "runtime: read by the legal action set", ha="left", va="center",
            fontsize=6.2, color=COL["phi"], style="italic")
    ax.text(fx + fw + 1.5, fy + fh / 2 + 0.4, "and the scene graph (reach, accessible, empty)", ha="left",
            va="center", fontsize=6.2, color=COL["phi"], style="italic")
    ax.text(fx + fw + 1.5, fy + fh / 2 - 1.6, "R1–R8 are fixed rules; $\\Phi$ is what they read", ha="left",
            va="center", fontsize=5.8, color=MUTED, style="italic")

    # ------------------------------------------------------------------ (b) runtime
    panel(ax, -0.6, 24.6, "(b) Runtime: event-driven closed loop")
    box(ax, 2.0, 7.0, 12.5, 12.5, "scene", "Scene", ["MuJoCo or", "real robot"])
    box(ax, 18.0, 7.0, 13.5, 12.5, "scene", "State", ["contacts, poses", "$\\to$ at, hold, loc", "(future: VLM)"])
    box(ax, 35.0, 13.4, 23, 9.0, "legal", "Legal action set $\\mathcal{L}(s)$",
        ["(i) grounding  (ii) pruning by", "preconditions, R1–R8  (iii) joint steps"], fs=6.1)
    box(ax, 35.0, 3.2, 23, 8.0, "graph", "Scene graph $\\mathcal{G}(s)$",
        ["arms, objects, regions, grasp points;", "6 relations; accessible, empty"], fs=6.1)
    box(ax, 62.0, 3.2, 14.5, 19.2, "gnn", "GNN policy",
        ["relational encoder;", "scores every step", "in $\\mathcal{L}(s)$; value $V_\\theta$", "",
         "one arm busy: the", "free arm picks from", "$\\mathcal{L}_a(s')$ or waits"])
    box(ax, 80.0, 12.6, 18.0, 9.8, "step", "Next joint step",
        ["{grasp($L$, item),", "turn($R$, handle, open)}"], fs=6.1)
    box(ax, 80.0, 3.2, 18.0, 8.0, "exec", "Execution",
        ["primitives $\\to$ skill sets", "$\\sigma_1$–$\\sigma_8$ $\\to$ arms"], fs=6.1)
    arrow(ax, (14.5, 13.25), (18.0, 13.25))
    arrow(ax, (31.5, 14.5), (35.0, 17.9))
    arrow(ax, (31.5, 12.0), (35.0, 7.2))
    arrow(ax, (58.0, 17.9), (62.0, 15.2))
    arrow(ax, (58.0, 7.2), (62.0, 10.2))
    arrow(ax, (76.5, 17.5), (80.0, 17.5))
    arrow(ax, (89.0, 12.6), (89.0, 11.2))
    ax.text(46.5, 12.3, "drawer: 26 grounded $\\to$ 6 pass $\\to$ 14 joint steps", ha="center", va="center",
            fontsize=5.8, color=COL["legal"], style="italic", zorder=5)
    # event loop back to the scene, routed below the boxes
    ax.plot([89.0, 89.0, 8.25], [3.2, 1.1, 1.1], color=COL["exec"], lw=0.8, zorder=4)
    arrow(ax, (8.25, 1.1), (8.25, 7.0), col=COL["exec"], lw=0.8)
    ax.text(48.0, 1.1, "event: an arm becomes free or the scene changes", ha="center", va="center", fontsize=6.1,
            color=COL["exec"], style="italic", zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="#F6F8FA", ec="none"))
    arrow(ax, (87.2, ya), (69.25, 22.4), col=COL["gnn"], ls=(0, (1, 1.5)), label="trained $\\theta$",
          lpos=0.45, loff=(4.6, 0.4), fs=6.2)

    fig.savefig(OUT / "overview.pdf")
    fig.savefig(OUT / "overview.png", dpi=300)


if __name__ == "__main__":
    main()
