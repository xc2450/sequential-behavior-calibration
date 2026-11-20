"""Figure 1 (study design) as a 300-dpi, 180-mm-wide TIFF/PNG for submission.

Same content as the diagram in the manuscript document. Usage: .venv/bin/python paper/make_figure1.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"
ACCENT, EDGE, INK, QUIET = "#2a78d6", "#8a8883", "#0b0b0b", "#52514e"

W, H = 156, 72                      # box size in layout units (760 x 330 canvas, as in the document)
cols = {"c1": 104, "c2": 288, "c3": 472, "c4": 656}
yA, yB = 110, 250
boxes = {
    ("c1", yA): ("Human dialogues", "train + validation", "conversations", False),
    ("c2", yA): ("State sampler", "P(next state | prev", "state, strategy, …)", True),
    ("c3", yA): ("LLM generator", "history + persona", "+ sampled state", False),
    ("c4", yA): ("Simulated turn", "one user reply", "per sample", False),
    ("c1", yB): ("Test prefix", "held-out conversation,", "turns before the target", False),
    ("c3", yB): ("Fidelity D", "JSD per (state,", "strategy) cell", False),
    ("c4", yB): ("Three-LLM vote", "reads the realized", "state of the text", False),
}

fig = plt.figure(figsize=(180 / 25.4, 180 / 25.4 * 330 / 760))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 760)
ax.set_ylim(330, 0)
ax.axis("off")

for (c, y), (name, l1, l2, main) in boxes.items():
    x = cols[c]
    ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0,rounding_size=8",
                                fc=ACCENT if main else "white", alpha=1, ec=ACCENT if main else EDGE,
                                lw=2.4 if main else 2, zorder=2))
    if main:  # light tint over the accent fill
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0,rounding_size=8",
                                    fc="white", alpha=0.86, ec="none", zorder=2.1))
    ax.text(x, y - H / 2 + 22, name, ha="center", va="center", fontsize=8.5, weight="bold", color=INK, zorder=3)
    ax.text(x, y - H / 2 + 42, l1, ha="center", va="center", fontsize=8, color=INK if main else QUIET, zorder=3)
    ax.text(x, y - H / 2 + 57, l2, ha="center", va="center", fontsize=8, color=INK if main else QUIET, zorder=3)


def arrow(points):
    xs, ys = zip(*points)
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color=EDGE, lw=2, zorder=1, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=12, color=EDGE, lw=2,
                                 shrinkA=0, shrinkB=0, zorder=1))


c1, c2, c3, c4 = cols["c1"], cols["c2"], cols["c3"], cols["c4"]
arrow([(c1 + W / 2, yA), (c2 - W / 2, yA)])
arrow([(c2 + W / 2, yA), (c3 - W / 2, yA)])
arrow([(c3 + W / 2, yA), (c4 - W / 2, yA)])
arrow([(c4, yA + H / 2), (c4, yB - H / 2)])
arrow([(c4 - W / 2, yB), (c3 + W / 2, yB)])
arrow([(c1 + W / 2, yB), (c3 - W / 2, yB)])
arrow([(c1 + 46, yB - H / 2), (c1 + 46, 196), (c2 - 8, 196), (c2 - 8, yA + H / 2)])
arrow([(c2 - 8, 196), (c3 - 8, 196), (c3 - 8, yA + H / 2)])

ax.text(c2 + 4, 188, "prev state, strategy, history", fontsize=8, color=QUIET)
ax.text((c1 + c3) / 2, yB - 8, "human next state", fontsize=8, color=QUIET, ha="center")
ax.text(26, 304, "M1 (generic) and M2 (persona) skip the sampler: the LLM chooses the state itself.",
        fontsize=8, color=QUIET)
ax.text(26, 322, "M6 scores the sampler without any text.", fontsize=8, color=QUIET)
ax.text(26, 32, "A fitted state model chooses the behavior; the LLM only writes it", fontsize=9.5,
        weight="bold", color=INK)

from PIL import Image
fig.savefig(OUT / "fig1_design.png", dpi=300)
im = Image.open(OUT / "fig1_design.png").convert("RGB")
im.save(OUT / "fig1_design.png", dpi=(300, 300))
im.save(OUT / "fig1_design.tif", dpi=(300, 300), compression="tiff_lzw")
print("saved", OUT / "fig1_design.tif")
