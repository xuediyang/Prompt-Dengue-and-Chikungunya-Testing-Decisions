"""Render the English nested cross-validation schematic for v18."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "Figures_v18"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})
fig = plt.figure(figsize=(6.25, 5.25))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 450), ylim=(378, 0))
ax.axis("off")
ink, gray = "#203038", "#51616B"
green, blue, amber = "#DCECE4", "#DFE8F8", "#F8E6B8"
edge, neutral = "#C7D2D8", "#F1F4F6"


def box(x, y, w, h, fill="white", border="none"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=4",
        facecolor=fill, edgecolor=border, linewidth=.7,
    ))


def label(x, y, value, size=8, bold=False, color=ink, align="center"):
    ax.text(x, y, value, ha=align, va="center", color=color, fontsize=size,
            weight="bold" if bold else "normal", linespacing=1.3)


def arrow(x1, y1, x2, y2, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                mutation_scale=8, shrinkA=0, shrinkB=0,
                                linewidth=.85, color=gray))


label(225, 15, "Outer loop: five-fold patient-grouped cross-validation", 10.5, True)
for j in range(5):
    x = 10 + j * 87
    box(x, 32, 82, 37, green if j < 4 else amber)
    label(x + 41, 44, f"Fold {j + 1}", 9, True)
    label(x + 41, 58, "Development" if j < 4 else "Held-out test", 7.5, color=gray)
ax.plot([11, 352], [75, 75], lw=.65, color=edge)
arrow(181, 75, 181, 93)
arrow(399, 76, 399, 93)

box(10, 96, 341, 148, border=edge)
label(181, 109, "Inner loop: three-fold cross-validation", 9.3, True)
for i in range(3):
    for j in range(3):
        x, y = 17 + j * 110, 122 + i * 19
        box(x, y, 106, 16, blue if i == j else green)
        label(x + 53, y + 8, "Validation" if i == j else "Training", 7.4)
ax.plot([18, 343], [182, 182], lw=.65, color=edge)
label(181, 194, "Pool inner out-of-fold predictions", 8, True)
label(181, 213, "Select transfer hyperparameters and the alert threshold", 7.8)
label(181, 229, "Target at least 90% case capture, then minimize alerts", 7.7, color=gray)

box(359, 96, 80, 68, amber)
label(399, 130, "Not used for\nmodel fitting or\nparameter and\nthreshold selection", 7.2)
arrow(399, 170, 399, 291)
arrow(181, 247, 181, 257)
box(10, 259, 341, 25, border=edge)
label(181, 271.5, "Refit on the outer development set with selected settings", 7.9, True)
arrow(181, 286, 181, 293)
box(10, 295, 429, 24, border=edge)
label(224.5, 307, "Evaluate on the held-out outer fold using the selected threshold", 8, True)
arrow(224, 321, 224, 330)
box(10, 332, 429, 25, neutral)
label(224.5, 344.5, "Rotate the test fold and pool all five sets of held-out predictions", 7.9, True)
label(10, 369, "Fold 5 is shown as the held-out test fold in this example.", 7.2, color=gray, align="left")

OUT.mkdir(exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"Fig4.{ext}", dpi=450, facecolor="white")
