"""Restore the detailed v16 figure designs using the v18 cohort counts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from docx import Document
from docx.shared import Inches

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Figures_v18"
BLUE, TEAL, INK, GRAY = "#27618C", "#087D71", "#152739", "#526576"
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none",
})

CAPTIONS = {
    1: "Fig. 1 | Study workflow across hospital and primary-care settings. "
       "a, Hospital model development and temporal evaluation. b, Futian "
       "primary-care model development and patient-grouped evaluation. The "
       "dashed arrow indicates transfer of hospital model information or data. "
       "Both evaluations were retrospective; no live alerts were evaluated.",
    2: "Fig. 2 | Hospital cohort construction and temporal case capture. "
       "a, Encounter and linked-case counts through data cleaning, eligibility "
       "review and both screening gates. b, Linked cases in the complete "
       "temporal research cohort, in scoring candidates and alerted at the "
       "selected operating point. Counts refer to encounters, not unique patients.",
}


def canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fill, edge):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor=fill, edgecolor=edge, linewidth=0.75,
    ))


def arrow(ax, start, end, color, style="-"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=9, color=color,
        lw=0.9, linestyle=style, shrinkA=0, shrinkB=0,
    ))


def save(fig, number):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"Fig{number}.{ext}", dpi=450, facecolor="white")
    plt.close(fig)


def workflow():
    fig, ax = canvas(7.15, 7.6)
    titles = ("Source records", "Data cleaning and eligibility", "Text and two screening gates",
              "Features and model development", "Validation and alert evaluation")
    hospital = (
        "Dengue (2024–2025) and chikungunya (2025)\n"
        "notifications linked to the 58-code hospital roster\n"
        "Comparisons: same hospital, department and day",
        "Require usable chief complaint or symptom text\n"
        "Clean case and comparison labels; remove duplicates\n"
        "Exclude visits outside the prediagnostic use case",
        "Merge text, mask outcome terms and resolve negation\n"
        "Gate 1: retain relevant symptoms or exposure patterns\n"
        "Gate 2: exclude clearly unrelated visits\n"
        "51,688 scoring candidates, including 1,791 linked cases",
        "Combine character TF–IDF and structured features\n"
        "Compare logistic regression, LightGBM and XGBoost",
        "Select logistic regression using temporal evaluation\n"
        "Check four additional split designs\n"
        "327/365 eligible temporal cases triggered alerts",
    )
    primary = (
        "All 2025 outpatient encounters in Futian primary care\n"
        "Link visits to dengue or chikungunya notifications\n"
        "4,580,466 raw encounters, including 80 linked cases",
        "Require usable chief complaint or symptom text\n"
        "Exclude two linked visits not eligible for early screening\n"
        "4,513,018 eligible encounters, including 78 linked cases",
        "Apply equivalent text preparation and two gates\n"
        "Gate 1: retain relevant symptoms or exposure patterns\n"
        "Gate 2: exclude clearly unrelated visits\n"
        "687,661 scoring candidates, including 77 linked cases",
        "Compare direct hospital use, threshold and local fits\n"
        "Evaluate transfer methods and transfer–local fusion",
        "Five outer patient-group folds; three inner folds\n"
        "Compare year-round and targeted alert policies\n"
        "July–November targeted blend: 72/78 cases flagged",
    )
    bands = ((0.799, 0.12), (0.663, 0.12), (0.503, 0.144),
             (0.385, 0.102), (0.248, 0.121))
    for x, color, pale, heading, content in (
        (0.023, BLUE, "#F2F7FB", "a  Hospital outpatient care", hospital),
        (0.525, TEAL, "#F1F8F6", "b  Primary care in Futian", primary),
    ):
        box(ax, x, 0.939, 0.452, 0.045, color, color)
        ax.text(x + 0.013, 0.961, heading, color="white", weight="bold", va="center", size=11)
        top = 0.938
        for title, lines, (y, h) in zip(titles, content, bands):
            arrow(ax, (x + 0.226, top), (x + 0.226, y + h + 0.003), color)
            box(ax, x, y, 0.452, h, pale, color)
            ax.text(x + 0.013, y + h - 0.012, title, va="top", weight="bold", color=color, size=9.5)
            ax.text(x + 0.013, y + h - 0.042, lines, va="top", size=8.3, linespacing=1.25)
            top = y - 0.003
    arrow(ax, (0.480, 0.436), (0.520, 0.436), GRAY, "--")
    box(ax, 0.023, 0.133, 0.954, 0.092, "#F5F7F9", "#A6B2BC")
    ax.text(0.036, 0.199, "c  Compare simulated testing strategies", weight="bold", size=10, va="center")
    ax.text(0.036, 0.176,
            "Assess case capture, simulated alert burden and reported-case positive predictive value.\n"
            "Symptom-rule benchmarks: fever-only, Daumas and Rio.", size=8.6, va="top")
    box(ax, 0.023, 0.045, 0.954, 0.064, "#FFF7EF", "#D4A675")
    ax.text(0.036, 0.094, "Retrospective evaluation only", weight="bold", size=9.4, va="top")
    ax.text(0.036, 0.070, "No live alerts, response times or clinical outcomes were evaluated.", size=8.6, va="top")
    save(fig, 1)


def cohort():
    fig, ax = canvas(7.15, 3.26)
    ax.text(0.024, 0.94, "a  Hospital development cohort", weight="bold", size=10.5)
    ax.text(0.615, 0.94, "b  Temporal cohort case capture", weight="bold", size=10.5)
    ax.plot([0.589, 0.589], [0.10, 0.94], color="#D7E0E7", lw=0.7)
    for x, t, align in ((0.032, "Stage", "left"), (0.443, "Encounters", "right"),
                        (0.561, "Linked cases", "right")):
        ax.text(x, 0.826, t, ha=align, weight="bold", size=8.4)
    stages = (
        ("Records from the 58-code roster", 258890, 2408),
        ("Usable complaint or symptom text", 172790, 1888),
        ("Label cleanup and deduplication", 172743, 1888),
        ("Eligible for prediagnostic screening", 172741, 1887),
        ("Gate 1: symptoms and exposure", 51689, 1791),
        ("Gate 2: final scoring candidates", 51688, 1791),
    )
    for i, (stage, count, cases) in enumerate(stages):
        y = 0.752 - i * 0.103
        ax.axhspan(y - 0.042, y + 0.042, xmin=0.024, xmax=0.571,
                  color="#E5EEF6" if i == 5 else "#F3F6F8" if i % 2 == 0 else "white")
        for x, label, align in ((0.032, stage, "left"), (0.443, f"{count:,}", "right"),
                                (0.561, f"{cases:,}", "right")):
            ax.text(x, y, label, ha=align, va="center", size=8.45,
                    weight="bold" if i == 5 else "normal")
    ax.text(0.032, 0.115, "Counts are encounters, not unique patients.", color=GRAY, size=8)
    for y, n, label, color in (
        (0.759, 365, "Eligible linked cases", BLUE),
        (0.510, 344, "Passed both screening gates", BLUE),
        (0.261, 327, "Triggered a simulated alert", TEAL),
    ):
        ax.text(0.615, y, str(n), size=23, weight="bold", color=color, va="center")
        ax.text(0.734, y, label, size=9, va="center")
    for y, label in ((0.635, "21 did not enter scoring"), (0.385, "17 did not trigger an alert")):
        arrow(ax, (0.656, y + 0.035), (0.656, y - 0.035), "#91A4B4")
        ax.text(0.734, y, label, size=8, color=GRAY, va="center")
    ax.text(0.615, 0.115, "89.6% end to end  |  95.1% among candidates", weight="bold", size=8.45)
    save(fig, 2)


def update_manuscript():
    docx_path = ROOT / "Manuscript_v18.docx"
    md_path = ROOT / "Manuscript_v18.md"
    doc = Document(docx_path)
    md = md_path.read_text()
    for number, caption in CAPTIONS.items():
        prefix = f"Fig. {number} |"
        indices = [i for i, p in enumerate(doc.paragraphs)
                   if p.style.name == "Image Caption" and p.text.startswith(prefix)]
        assert len(indices) == 1, (prefix, indices)
        i = indices[0]
        picture, legend = doc.paragraphs[i - 1:i + 1]
        assert picture._p.xpath(".//w:drawing"), f"Missing drawing for {prefix}"
        picture.clear()
        picture.add_run().add_picture(str(OUT / f"Fig{number}.png"), width=Inches(6.25))
        assert len(legend.runs) == 1, (prefix, len(legend.runs))
        legend.runs[0].text = caption
        regex = rf"^!\[Fig\. {number} \|[^\n]+$"
        md, n = re.subn(regex, f"![{caption}](Figures_v18/Fig{number}.png){{width=6.25in}}",
                        md, flags=re.MULTILINE)
        assert n == 1, (prefix, n)
    with TemporaryDirectory(dir=ROOT) as tmp:
        tmp_docx, tmp_md = Path(tmp) / docx_path.name, Path(tmp) / md_path.name
        doc.save(tmp_docx)
        tmp_md.write_text(md)
        os.replace(tmp_docx, docx_path)
        os.replace(tmp_md, md_path)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    workflow()
    cohort()
    update_manuscript()
