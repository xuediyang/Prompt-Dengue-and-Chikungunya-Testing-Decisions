"""Draw the five focal strategies in the v21 manuscript."""
from csv import DictReader
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
RESULTS=OUT.parent/"09_fusion_and_sensitivity_analyses"/"结果汇总"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
    "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.labelcolor": "#193749",
})
navy, teal = "#25465F", "#007E78"

with (RESULTS / "所有方案表现.csv").open(encoding="utf-8-sig") as f:
    points = {row["方法"]: row for row in DictReader(f)}
with (RESULTS / "所有配对比较_Holm校正.csv").open(encoding="utf-8-sig") as f:
    pairs = {row["comparator"]: row for row in DictReader(f)
             if row["strategy"] == "迁移LR与本地XGBoost融合"
             and row["metric"] == "ppv_difference_pp"}

import pandas as pd
ablation=RESULTS.parents[1]/'10_temporal_sensitivity'
ci=pd.read_csv(ablation/'02_CI_vs_blend0.csv').set_index('metric').loc['PPV_pp']
pairs['zero']=dict(difference=ci.estimate,ci_low=ci.low,ci_high=ci.high)
f=pd.read_csv(ablation/'02_folds.csv')
z=f[f.method=='blend0']
points['zero']={'病例数':78,'捕获数':z.capture.sum(),'每千原始就诊提醒':1000*z.alerts.sum()/4580466}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.15), layout="constrained",
                           gridspec_kw={"width_ratios": [1.2, 1]})
for key, label, color, offset, align in (
    ("迁移LR与本地XGBoost融合", "Transfer–local blend", teal, (9, 12), "center"),
    ("zero", "Zero-weight blend", "#995316", (-4, -14), "center"),
    ("本地LR与本地XGBoost融合", "Local blend", "#6C7D8A", (0, -13), "center"),
    ("既有加权联合LR", "Weighted joint LR", navy, (2, 11), "center"),
    ("本地XGBoost", "Local XGBoost", navy, (0, -13), "center"),
):
    row = points[key]
    assert int(row["病例数"]) == 78
    x, y = float(row["每千原始就诊提醒"]), int(row["捕获数"])
    a.scatter(x, y, color=color, s=34, zorder=3)
    a.annotate(label, (x, y), xytext=offset, textcoords="offset points",
               fontsize=6.4, color=color, ha=align)
a.axhline(71, color="#A8B0BA", ls="--", lw=.8)
a.set(xlim=(8, 19.9), ylim=(66.8, 74.8),
      xlabel="Alerts per 1,000 raw visits", ylabel="Linked cases captured (of 78)")
a.set_title("a   Capture and alert burden", loc="left", weight="bold")

for i, key in enumerate(("本地XGBoost", "本地LR与本地XGBoost融合", "既有加权联合LR","zero")):
    row = pairs[key]
    diff, low, high = (float(row[k]) for k in ("difference", "ci_low", "ci_high"))
    b.errorbar(diff, i, xerr=[[diff-low], [high-diff]], fmt="o", color=teal, capsize=2)
b.axvline(0, color="#A8B0BA", ls="--", lw=.8)
b.set_yticks([0, 1, 2, 3], ["Local XGBoost", "Local blend", "Weighted joint LR", "Zero-weight blend"])
b.set(xlabel="PPV difference (percentage points)", ylim=(3.5, -.5), xlim=(-.007, .097))
b.set_title("b   Transfer blend vs comparators", loc="left", weight="bold")

for ext in ('pdf', 'png'):
    fig.savefig(OUT / ('fusion.' + ext), dpi=450, bbox_inches='tight', facecolor='white', pad_inches=.13)
