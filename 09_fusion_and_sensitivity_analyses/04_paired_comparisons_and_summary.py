"""Compare fixed held-out alerts; all planned contrasts share one Holm family."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load_module("shared", Path(__file__).with_name("00_shared.py"))
stats = load_module("statistics_previous", s.STUDY / "08_paired_statistics/scripts/01_paired_statistics.py")
OUT = s.HERE / "结果汇总"
P = [
    ("迁移LR与本地XGBoost融合", "本地XGBoost"),
    ("迁移LR与本地XGBoost融合", "本地LR与本地XGBoost融合"),
    ("迁移LR与本地XGBoost融合", "既有加权联合LR"),
    ("本地LR与本地XGBoost融合", "本地XGBoost"),
    ("医院相似度加权联合LR", "既有加权联合LR"),
    ("医院相似度加权联合LR", "本地XGBoost"),
    ("范围内训练本地LR", "既有本地LR"),
    ("范围内训练本地XGBoost", "本地XGBoost"),
    ("范围内训练联合LR", "范围内训练本地LR"),
    ("范围内训练联合LR", "既有加权联合LR"),
    ("范围内训练联合LR", "范围内训练本地XGBoost"),
]


def main():
    OUT.mkdir(exist_ok=True)
    df, scope = s.frame()
    y = df["双热阳性"].to_numpy(bool)
    p = {}
    for folder in ("01_分数融合", "02_医院样本相似度加权", "03_使用范围内训练"):
        for file in (s.HERE/folder).glob("*.npy"):
            p[file.stem] = np.load(file)
    fixed = np.load(s.TREES / "社康留出提醒_2.npy", mmap_mode="r")
    p["既有本地LR"], p["既有本地LightGBM"] = fixed[0], fixed[1]
    assert len(p) == 10 and len(P) == 11
    assert all(v.dtype == bool and not np.any(v & ~scope) for v in p.values())
    summary = []
    for method, alerts in p.items():
        m = s.metrics(df, alerts, scope)
        summary.append({"方法":method, **m,
                        "每千原始就诊提醒":int(alerts.sum())/s.RAW_N*1000,
                        "保持72例且少于现联合提醒":m["捕获数"] >= 72 and m["提醒次数"] < 71175})
    order = pd.DataFrame(summary).sort_values(["留出是否达到90%","提醒次数"],ascending=[False,True])
    order.to_csv(OUT/"所有方案表现.csv",index=False,encoding="utf-8-sig")
    z, _ = stats.paired_counts(y,p,df.patient_group,df.outer,P,"targeted_score_only",
                               s.RAW_N,20261121)
    assert len(z) == 33
    z.to_csv(OUT/"所有配对比较_Holm校正.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(stats.AUDITS).to_csv(OUT/"统计核验.csv",index=False,encoding="utf-8-sig")
    report = ["# 福田社康三条新路线：探索性结果", "",
              "7–11 月定向（门控通过且发热、皮疹或关节肌肉痛至少一项），仅模型评分。"
              "五个患者组外层折的留出结果汇总；全年度合格病例分母为 78，"
              "提醒负担分母为原始 4,580,466 次就诊。", "",
              "| 方法 | 捕获 | 模拟提醒 | PPV | 每千原始就诊提醒 |",
              "|---|---:|---:|---:|---:|"]
    for _, r in order.iterrows():
        report.append(f'| {r["方法"]} | {r["捕获数"]}/78 | {r["提醒次数"]:,} | '
                      f'{r.PPV:.4%} | {r["每千原始就诊提醒"]:.2f} |')
    report.extend(["", "## 配对比较", "",
                   "差值为前者减后者。95% 区间为点态区间，P 值按全部 33 个比较统一 Holm 校正。"])
    for left,right in P:
        pair=z.loc[z.strategy.eq(left)&z.comparator.eq(right)].set_index("metric")
        brief = []
        for label,key in [("捕获率差（百分点）","capture_difference_pp"),("PPV 差（百分点）","ppv_difference_pp"),
                          ("每千提醒差","alerts_difference_per_1000")]:
            r=pair.loc[key]
            brief.append(f"{label} {r.difference:+.4f}（95% CI {r.ci_low:+.4f} 至 {r.ci_high:+.4f}；"
                         f"校正 P={r.p_holm_family:.4f}）")
        report.append(f"- {left} vs {right}："+"；".join(brief)+"。")
    report.extend(["", "反复使用同一批 78 例，结果仅作探索；未设置捕获率非劣效界值，"
                   "不能把捕获差未显著解释为等效。模拟提醒也不是实际检测单。", ""])
    (OUT/"结果解读.md").write_text("\n".join(report))
    print(order[["方法","捕获数","提醒次数","PPV","每千原始就诊提醒"]].to_string(index=False))


if __name__ == "__main__":
    main()
