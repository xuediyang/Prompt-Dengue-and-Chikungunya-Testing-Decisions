"""
第 2 步：标签、重复记录和污染对照质量检查。

本程序不再对 80 条人工删重病例执行 30 天 episode 合并，也不根据
姓名单独推断患者身份。主分析只删除两类能够较明确判定的对照：

1. 精确就诊键与病例相同，即同一机构、同一就诊流水号；
2. 严格本院患者键与病例相同，且对照日期位于病例发病日至诊断日。

病例前 14 天至诊断后 21 天的其他同键对照仅做敏感性标记，不删除。
"""

from __future__ import annotations

import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "intermediate" / "01_standardized"
OUTPUT_DIR = ROOT / "intermediate" / "02_label_cleaned"
RESULTS_DIR = ROOT / "results"
OUTPUT_EXCEL = RESULTS_DIR / "02_label_contamination.xlsx"


def write_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)


def build_case_windows(cases: pd.DataFrame) -> dict[str, list[dict]]:
    """按严格本院患者键保存病例主区间和扩展敏感性区间。"""
    windows: dict[str, list[dict]] = defaultdict(list)
    usable = cases[
        cases["严格本院患者键"].ne("")
        & cases["病例发病日期"].notna()
        & cases["病例诊断时间"].notna()
    ]
    for row in usable.itertuples(index=False):
        onset = row.病例发病日期
        diagnosis = row.病例诊断时间
        # 极端脏数据中若发病日期晚于诊断日期，交换后只用于污染检查，
        # 原始异常仍会在 Excel 中单独报告。
        start = min(onset, diagnosis)
        end = max(onset, diagnosis)
        windows[row.严格本院患者键].append(
            {
                "病例行级记录键": row.行级记录键,
                "病种": row.病种,
                "主区间开始": start,
                "主区间结束": end,
                "敏感性开始": start - pd.Timedelta(days=14),
                "敏感性结束": end + pd.Timedelta(days=21),
            }
        )
    return windows


def classify_case_window(
    patient_key: str,
    visit_date: pd.Timestamp,
    windows: dict[str, list[dict]],
) -> tuple[bool, bool, str, str]:
    """
    判断一条对照是否位于病例主病程区间或扩展敏感性窗口。

    返回：主区间污染、扩展窗口标记、关联病例键、关联病种。
    """
    if not patient_key or pd.isna(visit_date) or patient_key not in windows:
        return False, False, "", ""

    in_main = False
    in_sensitivity = False
    linked_case_keys = []
    linked_diseases = []
    for window in windows[patient_key]:
        if window["主区间开始"] <= visit_date <= window["主区间结束"]:
            in_main = True
            linked_case_keys.append(window["病例行级记录键"])
            linked_diseases.append(window["病种"])
        elif window["敏感性开始"] <= visit_date <= window["敏感性结束"]:
            in_sensitivity = True
            linked_case_keys.append(window["病例行级记录键"])
            linked_diseases.append(window["病种"])
    return (
        in_main,
        in_sensitivity,
        "；".join(sorted(set(linked_case_keys))),
        "；".join(sorted(set(linked_diseases))),
    )


def main() -> None:
    case_file = INPUT_DIR / "cases.parquet"
    control_files = sorted(INPUT_DIR.glob("controls_part_*.parquet"))
    if not case_file.exists() or not control_files:
        raise FileNotFoundError("缺少第1步标准化输出，请先运行01程序。")

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cases = pd.read_parquet(case_file)
    cases["JZKSRQ"] = pd.to_datetime(cases["JZKSRQ"], errors="coerce")
    cases["病例发病日期"] = pd.to_datetime(
        cases["病例发病日期"], errors="coerce"
    )
    cases["病例诊断时间"] = pd.to_datetime(
        cases["病例诊断时间"], errors="coerce"
    )

    case_exact_keys = set(cases["精确就诊键"].dropna().astype(str))
    case_windows = build_case_windows(cases)

    # 病例内部重复只报告，不自动删除人工确认后的 80 条。
    case_exact_duplicates = cases[
        cases.duplicated("精确就诊键", keep=False)
        & cases["精确就诊键来自流水号"].eq(1)
    ].copy()
    case_date_anomalies = cases[
        cases["病例发病日期"].notna()
        & cases["病例诊断时间"].notna()
        & (cases["病例发病日期"] > cases["病例诊断时间"])
    ].copy()
    cases.to_parquet(OUTPUT_DIR / "cases.parquet", index=False)

    totals = Counter()
    removed_frames = []
    sensitivity_frames = []

    for part_number, control_file in enumerate(control_files, start=1):
        controls = pd.read_parquet(control_file)
        controls["JZKSRQ"] = pd.to_datetime(controls["JZKSRQ"], errors="coerce")
        totals["输入对照数"] += len(controls)

        exact_overlap = controls["精确就诊键"].isin(case_exact_keys)

        # 只有与病例共享严格本院患者键的少量记录需要逐行判断日期窗口。
        relevant = controls["严格本院患者键"].isin(case_windows)
        main_window = pd.Series(False, index=controls.index)
        sensitivity_window = pd.Series(False, index=controls.index)
        linked_case = pd.Series("", index=controls.index, dtype="object")
        linked_disease = pd.Series("", index=controls.index, dtype="object")

        for index, row in controls.loc[
            relevant, ["严格本院患者键", "JZKSRQ"]
        ].iterrows():
            in_main, in_sensitivity, case_keys, diseases = classify_case_window(
                str(row["严格本院患者键"]),
                row["JZKSRQ"],
                case_windows,
            )
            main_window.at[index] = in_main
            sensitivity_window.at[index] = in_sensitivity
            linked_case.at[index] = case_keys
            linked_disease.at[index] = diseases

        remove_mask = exact_overlap | main_window
        sensitivity_only = sensitivity_window & ~remove_mask

        controls["污染对照删除原因"] = ""
        controls.loc[exact_overlap, "污染对照删除原因"] = "病例-对照精确就诊重叠"
        controls.loc[
            main_window & ~exact_overlap, "污染对照删除原因"
        ] = "同键且位于病例发病日至诊断日"
        controls.loc[
            main_window & exact_overlap, "污染对照删除原因"
        ] = "精确就诊重叠且位于已知病程区间"
        controls["关联病例行级记录键"] = linked_case
        controls["关联病例病种"] = linked_disease
        controls["扩展敏感性窗口标记"] = sensitivity_only.astype("int8")

        removed = controls.loc[remove_mask].copy()
        retained = controls.loc[~remove_mask].copy()

        totals["精确就诊重叠删除数"] += int(exact_overlap.sum())
        totals["主病程区间删除数"] += int((main_window & ~exact_overlap).sum())
        totals["删除污染对照总数"] += int(remove_mask.sum())
        totals["扩展窗口仅标记数"] += int(sensitivity_only.sum())
        totals["保留对照数"] += len(retained)

        if not removed.empty:
            removed_frames.append(removed)
        if sensitivity_only.any():
            sensitivity_frames.append(controls.loc[sensitivity_only].copy())

        # 删除原因和关联信息仅用于质控，主分析保留分片不需要这些列。
        retained = retained.drop(
            columns=["污染对照删除原因", "关联病例行级记录键", "关联病例病种"]
        )
        retained.to_parquet(
            OUTPUT_DIR / f"controls_part_{part_number:04d}.parquet", index=False
        )
        print(
            f"第2步分片 {part_number:04d}：输入 {len(controls):,}，"
            f"删除 {int(remove_mask.sum()):,}，保留 {len(retained):,}"
        )

    removed_all = (
        pd.concat(removed_frames, ignore_index=True)
        if removed_frames
        else pd.DataFrame(columns=["污染对照删除原因"])
    )
    sensitivity_all = (
        pd.concat(sensitivity_frames, ignore_index=True)
        if sensitivity_frames
        else pd.DataFrame(columns=["扩展敏感性窗口标记"])
    )

    summary = pd.DataFrame(
        [
            {"指标": "病例数（人工删重后，未再合并episode）", "记录数": len(cases)},
            {"指标": "输入对照数", "记录数": totals["输入对照数"]},
            {
                "指标": "病例-对照精确就诊重叠删除数",
                "记录数": totals["精确就诊重叠删除数"],
            },
            {
                "指标": "同键且位于发病日至诊断日删除数（不含精确重叠）",
                "记录数": totals["主病程区间删除数"],
            },
            {"指标": "删除污染对照总数", "记录数": totals["删除污染对照总数"]},
            {"指标": "清洗后对照数", "记录数": totals["保留对照数"]},
            {
                "指标": "前14天至诊断后21天扩展窗口仅标记数",
                "记录数": totals["扩展窗口仅标记数"],
            },
            {
                "指标": "病例内部精确就诊键重复记录数（仅报告）",
                "记录数": len(case_exact_duplicates),
            },
            {
                "指标": "病例发病日期晚于诊断日期数",
                "记录数": len(case_date_anomalies),
            },
        ]
    )
    reason_summary = (
        removed_all.groupby("污染对照删除原因", dropna=False)
        .size()
        .reset_index(name="记录数")
        .sort_values("记录数", ascending=False)
        if not removed_all.empty
        else pd.DataFrame(columns=["污染对照删除原因", "记录数"])
    )

    # 所有明细均已在第1步去标识，允许写入质控表。
    write_excel(
        OUTPUT_EXCEL,
        {
            "标签清洗汇总": summary,
            "删除原因汇总": reason_summary,
            "删除污染对照明细": removed_all,
            "扩展窗口仅标记明细": sensitivity_all,
            "病例精确就诊重复": case_exact_duplicates,
            "病例日期异常": case_date_anomalies,
        },
    )

    print("第2步完成。")
    print(f"输入对照：{totals['输入对照数']:,}")
    print(f"删除污染对照：{totals['删除污染对照总数']:,}")
    print(f"保留对照：{totals['保留对照数']:,}")
    print(f"扩展窗口仅标记：{totals['扩展窗口仅标记数']:,}")


if __name__ == "__main__":
    main()
