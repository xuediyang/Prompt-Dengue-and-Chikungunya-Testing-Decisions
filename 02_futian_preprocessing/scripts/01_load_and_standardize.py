"""
第 1 步：读取、字段统一、去标识和质量检查。

输入
----
1. 数据/福田社康2025年双热病例_手动删重.xlsx
2. 数据/福田社康2025年双热对照.csv

输出
----
1. intermediate/01_standardized/cases.parquet
2. intermediate/01_standardized/controls_part_*.parquet
3. results/01_field_quality.xlsx

重要说明
--------
- 对照文件超过 2 GiB，本程序每次只读取 150,000 行。
- HZXM 是姓名，不是患者唯一 ID；不能单独用于患者合并。
- 只有 YLJGDM、KLX、KH、HZXM 四项均有效时，才生成“严格本院患者键”。
- 姓名、卡号和原始就诊流水号不会写入任何中间文件或结果表。
- 主诉和现病史均缺失的记录在本步骤删除，不进入后续分析。
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[1]
DATA_DIR = ROOT.parent / "inputs" / "primary_care"
INTERMEDIATE_DIR = ROOT / "intermediate" / "01_standardized"
RESULTS_DIR = ROOT / "results"

CASE_FILE = DATA_DIR / "福田社康2025年双热病例_手动删重.xlsx"
CONTROL_FILE = DATA_DIR / "福田社康2025年双热对照.csv"
OUTPUT_EXCEL = RESULTS_DIR / "01_field_quality.xlsx"

CHUNK_SIZE = 150_000
CSV_ENCODING = "utf-8-sig"

COMMON_COLUMNS = [
    "YLJGDM", "JZLSH", "KH", "KLX", "NLS", "JZKSBM", "JZKSMC",
    "JZKSRQ", "JZZDBM", "JZZDSM", "ZS", "ZZMS", "HZXM",
]
CASE_EXTRA_COLUMNS = ["发病日期", "诊断时间", "CSRQ", "疾病名称"]
TEXT_MISSING_VALUES = {
    "", "nan", "none", "null", "na", "n/a", "无", "未填写", "未填",
    "/", "\\", "-", "--",
}

# 原始直接身份字段不允许进入任何保存文件。
DIRECT_IDENTIFIER_COLUMNS = {"HZXM", "KH", "JZLSH"}


def normalize_scalar(value) -> str:
    """把标识字段转换为稳定字符串；缺失值统一为空字符串。"""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null", "na", "n/a"}:
        return ""
    # Excel 可能把纯数字标识读成“123.0”，去掉无意义的小数点。
    return re.sub(r"\.0$", "", text)


def normalize_text(value) -> str:
    """清理文本两端和连续空白，并识别“无”“未填写”等空文本。"""
    if pd.isna(value):
        return ""
    text = re.sub(r"\s+", "", str(value).strip())
    return "" if text.lower() in TEXT_MISSING_VALUES else text


def get_hash_secret() -> tuple[bytes, str]:
    """
    取得本次去标识密钥。

    若获授权运行环境提供 FUTIAN_HASH_KEY，则使用该值；否则仅在本次
    进程内生成随机密钥。密钥本身永不写入项目文件。
    """
    configured = os.environ.get("FUTIAN_HASH_KEY", "")
    if configured:
        return configured.encode("utf-8"), "运行环境提供"
    return secrets.token_bytes(32), "本次运行临时随机生成"


HASH_SECRET, HASH_KEY_SOURCE = get_hash_secret()


def digest(parts: list[str]) -> str:
    """使用 HMAC-SHA256 生成不可逆键。"""
    message = "\x1f".join(parts).encode("utf-8")
    return hmac.new(HASH_SECRET, message, hashlib.sha256).hexdigest()


def build_private_keys(df: pd.DataFrame, source_name: str, start_row: int) -> pd.DataFrame:
    """在内存中由原始标识生成不可逆患者键和就诊键。"""
    hospital = df["YLJGDM"].map(normalize_scalar)
    card_type = df["KLX"].map(normalize_scalar)
    card_no = df["KH"].map(normalize_scalar)
    patient_name = df["HZXM"].map(normalize_scalar)
    visit_no = df["JZLSH"].map(normalize_scalar)

    strict_available = (
        hospital.ne("") & card_type.ne("") & card_no.ne("") & patient_name.ne("")
    )
    strict_keys = [
        digest([h, t, c, n]) if available else ""
        for h, t, c, n, available in zip(
            hospital, card_type, card_no, patient_name, strict_available
        )
    ]

    exact_available = hospital.ne("") & visit_no.ne("")
    exact_keys = []
    row_keys = []
    for offset, (h, visit, available) in enumerate(
        zip(hospital, visit_no, exact_available)
    ):
        source_row = str(start_row + offset)
        row_key = digest(["row", source_name, source_row])
        row_keys.append(row_key)
        exact_keys.append(digest(["visit", h, visit]) if available else row_key)

    out = df.copy()
    out["严格本院患者键"] = strict_keys
    out["严格本院患者键可用"] = strict_available.astype("int8")
    out["精确就诊键"] = exact_keys
    out["精确就诊键来自流水号"] = exact_available.astype("int8")
    out["行级记录键"] = row_keys
    return out


def map_disease(value) -> str:
    """把病例表疾病名称映射为两种目标疾病。"""
    text = normalize_text(value)
    if "基孔" in text or "chik" in text.lower():
        return "基孔肯雅热"
    if "登革" in text or "dengue" in text.lower():
        return "登革热"
    return "病种未映射"


def standardize_chunk(
    raw: pd.DataFrame,
    source_name: str,
    start_row: int,
    is_case: bool,
) -> tuple[pd.DataFrame, dict]:
    """统一一个数据块的字段、日期、标签和缺失文本。"""
    required = COMMON_COLUMNS + (CASE_EXTRA_COLUMNS if is_case else [])
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(f"{source_name}缺少必需字段：{missing}")

    df = raw[required].copy()
    original_count = len(df)

    # 标准化文本。这里保留主诉和现病史两列，第三步再拼接和删除泄漏词。
    df["ZS"] = df["ZS"].map(normalize_text)
    df["ZZMS"] = df["ZZMS"].map(normalize_text)
    both_text_missing = df["ZS"].eq("") & df["ZZMS"].eq("")
    removed_both_text_missing = int(both_text_missing.sum())
    df = df.loc[~both_text_missing].copy()

    # 日期和年龄统一为可计算类型。
    df["JZKSRQ"] = pd.to_datetime(df["JZKSRQ"], errors="coerce").dt.normalize()
    df["年龄"] = pd.to_numeric(df["NLS"], errors="coerce")
    df.loc[~df["年龄"].between(0, 120), "年龄"] = np.nan
    df["就诊月份"] = df["JZKSRQ"].dt.month.astype("Int8")
    df["流行季"] = df["就诊月份"].isin([6, 7, 8, 9, 10, 11]).astype("int8")

    # 原始诊断只用于描述和相似历史诊断，不进入双热风险模型特征。
    for column in ["YLJGDM", "KLX", "JZKSBM", "JZKSMC", "JZZDBM", "JZZDSM"]:
        df[column] = df[column].map(normalize_scalar)

    # 先在内存中生成不可逆键，再删除直接身份字段。
    df = build_private_keys(df, source_name=source_name, start_row=start_row)

    if is_case:
        df["病例发病日期"] = pd.to_datetime(
            df["发病日期"], errors="coerce"
        ).dt.normalize()
        df["病例诊断时间"] = pd.to_datetime(
            df["诊断时间"], errors="coerce"
        ).dt.normalize()
        df["出生日期_质控"] = pd.to_datetime(df["CSRQ"], errors="coerce").dt.normalize()
        df["病种"] = df["疾病名称"].map(map_disease)
        df["双热阳性"] = np.int8(1)
    else:
        df["病例发病日期"] = pd.NaT
        df["病例诊断时间"] = pd.NaT
        df["出生日期_质控"] = pd.NaT
        df["病种"] = "对照"
        df["双热阳性"] = np.int8(0)

    df["数据来源"] = "病例" if is_case else "对照"
    df["原始源行号"] = np.arange(start_row, start_row + len(df), dtype=np.int64)

    # 删除原始身份字段及已经复制到统一字段的冗余列。
    remove_columns = list(DIRECT_IDENTIFIER_COLUMNS | {"NLS"})
    if is_case:
        remove_columns.extend(CASE_EXTRA_COLUMNS)
    df = df.drop(columns=[column for column in remove_columns if column in df.columns])

    # 固定后续步骤的字段顺序，防止病例和对照 Parquet schema 漂移。
    output_columns = [
        "行级记录键", "严格本院患者键", "严格本院患者键可用",
        "精确就诊键", "精确就诊键来自流水号",
        "YLJGDM", "KLX", "JZKSBM", "JZKSMC", "JZKSRQ",
        "JZZDBM", "JZZDSM", "ZS", "ZZMS", "年龄", "就诊月份", "流行季",
        "病例发病日期", "病例诊断时间", "出生日期_质控",
        "病种", "双热阳性", "数据来源", "原始源行号",
    ]
    df = df[output_columns]

    stats = {
        "原始记录数": original_count,
        "主诉和现病史均缺失删除数": removed_both_text_missing,
        "保留记录数": len(df),
        "严格本院患者键不可用数": int((df["严格本院患者键可用"] == 0).sum()),
        "精确就诊键缺少原流水号数": int(
            (df["精确就诊键来自流水号"] == 0).sum()
        ),
        "就诊日期缺失或无效数": int(df["JZKSRQ"].isna().sum()),
        "年龄缺失或无效数": int(df["年龄"].isna().sum()),
        "主诉缺失数": int(df["ZS"].eq("").sum()),
        "现病史缺失数": int(df["ZZMS"].eq("").sum()),
    }
    return df, stats


def write_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)


def main() -> None:
    if not CASE_FILE.exists() or not CONTROL_FILE.exists():
        raise FileNotFoundError("病例或对照原始文件不存在，请检查数据文件夹。")

    # 第 1 步是完整重建步骤，只清理本步骤自己的输出目录。
    if INTERMEDIATE_DIR.exists():
        shutil.rmtree(INTERMEDIATE_DIR)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("第1步开始：读取病例并分块处理全量对照。")
    print(f"对照分块大小：{CHUNK_SIZE:,} 行")
    print(f"去标识密钥来源：{HASH_KEY_SOURCE}；密钥不会写入项目文件。")

    # 1. 病例表只有 80 条，可一次读取。
    case_raw = pd.read_excel(CASE_FILE, dtype=str)
    cases, case_stats = standardize_chunk(
        case_raw, source_name="cases", start_row=2, is_case=True
    )
    cases.to_parquet(INTERMEDIATE_DIR / "cases.parquet", index=False)

    # 2. 对照表分块读取、即时去标识和保存。
    control_stats = Counter()
    control_month_counts = Counter()
    part_count = 0
    source_start_row = 2
    for part_count, raw_chunk in enumerate(
        pd.read_csv(
            CONTROL_FILE,
            usecols=COMMON_COLUMNS,
            dtype=str,
            encoding=CSV_ENCODING,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):
        standardized, stats = standardize_chunk(
            raw_chunk,
            source_name="controls",
            start_row=source_start_row,
            is_case=False,
        )
        source_start_row += len(raw_chunk)
        for key, value in stats.items():
            control_stats[key] += int(value)
        valid_months = standardized["JZKSRQ"].dropna().dt.to_period("M").astype(str)
        control_month_counts.update(valid_months.tolist())
        standardized.to_parquet(
            INTERMEDIATE_DIR / f"controls_part_{part_count:04d}.parquet",
            index=False,
        )
        print(
            f"对照分块 {part_count:04d}：读取 {len(raw_chunk):,}，"
            f"删除空文本 {stats['主诉和现病史均缺失删除数']:,}，"
            f"保留 {len(standardized):,}"
        )

    # 3. 汇总病例的月份与病种，不输出任何直接身份字段。
    case_month = (
        cases.assign(月份=cases["JZKSRQ"].dt.to_period("M").astype(str))
        .groupby(["月份", "病种"], dropna=False)
        .size()
        .reset_index(name="病例数")
        .sort_values(["月份", "病种"])
    )
    case_disease = (
        cases.groupby("病种", dropna=False)
        .size()
        .reset_index(name="病例数")
        .sort_values("病例数", ascending=False)
    )

    source_summary = pd.DataFrame(
        [
            {"数据来源": "病例", **case_stats},
            {"数据来源": "对照", **dict(control_stats)},
            {
                "数据来源": "合计",
                **{
                    key: int(case_stats.get(key, 0) + control_stats.get(key, 0))
                    for key in set(case_stats) | set(control_stats)
                },
            },
        ]
    )
    control_month = pd.DataFrame(
        [
            {"月份": month, "对照保留记录数": count}
            for month, count in sorted(control_month_counts.items())
        ]
    )
    privacy_check = pd.DataFrame(
        [
            {"核查项目": "输出Parquet含HZXM", "结果": "否"},
            {"核查项目": "输出Parquet含KH", "结果": "否"},
            {"核查项目": "输出Parquet含原始JZLSH", "结果": "否"},
            {"核查项目": "严格患者键定义", "结果": "YLJGDM+KLX+KH+HZXM四项均有效"},
            {"核查项目": "去标识密钥来源", "结果": HASH_KEY_SOURCE},
            {"核查项目": "对照分片数", "结果": part_count},
        ]
    )

    write_excel(
        OUTPUT_EXCEL,
        {
            "字段质量汇总": source_summary,
            "病例逐月分布": case_month,
            "病例疾病构成": case_disease,
            "对照逐月分布": control_month,
            "隐私与输出核查": privacy_check,
        },
    )

    print("第1步完成。")
    print(f"病例保留：{len(cases):,}")
    print(f"对照保留：{control_stats['保留记录数']:,}")
    print(f"对照分片：{part_count:,}")
    print(f"汇总结果：{OUTPUT_EXCEL}")


if __name__ == "__main__":
    main()
