"""独立提取文献规则变量；医院一次读取，社康按分片读取，绝不重训。"""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
from benchmark_rules import FIELDS, PATTERNS, BROAD_EXTRA, extract, synthetic_tests

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT.parent
OUT = ROOT / "intermediate"
RESULTS = ROOT / "results"


def features(text):
    # 只存数值状态，不在输出中复制患者姓名、卡号和原始病历。
    return np.asarray([extract(s) for s in text.fillna("")], dtype=np.int16)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(synthetic_tests()).to_csv(RESULTS / "合成句单元测试.csv", index=False, encoding="utf-8-sig")
    h = STUDY / "01_hospital_training/intermediate"
    split = pd.read_pickle(h / "07_split_assignments.pkl")
    cutoff = split.loc[split.split_time.eq("train"), "就诊日期时间"].max()
    # 纳入同一时间段内没有通过门控的记录，避免只用候选病例作系统分母。
    all_h = pd.read_pickle(h / "05_step2_all_with_rules.pkl")
    temporal = all_h.loc[all_h["就诊日期时间"].gt(cutoff)].copy()
    table = pd.DataFrame(features(temporal["合并文本_建模"]), columns=FIELDS)
    for source, target in [("访问唯一ID", "visit_key"), ("双热阳性", "label"),
                           ("病例来源病种", "disease"), ("年龄", "age")]:
        table[target] = temporal[source].to_numpy()
    table["candidate"] = (temporal["第一层通过"] & ~temporal["第二层排除"]).to_numpy(bool)
    table["month"] = temporal["就诊日期时间"].dt.month.to_numpy()
    assert set(table.loc[table.candidate, "visit_key"]) == set(split.loc[split.split_time.eq("valid"), "访问唯一ID"])
    table.to_parquet(OUT / "hospital_temporal_features.parquet", index=False)
    print("医院时间总体", len(table), "病例", int(table.label.sum()), "候选", int(table.candidate.sum()), flush=True)

    if "--hospital-only" in __import__("sys").argv:
        import shutil
        previous = STUDY.parent / "医院社康模型20261103" / "07_已发表规则比较"
        for name in ["症状提及覆盖质控.csv", "输入分片核验.csv"]:
            shutil.copy2(previous / "results" / name, RESULTS / name)
        fixed = json.loads((previous / "results/运行前固定规则与来源.json").read_text())
        fixed.update(hospital_cutoff=str(cutoff), hospital_model_sha256=hashlib.sha256(
            (h.parent / "models/double_fever_screening_model.joblib").read_bytes()).hexdigest())
        pd.DataFrame(synthetic_tests()).to_csv(RESULTS / "合成句单元测试.csv", index=False, encoding="utf-8-sig")
        (RESULTS / "运行前固定规则与来源.json").write_text(json.dumps(fixed, ensure_ascii=False, indent=2))
        c = OUT / "community_features.parquet"
        if not c.exists():
            shutil.copy2(previous / "intermediate" / c.name, c)
        coverage = pd.read_csv(RESULTS / "症状提及覆盖质控.csv")
        records = coverage.loc[coverage["场景"].eq("community")].to_dict("records")
        for group, mask in [("全部", np.ones(len(table), bool)), ("双热", table.label.eq(1)), ("对照", table.label.eq(0))]:
            for field in FIELDS[:-1]:
                counts = table.loc[mask, field].value_counts()
                records.append({"场景": "hospital_temporal", "组别": group, "变量": field, "总数": int(np.sum(mask)),
                                "肯定提及": int(counts.get(1, 0)), "仅明确否定": int(counts.get(-1, 0)),
                                "未提及": int(counts.get(0, 0))})
        pd.DataFrame(records).to_csv(RESULTS / "症状提及覆盖质控.csv", index=False, encoding="utf-8-sig")
        return

    meta_path = STUDY / "03_futian_baselines/00_shared_cohort_and_folds/共同评价数据.parquet"
    meta = pd.read_parquet(meta_path, columns=["行级记录键", "双热阳性", "病种", "年龄", "就诊月份", "建模候选", "症状_发热", "症状_皮疹", "症状_关节肌肉痛", "outer", "patient_group"])
    # 顺序沿用共同评价表的原始分片排序，每片均核对行键和标签，禁止靠猜测对齐。
    arr = np.empty((len(meta), len(FIELDS)), dtype=np.int16)
    offset = 0
    audits = []
    source = STUDY / "02_futian_preprocessing/intermediate/03_cleaned"
    for file in sorted(source.glob("*.parquet")):
        start = time.time()
        part = pd.read_parquet(file, columns=["行级记录键", "双热阳性", "合并文本_建模"])
        end = offset + len(part)
        assert np.array_equal(part["行级记录键"].to_numpy(), meta["行级记录键"].iloc[offset:end].to_numpy()), file
        assert np.array_equal(part["双热阳性"].to_numpy(), meta["双热阳性"].iloc[offset:end].to_numpy()), file
        arr[offset:end] = features(part["合并文本_建模"])
        audits.append({"分片": file.name, "记录数": len(part), "病例数": int(part["双热阳性"].sum()), "行键逐行一致": True})
        offset = end
        print(file.name, len(part), "累计", offset, "秒", round(time.time() - start, 1), flush=True)
    assert offset == len(meta) == 4513018
    table = pd.DataFrame(arr, columns=FIELDS)
    table["label"] = meta["双热阳性"].to_numpy(bool)
    table["disease"] = meta["病种"].fillna("").to_numpy()
    table["age"] = meta["年龄"].to_numpy()
    table["month"] = meta["就诊月份"].to_numpy()
    table["candidate"] = meta["建模候选"].to_numpy(bool)
    table["targeted"] = (meta["建模候选"].eq(1) & meta["就诊月份"].between(7, 11) & meta[["症状_发热", "症状_皮疹", "症状_关节肌肉痛"]].any(axis=1)).to_numpy()
    table["outer"] = meta.outer.to_numpy()
    table["patient_group"] = meta.patient_group.to_numpy()
    table.to_parquet(OUT / "community_features.parquet", index=False)
    pd.DataFrame(audits).to_csv(RESULTS / "输入分片核验.csv", index=False, encoding="utf-8-sig")
    coverage = []
    for setting, file in [("hospital_temporal", "hospital_temporal_features.parquet"), ("community", "community_features.parquet")]:
        data = pd.read_parquet(OUT / file)
        for group, mask in [("全部", np.ones(len(data), bool)), ("双热", data.label.eq(1)), ("对照", data.label.eq(0))]:
            for field in FIELDS[:-1]:
                counts = data.loc[mask, field].value_counts()
                coverage.append({"场景": setting, "组别": group, "变量": field, "总数": int(np.sum(mask)),
                                 "肯定提及": int(counts.get(1, 0)), "仅明确否定": int(counts.get(-1, 0)), "未提及": int(counts.get(0, 0))})
    pd.DataFrame(coverage).to_csv(RESULTS / "症状提及覆盖质控.csv", index=False, encoding="utf-8-sig")
    model = STUDY / "01_hospital_training/models/double_fever_screening_model.joblib"
    manifest = {"hospital_cutoff": str(cutoff), "patterns": PATTERNS, "sensitivity_extra_patterns": BROAD_EXTRA,
                "hospital_model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                "community_rows": offset, "synthetic_tests": len(synthetic_tests()),
                "rules": {"Daumas": "conjunctival_redness OR rash", "Rio": "fever+ rash+2*myalgia+2*arthralgia_or_arthritis+2*joint_edema >=4"},
                "notes": "规则仅重建文献评分；原人群病程/无感染灶不能全部核实。没有人工标注验证，未提及不等同临床阴性。"}
    (RESULTS / "运行前固定规则与来源.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("完成症状映射与行键核验", flush=True)


if __name__ == "__main__":
    main()
