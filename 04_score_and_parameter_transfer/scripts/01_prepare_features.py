"""Score the unchanged Futian frame and construct the fixed LR transfer design."""
from pathlib import Path
import hashlib
import sys

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transfer_core import ROOT, STUDY, COMMON, save_json


def main():
    out = ROOT / "intermediate"
    out.mkdir(exist_ok=True)
    original = STUDY.parent / "医院社康模型20261103" / "03_三路线比较/00_共同数据与核验" / "共同评价数据.parquet"
    df = pd.read_parquet(original)
    docs = pd.read_parquet(COMMON / "候选文本.parquet")
    idx = docs.row_index.to_numpy()
    c = df.iloc[idx].copy()
    assert len(df) == 4513018 and df["双热阳性"].sum() == 78
    assert np.array_equal(np.sort(idx), np.flatnonzero(df["建模候选"]))
    assert np.array_equal(c.row_index.to_numpy(), idx)
    if "行级记录键" in docs.columns:
        assert np.array_equal(docs["行级记录键"], c["行级记录键"])
    assert df.groupby("patient_group").outer.nunique().max() == 1
    models = STUDY / "01_hospital_training/models"
    lr = joblib.load(models / "transfer_source_lr.joblib")
    selected = joblib.load(models / "double_fever_screening_model.joblib")
    cols = lr["structured_cols"]
    impute = lr["scaler"].impute_values_
    x_parts = []
    predictions = []
    logits_parts = []
    max_difference = 0.0
    for start in range(0, len(idx), 20000):
        end = start + 20000
        part = c.iloc[start:end].copy()
        for col in cols:
            if col == "流行季":
                part[col] = part["就诊月份"].isin([6, 7, 8, 9, 10, 11]).astype(float)
            else:
                part[col] = pd.to_numeric(part[col], errors="coerce").fillna(impute.get(col, 0)).astype(float)
        text = lr["vectorizer"].transform(docs["合并文本_建模"].iloc[start:end].fillna(""))
        num = lr["scaler"].transform(part[cols])
        x = sparse.hstack([text, sparse.csr_matrix(num)], format="csr")
        logits = np.asarray(x @ lr["model"].coef_[0]).ravel() + lr["model"].intercept_[0]
        prob = lr["model"].predict_proba(x)[:, 1]
        max_difference = max(max_difference, float(np.max(np.abs(expit(logits) - prob))))
        predictions.append(prob if selected["algorithm"] == "logistic_regression"
                           else selected["model"].predict_proba(x)[:, 1])
        x_parts.append(x)
        logits_parts.append(logits)
        if start % 100000 == 0:
            print("已评分候选", min(end, len(idx)), flush=True)
    assert max_difference < 1e-6
    x = sparse.vstack(x_parts, format="csr")
    assert x.shape == (len(idx), lr["model"].coef_.shape[1])
    scores = np.full(len(df), np.nan)
    scores[idx] = np.concatenate(predictions)
    df["新医院风险分数"] = scores
    df.to_parquet(COMMON / "共同评价数据.parquet", index=False)
    sparse.save_npz(out / "hospital_features.npz", x)
    np.save(out / "candidate_indices.npy", idx)
    np.save(out / "source_logits.npy", np.concatenate(logits_parts))
    paths = [models / "transfer_source_lr.joblib", COMMON / "共同评价数据.parquet", original,
             STUDY / "03_futian_baselines/02_local_logistic_regression/外层留出风险分数.npy"]
    save_json({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, ROOT / "输入只读指纹.json")
    save_json({"有效社康就诊": len(df), "合格病例": 78, "候选": len(idx), "编码维度": x.shape[1],
               "模型分数核对最大误差": max_difference, "医院选中算法": selected["algorithm"],
               "固定迁移源算法": "logistic_regression", "原社康折和行顺序未改变": True},
              ROOT / "输入核验.json")


if __name__ == "__main__":
    main()
