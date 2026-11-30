"""Fixed evaluation frame and shared output conventions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
COMMON = STUDY / "03_futian_baselines/00_shared_cohort_and_folds"
LOCAL = STUDY / "03_futian_baselines/02_local_logistic_regression"
TREES = STUDY / "06_local_tree_models"
JOINT = STUDY / "05_joint_and_domain_augmentation/02_加权联合训练"
TARGET_SCOPE = "7至11月__补充_发热或皮疹或关节肌肉痛"
sys.path.insert(0, str(COMMON))
from analysis_core import choose_threshold, predict, metrics, RAW_N


def frame(extra=()):
    cols = ["双热阳性", "病种", "建模候选", "就诊月份", "症状_发热", "症状_皮疹",
            "症状_关节肌肉痛", "row_index", "outer", "patient_group",
            *[f"inner_{i}" for i in range(5)], *extra]
    df = pd.read_parquet(COMMON / "共同评价数据.parquet", columns=list(dict.fromkeys(cols)))
    eligible = (df["建模候选"].eq(1) & df["就诊月份"].between(7, 11) &
                df[["症状_发热", "症状_皮疹", "症状_关节肌肉痛"]].any(axis=1)).to_numpy(bool)
    assert len(df) == 4513018 and df["双热阳性"].sum() == 78 and eligible.sum() == 257383
    assert np.array_equal(df.row_index, np.arange(len(df)))
    return df, eligible


def prior_choices():
    f = pd.read_csv(JOINT / "外层分折结果.csv")
    f = f.loc[f["使用范围"].eq(TARGET_SCOPE) & f["提醒策略"].eq("单独模型评分")].set_index("外层折")
    assert set(f.index) == set(range(5)) and f.index.is_unique
    return f


def threshold_prediction(df, eligible, fold, dev_score, test_score, idx_dev, idx_test):
    outer = df.outer.to_numpy()
    y = df["双热阳性"].to_numpy(bool)
    assert np.array_equal(idx_dev, np.flatnonzero(eligible & (outer != fold)))
    assert np.array_equal(idx_test, np.flatnonzero(eligible & (outer == fold)))
    assert np.isfinite(dev_score).all() and np.isfinite(test_score).all()
    # Keep all development cases as denominator, including those outside scope.
    dev_case_rows = outer[y] != fold
    required = int(np.ceil(.9 * dev_case_rows.sum() - 1e-10))
    pos = dev_score[y[idx_dev]]
    result = choose_threshold(np.r_[y[idx_dev], np.ones(dev_case_rows.sum() - len(pos), bool)],
                              np.r_[dev_score, np.zeros(dev_case_rows.sum() - len(pos))],
                              np.r_[np.ones(len(idx_dev), bool), np.zeros(dev_case_rows.sum() - len(pos), bool)],
                              np.zeros(len(idx_dev) + dev_case_rows.sum() - len(pos), bool))
    threshold, feasible = result
    pred = test_score >= threshold
    dev_alerts = dev_score >= threshold
    captured = int((dev_alerts & y[idx_dev]).sum())
    assert not feasible or captured >= required
    return pred, {"阈值": threshold, "开发达标": feasible, "开发病例": int(dev_case_rows.sum()),
                  "开发捕获": captured, "开发提醒": int(dev_alerts.sum())}


def export_predictions(path, predictions, df, eligible):
    path.mkdir(exist_ok=True)
    rows = []
    for name, pred in predictions.items():
        assert pred.dtype == bool and not np.any(pred & ~eligible)
        np.save(path / (name + ".npy"), pred)
        r = metrics(df, pred, eligible)
        rows.append({"方法": name, **r, "每千原始就诊提醒": r["提醒次数"]/RAW_N*1000})
    pd.DataFrame(rows).to_csv(path / "合并结果.csv", index=False, encoding="utf-8-sig")
