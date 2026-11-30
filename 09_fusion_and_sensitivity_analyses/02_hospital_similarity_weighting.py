"""Fit fold-local hospital/primary-care density ratios, then train joint LR."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
import joblib
from weighted_lr import fit, score

spec = importlib.util.spec_from_file_location("shared", Path(__file__).with_name("00_shared.py"))
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
OUT = s.HERE / "02_医院样本相似度加权"
NAME = "医院相似度加权联合LR"


def source_ratios(xs, xt, cols, rng):
    n = min(xs.shape[0], xt.shape[0], 20000)
    h = rng.choice(xs.shape[0], n, replace=False)
    c = rng.choice(xt.shape[0], n, replace=False)
    train = sparse.vstack([xs[h][:, cols], xt[c][:, cols]], format="csr")
    domain = LogisticRegression(solver="liblinear", C=1.0, max_iter=250, random_state=20261121)
    domain.fit(train, np.repeat([0, 1], n))
    assert domain.n_iter_[0] < domain.max_iter
    prob = domain.predict_proba(xs[:, cols])[:, 1]
    odds = np.clip(prob, 1e-9, 1-1e-9) / (1-np.clip(prob, 1e-9, 1-1e-9))
    ratio = np.clip(odds, .2, 5.)
    return ratio, {"来源各抽样":n, "权重截断比例":float(np.mean(ratio != odds))}


def main():
    OUT.mkdir(exist_ok=True)
    df, scope = s.frame()
    hc = s.STUDY / "05_joint_and_domain_augmentation/intermediate"
    tc = s.STUDY / "04_score_and_parameter_transfer/intermediate"
    xs = sparse.load_npz(hc / "hospital_source_features.npz")
    ys = np.load(hc / "hospital_source_labels.npy").astype(bool)
    xt = sparse.load_npz(tc / "hospital_features.npz")
    idx = np.load(tc / "candidate_indices.npy")
    assert np.array_equal(np.sort(idx), np.flatnonzero(df["建模候选"]))
    inverse = np.full(len(df), -1, np.int32)
    inverse[idx] = np.arange(len(idx))
    candidate = df.iloc[idx]
    y = candidate["双热阳性"].to_numpy(bool)
    outer = candidate.outer.to_numpy()
    choices = s.prior_choices()
    pack = joblib.load(s.STUDY / "01_hospital_training/models/transfer_source_lr.joblib")
    struct = pack["structured_cols"]
    v = xt.shape[1]-len(struct)
    cols = np.array([i for i in range(xt.shape[1])
                     if i < v or struct[i-v] not in ("就诊月份", "流行季")])

    def one_fold(f):
        d = outer != f
        inn = candidate[f"inner_{f}"].to_numpy()
        alpha = float(choices.loc[f, "开发选择参数"])
        di = np.flatnonzero(scope & df.outer.ne(f).to_numpy())
        ti = np.flatnonzero(scope & df.outer.eq(f).to_numpy())
        inner_pred = np.zeros(len(idx))
        audit = []
        for j in range(4):
            tr = d & (inn != j) if j < 3 else d
            va = d & (inn == j) & scope[idx] if j < 3 else ~d & scope[idx]
            assert not np.any(tr & va)
            train = xt[tr]
            rng = np.random.default_rng(20261121 + 100*f+j)
            ratios, record = source_ratios(xs, train, cols, rng)
            params = fit(train, y[tr], xs, ys, alpha, ratios)
            inner_pred[va] = score(params, xt[va])
            for name, mask in [("病例",ys),("对照",~ys)]:
                w=ratios[mask]
                record[f"医院{name}加权有效样本量"] = float(w.sum()**2/np.dot(w,w))
            audit.append({"外折":f,"拟合":j,"医院总权重":alpha, **record, **params[2]})
            print("相似度加权完成", f, j, flush=True)
        p, th = s.threshold_prediction(df, scope, f, inner_pred[inverse[di]], inner_pred[inverse[ti]], di, ti)
        return f, ti, p, th, audit

    pred = np.zeros(len(df), bool)
    all_audit, all_thresholds = [], []
    with ThreadPoolExecutor(max_workers=int(os.getenv("FOLD_WORKERS","2"))) as pool:
        for f, ti, p, th, audit in pool.map(one_fold, range(5)):
            pred[ti] = p
            all_audit.extend(audit)
            all_thresholds.append({"外折":f, **th})
    s.export_predictions(OUT, {NAME:pred}, df, scope)
    pd.DataFrame(all_audit).to_csv(OUT/"拟合核验.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_thresholds).to_csv(OUT/"阈值.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
