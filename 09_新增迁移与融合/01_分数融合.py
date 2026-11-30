"""Evaluate two score blends on the original held-out folds."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("shared", Path(__file__).with_name("00_shared.py"))
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
OUT = s.HERE / "01_分数融合"
WEIGHTS = (0, .25, .5, .75, 1)


def scale(dev, test):
    rank = np.sort(dev)
    return (np.searchsorted(rank, dev, side="right")/len(rank),
            np.searchsorted(rank, test, side="right")/len(rank))


def main():
    df, scope = s.frame()
    prior = s.prior_choices()
    outer = df.outer.to_numpy()
    gate = df["建模候选"].to_numpy(bool)
    local_oof = np.load(s.LOCAL / "外层留出风险分数.npy", mmap_mode="r")
    names = ["本地XGBoost", "既有加权联合LR", "本地LR与本地XGBoost融合", "迁移LR与本地XGBoost融合"]
    preds = {name: np.zeros(len(df), bool) for name in names}
    records = []
    for f in range(5):
        di, ti = (np.flatnonzero(scope & mask) for mask in (outer != f, outer == f))
        xs = np.zeros(len(df), np.float32)
        coverage = np.zeros(len(df), np.int8)
        for j in range(4):
            with np.load(s.TREES / f"fold{f}_part{j}.npz") as a:
                ix = a["index"]
                expected = (outer[ix] != f) & (df[f"inner_{f}"].to_numpy()[ix] == j) if j < 3 else outer[ix] == f
                assert expected.all() and len(ix) == len(np.unique(ix))
                xs[ix] = a["XGBoost"]
                coverage[ix] += 1
        assert np.array_equal(coverage, gate.astype(np.int8))
        alpha = float(prior.loc[f, "开发选择参数"])
        joint_d = np.load(s.JOINT / f"fold{f}_param{alpha}_development.npy", mmap_mode="r")[di]
        joint_t = np.load(s.JOINT / f"fold{f}_param{alpha}_test.npy", mmap_mode="r")[ti]
        local_d = np.load(s.LOCAL / f"outer_{f}_development_oof.npy", mmap_mode="r")[di]
        xg_d, xg_t = xs[di], xs[ti]
        for name, d, t in [(names[0], xg_d, xg_t), (names[1], joint_d, joint_t)]:
            p, row = s.threshold_prediction(df, scope, f, d, t, di, ti)
            preds[name][ti] = p
            records.append({"方法": name, "外折": f, "入选": True, **row})
        xd, xt = scale(xg_d, xg_t)
        for name, d, t in [(names[2], local_d, local_oof[ti]), (names[3], joint_d, joint_t)]:
            rd, rt = scale(d, t)
            options = []
            for w in WEIGHTS:
                # At the endpoints keep the exact single-model ranking and scale.
                dev, test = (xg_d, xg_t) if w == 0 else (d, t) if w == 1 else (
                    (1-w)*xd+w*rd, (1-w)*xt+w*rt)
                p, row = s.threshold_prediction(df, scope, f, dev, test, di, ti)
                order = (not row["开发达标"], -row["开发捕获"] if not row["开发达标"] else 0,
                         row["开发提醒"], w)
                options.append((order, p, {"方法":name, "外折":f, "附加模型权重":w, **row}))
            best, p, _ = min(options, key=lambda x: x[0])
            preds[name][ti] = p
            records.extend(row | {"入选": order == best} for order, _, row in options)
        print("完成外折", f, flush=True)
    assert np.array_equal(preds[names[0]], np.load(s.TREES / "社康留出提醒_2.npy", mmap_mode="r")[2])
    assert np.array_equal(preds[names[1]], np.load(s.JOINT / "合并留出提醒_1_0.npy", mmap_mode="r"))
    s.export_predictions(OUT, preds, df, scope)
    pd.DataFrame(records).to_csv(OUT / "逐折权重与阈值.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
