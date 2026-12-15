"""Compare case capture at matched alert counts within each outer fold."""

from pathlib import Path
import numpy as np, pandas as pd

O = Path(__file__).resolve().parent
R = O.parent
COMMON = R / "03_futian_baselines/00_shared_cohort_and_folds"
settings = pd.read_csv(
    R / "10_temporal_sensitivity/02_folds.csv", float_precision="round_trip"
)
assert settings[["fold", "method"]].duplicated().sum() == 0
labels = {
    "XGB": "本地XGBoost",
    "transfer": "迁移LR与本地XGBoost融合",
    "joint": "既有加权联合LR",
}
methods = ["XGB", "joint", "blend0", "transfer"]
d = pd.read_parquet(
    COMMON / "共同评价数据.parquet",
    columns=[
        "outer",
        "双热阳性",
        "建模候选",
        "就诊月份",
        "症状_发热",
        "症状_皮疹",
        "症状_关节肌肉痛",
    ]
    + [f"inner_{i}" for i in range(5)],
)
gate = d.建模候选.to_numpy(bool)
scope = (
    gate
    & d.就诊月份.between(7, 11).to_numpy(bool)
    & d[["症状_发热", "症状_皮疹", "症状_关节肌肉痛"]].any(axis=1).to_numpy(bool)
)
y = d.双热阳性.to_numpy(bool)
o = d.outer.to_numpy()
J = R / "05_joint_and_domain_augmentation/02_加权联合训练"
rows = []
for f in range(5):
    di, ti = [np.flatnonzero(scope & m) for m in (o != f, o == f)]
    xs = np.full(len(d), np.nan, np.float32)
    for j in range(4):
        with np.load(R / f"06_local_tree_models/fold{f}_part{j}.npz") as data:
            ix = data["index"]
            m = (o != f) & (d[f"inner_{f}"].to_numpy() == j) if j < 3 else o == f
            assert np.array_equal(np.sort(ix), np.flatnonzero(gate & m))
            xs[ix] = data["XGBoost"]
    x = xs[di], xs[ti]
    lr = {
        a: [
            np.load(J / f"fold{f}_param{a}_{phase}.npy", mmap_mode="r")[idx]
            for phase, idx in [("development", di), ("test", ti)]
        ]
        for a in (0.0, 0.1, 0.5)
    }
    assert all(
        np.isfinite(u).all() and np.max(u) > 0
        for pair in [x, *lr.values()]
        for u in pair
    )

    # Recover the original held-out scores before comparing equal workloads.
    cfg = settings[settings.fold == f + 1].set_index("method")

    def rank(pair):
        return np.searchsorted(np.sort(pair[0]), pair[1], side="right") / len(di)

    scores = {}
    for name in methods:
        c = cfg.loc[name]
        w = c.weight
        pair = lr[c.alpha]
        s = (
            x[1]
            if w == 0
            else pair[1] if w == 1 else (1 - w) * rank(x) + w * rank(pair)
        )
        alerts = s >= c.threshold
        assert alerts.sum() == c.alerts and y[ti][alerts].sum() == c.capture
        if name in labels:
            stored = np.load(
                R
                / "09_fusion_and_sensitivity_analyses/01_分数融合"
                / (labels[name] + ".npy")
            )
            assert np.array_equal(stored[ti], alerts)
        scores[name] = s
    for ref in ["transfer", "XGB"]:
        k = int(cfg.loc[ref, "alerts"])
        assert 0 < k < len(ti)
        # Stable sorting preserves input order at tied scores.
        top = np.argsort(-scores["transfer"], kind="stable")[:k]
        refcases = set(ti[top][y[ti[top]]])
        for name, s in scores.items():
            idx = np.argsort(-s, kind="stable")
            cutoff = s[idx[k - 1]]
            ties = (s == cutoff).sum()
            split = s[idx[k]] == cutoff
            captured = y[ti[idx[:k]]].sum()
            if split:
                assert np.unique(y[ti][s == cutoff]).size == 1
            cases = set(ti[idx[:k]][y[ti[idx[:k]]]])
            rows.append(
                [
                    f + 1,
                    ref,
                    k,
                    name,
                    y[o == f].sum(),
                    captured,
                    ties,
                    split,
                    len(refcases - cases),
                    len(cases - refcases),
                ]
            )
out = pd.DataFrame(
    rows,
    columns=[
        "fold",
        "budget_anchor",
        "alerts",
        "method",
        "cases",
        "captured",
        "ties",
        "split_tie",
        "blend_only",
        "other_only",
    ],
)
print(
    out.groupby(["budget_anchor", "method"])[
        ["alerts", "cases", "captured", "split_tie"]
    ].sum()
)
assert scope.sum() == 257383 and y.sum() == 78
print(out.groupby(["budget_anchor", "method"])[["blend_only", "other_only"]].sum())
out.to_csv(O / "budget.csv", index=False)
