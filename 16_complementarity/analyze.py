"""Read only archived outer-test scores; export aggregate tables only."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
A = ROOT / "09_fusion_and_sensitivity_analyses/01_分数融合"
B = ROOT / "13_joint_trees"
LR = ROOT / "05_joint_and_domain_augmentation/02_加权联合训练"
LOCAL, JOINT = "本地XGBoost", "既有加权联合LR"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def compare(fold, model, local, joint, y, outside):
    x, a = local
    z, b = joint
    row = dict(fold=fold, joint_model=model, scored=len(y),
               spearman_all=spearmanr(x, z).statistic,
               spearman_unlinked=spearmanr(x[~y], z[~y]).statistic,
               spearman_linked=spearmanr(x[y], z[y]).statistic,
               linked_total=y.sum()+outside, linked_outside_scope=outside,
               linked_both_missed_total=((~a & ~b) & y).sum()+outside)
    for group, mask in [('linked', y), ('unlinked', ~y)]:
        for label, condition in [('both', a & b), ('local_only', a & ~b),
                                 ('joint_only', b & ~a), ('neither', ~a & ~b),
                                 ('union', a | b)]:
            row[f'{group}_{label}_in_scope'] = (condition & mask).sum()
    both = row['unlinked_both_in_scope']
    row.update(unlinked_jaccard=both/row['unlinked_union_in_scope'],
               share_of_local_unlinked_shared=both/(a & ~y).sum(),
               share_of_joint_unlinked_shared=both/(b & ~y).sum())
    return row


def main():
    assert __debug__
    symptoms = ["症状_发热", "症状_皮疹", "症状_关节肌肉痛"]
    df = pd.read_parquet(ROOT/"03_futian_baselines/00_shared_cohort_and_folds/共同评价数据.parquet",
                         columns=["row_index", "outer", "双热阳性", "建模候选", "就诊月份"]+symptoms)
    assert np.array_equal(df.row_index, np.arange(len(df)))
    y = df.双热阳性.to_numpy(bool)
    fold = df.outer.to_numpy()
    idx = np.load(ROOT/"04_score_and_parameter_transfer/intermediate/candidate_indices.npy")
    assert np.array_equal(np.sort(idx), np.flatnonzero(df.建模候选))
    scope = (df.就诊月份.between(7, 11) & df[symptoms].any(axis=1)).to_numpy()[idx]
    ix = idx[scope]
    assert (len(ix), y.sum(), y[ix].sum()) == (257383, 78, 77)
    prior = read(LR/"外层分折结果.csv")
    prior = prior[prior.使用范围.eq("7至11月__补充_发热或皮疹或关节肌肉痛") &
                  prior.提醒策略.eq("单独模型评分")].set_index("外层折", verify_integrity=True)
    a = read(A/"逐折权重与阈值.csv")
    a = a[a.入选].set_index(["外折", "方法"], verify_integrity=True)
    b = read(ROOT/"14_full_source/folds.csv").set_index(["fold", "method"], verify_integrity=True)
    old = {}
    for key, name in [('local', LOCAL), ('LR', JOINT)]:
        pred = np.load(A/(name+".npy"))
        old[key] = pred[ix]
        assert pred.sum() == old[key].sum()
    with np.load(ROOT/"14_full_source/internal/alerts.npz") as archive:
        assert np.array_equal(old['local'], archive['local'])
        old['joint'] = archive['joint']
    names = dict(local="Local_XGBoost", LR="Weighted_joint_LR", joint="Weighted_joint_XGBoost")
    rows, audit = [], []
    pooled = {k: (np.empty(len(ix)), np.zeros(len(ix), bool)) for k in names}
    assert np.isin(fold[ix], range(5)).all()
    for f in range(5):
        mask = fold[ix] == f
        test = ix[mask]
        eligible = scope[fold[idx] == f]
        alpha = float(prior.loc[f, "开发选择参数"])
        settings = b.loc[(f+1, 'joint')]
        with np.load(ROOT/f"06_local_tree_models/fold{f}_part3.npz") as t:
            assert np.array_equal(t['index'], idx[fold[idx] == f])
            local = t['XGBoost'][eligible].astype(np.float32)
        with np.load(B/f"internal/joint_{f}_3.npz") as t:
            joint = t[settings.model].astype(np.float32)
        lr = np.load(LR/f"fold{f}_param{alpha}_test.npy", mmap_mode="r")[test]
        assert a.loc[(f, LOCAL), '阈值'] == b.loc[(f+1, 'local'), 'threshold']
        for k, score, setting, threshold in [
            ('local', local, 'local', a.loc[(f, LOCAL), '阈值']),
            ('LR', lr, f'alpha_{alpha}', a.loc[(f, JOINT), '阈值']),
            ('joint', joint, settings.model, settings.threshold)]:
            assert score.shape == test.shape and np.isfinite(score).all()
            alert = score >= float(threshold)
            assert np.array_equal(alert, old[k][mask]), (f, k)
            pooled[k][0][mask], pooled[k][1][mask] = score, alert
            capture = (alert & y[test]).sum()
            if k != 'LR':
                ref = b.loc[(f+1, k)]
                assert (capture, alert.sum()) == (ref.capture, ref.alerts)
            audit.append(dict(fold=f+1, model=names[k], setting=setting, threshold=threshold,
                              cases=y[fold == f].sum(), captured=capture, alerts=alert.sum(),
                              unlinked_alerts=alert.sum()-capture, mismatches=0))
    nine = read(A/"合并结果.csv").set_index("方法")
    thirteen = read(ROOT/"14_full_source/summary.csv").set_index("method")
    for k, (_, p) in pooled.items():
        totals = ((p & y[ix]).sum(), p.sum())
        if k != 'joint':
            ref = nine.loc[LOCAL if k == 'local' else JOINT]
            assert totals == (ref.捕获数, ref.提醒次数)
        if k != 'LR':
            ref = thirteen.loc[k]
            assert totals == (ref.capture, ref.alerts)
        audit.append(dict(fold='Pooled', model=names[k], cases=y.sum(), captured=totals[0],
                          alerts=totals[1], unlinked_alerts=totals[1]-totals[0], mismatches=0))
    for f in [None, *range(5)]:
        mask = np.ones(len(ix), bool) if f is None else fold[ix] == f
        target = y[ix[mask]]
        outside = (y.sum() if f is None else y[fold == f].sum()) - target.sum()
        for k in ['LR', 'joint']:
            pairs = [tuple(v[mask] for v in pooled[key]) for key in ('local', k)]
            rows.append(compare('Pooled' if f is None else f+1, names[k], *pairs, target, outside))
    pd.DataFrame(audit).to_csv(OUT/"capture_check.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT/"complementarity.csv", index=False)


if __name__ == "__main__":
    main()
