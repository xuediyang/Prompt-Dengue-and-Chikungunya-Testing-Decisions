"""Supplement fixed predictions with paired inference; never refit or retune models.

Patient-group sufficient-statistic compression is exactly equivalent to drawing
the original patient groups. Only aggregate outputs are written to results.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT.parent
OUT = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(STUDY / '07_published_rule_benchmarks/scripts'))
from benchmark_rules import rules

B = 5000
SEED = 20261109
RAW_N = 4580466
METRICS = ['capture_difference_pp', 'ppv_difference_pp', 'alerts_difference_per_1000']
INPUTS = {}
AUDITS = []


def fingerprint(path):
    path = Path(path)
    INPUTS[str(path.relative_to(STUDY))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    values = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    out = np.empty_like(values)
    out[order] = values
    return out


def inference(obs, draws):
    assert np.isfinite(draws).all()
    q = np.quantile(draws, [.025, .975])
    centered = draws - obs
    p = min(1., 2 * min((np.sum(centered <= obs) + 1)/(len(draws)+1),
                        (np.sum(centered >= obs) + 1)/(len(draws)+1)))
    return dict(difference=float(obs), ci_low=float(2*obs-q[1]), ci_high=float(2*obs-q[0]),
                percentile_low=float(q[0]), percentile_high=float(q[1]), p_raw=float(p), B=len(draws))


def metrics(counts, model_index, burden_n, valid_n):
    alerts = counts[..., 2 + 2*model_index]
    captured = counts[..., 3 + 2*model_index]
    return np.stack([100*captured/counts[..., 1], 100*captured/alerts,
                     1000*alerts/counts[..., 0]*valid_n/burden_n], axis=-1)


def paired_counts(y, predictions, groups, strata, pairs, frame, burden_n, seed):
    """Conditional basic bootstrap intervals and centered approximate two-sided P.

    Raw-cohort burden uses the fixed retained/raw ratio, just as the previous
    analysis; missing-text raw rows have no simulated alerts and are not sampled.
    """
    y = np.asarray(y, bool)
    n = len(y)
    names = list(predictions)
    codes, keys = pd.factorize(groups, sort=False)
    assert (codes >= 0).all()
    ng = len(keys)
    first = np.flatnonzero(~pd.Series(codes).duplicated().to_numpy())
    strata = np.asarray(strata)
    gs = strata[first]
    assert np.array_equal(gs[codes], strata), 'A patient group crosses resampling strata'
    group = np.empty((ng, 2 + 2*len(names)), np.int64)
    group[:, 0] = np.bincount(codes, minlength=ng)
    group[:, 1] = np.bincount(codes, weights=y, minlength=ng)
    descriptions = []
    for i, name in enumerate(names):
        p = np.asarray(predictions[name], bool)
        assert p.shape == y.shape
        group[:, 2+2*i] = np.bincount(codes, weights=p, minlength=ng)
        group[:, 3+2*i] = np.bincount(codes, weights=p & y, minlength=ng)
        a, t = int(p.sum()), int((p & y).sum())
        descriptions.append(dict(frame=frame, strategy=name, n=n, cases=int(y.sum()), captured=t,
                                 alerts=a, sensitivity=t/y.sum(), ppv=t/a,
                                 alerts_per_1000=a/burden_n*1000))
    total = group.sum(axis=0)
    assert total[0] == n and total[1] == y.sum()
    compressed = []
    for s in np.unique(gs):
        pat, count = np.unique(group[gs == s], axis=0, return_counts=True)
        assert np.array_equal(count @ pat, group[gs == s].sum(axis=0))
        compressed.append((pat, count))
    observed = np.stack([metrics(total, names.index(a), burden_n, n)-metrics(total, names.index(b), burden_n, n)
                         for a, b in pairs])
    rng = np.random.default_rng(seed)
    draws = np.empty((B, len(pairs), 3))
    for j in range(0, B, 100):
        size = min(100, B-j)
        counts = sum(rng.multinomial(c.sum(), c/c.sum(), size=size) @ p for p, c in compressed)
        assert (counts[:, 1] > 0).all()
        for k, (a, b) in enumerate(pairs):
            draws[j:j+size, k] = metrics(counts, names.index(a), burden_n, n)-metrics(counts, names.index(b), burden_n, n)
    rows = []
    for k, (a, b) in enumerate(pairs):
        pa, pb = np.asarray(predictions[a], bool), np.asarray(predictions[b], bool)
        a_only = int((pa & ~pb & y).sum())
        b_only = int((~pa & pb & y).sum())
        exact = binomtest(a_only, a_only+b_only, .5).pvalue if a_only+b_only else 1.
        for m, name in enumerate(METRICS):
            rows.append(dict(frame=frame, strategy=a, comparator=b, metric=name,
                             case_strategy_only=a_only, case_comparator_only=b_only,
                             exact_case_mcnemar_p=exact if m == 0 else np.nan,
                             **inference(observed[k, m], draws[:, k, m])))
    result = pd.DataFrame(rows)
    result['p_holm_family'] = holm(result.p_raw)
    result['family_size'] = len(result)
    AUDITS.append(dict(frame=frame, n=n, cases=int(y.sum()), groups=ng,
                       case_groups=int((group[:, 1]>0).sum()), max_cases_per_group=int(group[:, 1].max()),
                       strata=len(compressed), compressed_patterns=sum(len(c) for _, c in compressed),
                       comparisons=len(pairs), hypothesis_count=len(result), seed=seed))
    print('Completed', frame, 'groups', ng, 'hypotheses', len(result), flush=True)
    return result, pd.DataFrame(descriptions)


def weighted_rank_metrics(y, score):
    """Prepare exact tie-aware ROC-AUC and average precision under group weights."""
    order = np.argsort(-score, kind='stable')
    ys = y[order]
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y)-1]
    def calculate(weights):
        w = weights[order]
        tp = np.cumsum(w*ys)[ends]
        fp = np.cumsum(w*(1-ys))[ends]
        pos, neg = tp[-1], fp[-1]
        assert pos > 0 and neg > 0
        recall = tp/pos
        ap = np.sum(np.diff(np.r_[0, recall]) * np.divide(tp, tp+fp, out=np.zeros_like(tp, float), where=(tp+fp)>0))
        auc = np.sum(np.diff(np.r_[0, fp/neg]) * (np.r_[0, recall[:-1]]+recall)/2)
        return np.array([auc, ap])
    return calculate


def hospital_discrimination(data, groups):
    names = ['logistic_regression', 'lightgbm', 'xgboost']
    y = data['logistic_regression']['双热阳性'].to_numpy(int)
    functions = [weighted_rank_metrics(y, data[name].score.to_numpy()) for name in names]
    values = np.stack([f(np.ones(len(y))) for f in functions])
    for i, name in enumerate(names):
        scores = data[name].score.to_numpy()
        assert np.allclose(values[i], [roc_auc_score(y, scores), average_precision_score(y, scores)])
    codes, keys = pd.factorize(groups, sort=False)
    ng = len(keys)
    rng = np.random.default_rng(SEED+20)
    draws = np.empty((B, 3, 2))
    for j in range(B):
        w = rng.multinomial(ng, np.full(ng, 1/ng))[codes]
        for i, f in enumerate(functions):
            draws[j, i] = f(w)
        if (j+1)%1000 == 0:
            print('Hospital AUC/AP bootstrap', j+1, '/', B, flush=True)
    rows = []
    for i in [1, 2]:
        for k, metric in enumerate(['AUROC_difference', 'average_precision_difference']):
            rows.append(dict(frame='Hospital_temporal_candidates', strategy=names[0], comparator=names[i], metric=metric,
                             **inference(values[0, k]-values[i, k], draws[:, 0, k]-draws[:, i, k])))
    return pd.DataFrame(rows)


def main():
    hdir = STUDY / '01_hospital_training/intermediate'
    bench = STUDY / '07_published_rule_benchmarks/intermediate'
    h = pd.read_parquet(fingerprint(bench/'hospital_temporal_features.parquet'))
    all_h = pd.read_pickle(fingerprint(hdir/'05_step2_all_with_rules.pkl'))
    assert all_h['访问唯一ID'].is_unique
    local = all_h.set_index('访问唯一ID').reindex(h.visit_key)
    assert local['双热阳性'].notna().all()
    available = local['严格本院患者键可用'].fillna(False)
    # Missing local identities are separate encounter units, never all one group.
    groups = np.where(available, 'patient:'+local['本院患者键'].astype(str), 'visit:'+h.visit_key.astype(str))
    institutions = local['医院代码'].fillna('missing_hospital').astype(str).to_numpy()
    saved = pd.read_pickle(fingerprint(hdir/'09_validation_predictions.pkl'))
    saved = saved.loc[saved['验证类型'].eq('split_time')]
    by_model = {name: d.set_index('访问唯一ID').reindex(h.loc[h.candidate, 'visit_key'])
                for name, d in saved.groupby('模型')}
    selected = (STUDY / '01_hospital_training/intermediate/09_selected_algorithm.txt').read_text().strip()
    own = by_model[selected]['最终策略提醒']
    hp = h.visit_key.map(own).fillna(False).to_numpy(bool)
    assert hp.any() and own.notna().all()
    rp, _ = rules(h)
    key = 'Hospital_' + selected
    preds = {key: hp, **rp}
    pairs = [(key, name) for name in rp]
    result, description = paired_counts(h.label, preds, groups, np.zeros(len(h), int), pairs,
                                        'Hospital_complete_temporal_cohort', len(h), SEED)
    result.to_csv(OUT/'benchmark_hospital_statistics.csv', index=False)
    description.to_csv(OUT/'benchmark_hospital_points.csv', index=False)
    # Institution-level bootstrap: sensitivity to dependence within hospitals.
    cluster, _ = paired_counts(h.label, preds, institutions, np.zeros(len(h), int), pairs,
                               'Hospital_institution_cluster_sensitivity', len(h), SEED+1)
    cluster.to_csv(OUT/'benchmark_hospital_institution_sensitivity.csv', index=False)
    candidate = h.candidate.to_numpy(bool)
    alg_preds = {name: d['最终策略提醒'].to_numpy(bool) for name, d in by_model.items()}
    for name, d in by_model.items():
        assert d['双热阳性'].notna().all()
        assert np.array_equal(d['双热阳性'].to_numpy(bool), h.loc[candidate, 'label'].to_numpy(bool))
    alg, points = paired_counts(h.loc[candidate, 'label'], alg_preds, groups[candidate],
                               np.zeros(candidate.sum(), int), [('logistic_regression', a) for a in ['lightgbm', 'xgboost']],
                               'Hospital_temporal_algorithms', int(candidate.sum()), SEED+2)
    disc = hospital_discrimination(by_model, groups[candidate])
    alg = pd.concat([alg, disc], ignore_index=True)
    alg['p_holm_family'] = holm(alg.p_raw)
    alg['family_size'] = len(alg)
    alg.to_csv(OUT/'hospital_algorithm_statistics.csv', index=False)
    points.to_csv(OUT/'hospital_algorithm_points.csv', index=False)
    del all_h, local, saved, by_model
    if '--hospital-only' in sys.argv:
        pd.DataFrame(AUDITS).to_csv(OUT/'hospital_resampling_audit.csv', index=False)
        return

    c = pd.read_parquet(fingerprint(bench/'community_features.parquet'))
    jointdir = STUDY/'05_joint_and_domain_augmentation/02_加权联合训练'
    joint = {f'{scope}_{rule}': np.load(fingerprint(jointdir/f'合并留出提醒_{scope}_{rule}.npy'))
             for scope in range(2) for rule in range(2)}
    cp, _ = rules(c)
    all_results = []
    for name, ours, restrict in [('Community_year_round_benchmarks', joint['0_0'], None),
                                 ('Community_targeted_full_cohort_benchmarks', joint['1_0'], None),
                                 ('Community_matched_targeted_benchmarks', joint['1_0'], c.targeted.to_numpy(bool))]:
        predictions = {'Joint_LR': ours, **{k: p if restrict is None else p & restrict for k, p in cp.items()}}
        r, p = paired_counts(c.label, predictions, c.patient_group, c.outer,
                              [('Joint_LR', k) for k in cp], name, RAW_N, SEED+3+len(all_results))
        r.to_csv(OUT/(name+'_statistics.csv'), index=False)
        p.to_csv(OUT/(name+'_points.csv'), index=False)
        all_results.append(r)
    scope_result, _ = paired_counts(c.label, {'Joint_targeted':joint['1_0'], 'Joint_year_round':joint['0_0']},
                                    c.patient_group, c.outer, [('Joint_targeted','Joint_year_round')],
                                    'Community_policy_change', RAW_N, SEED+5)
    scope_result.to_csv(OUT/'community_policy_change_statistics.csv', index=False)
    # Compare the focal joint model with all three fixed local algorithms, not
    # just the favorable comparator, under every existing alert policy.
    local_results = []
    for k in range(4):
        scores = np.load(fingerprint(STUDY/f'06_local_tree_models/社康留出提醒_{k}.npy'))
        preds = {'Joint_LR': joint[f'{k//2}_{k%2}'],
                 **{name:scores[i] for i, name in enumerate(['Local_LR','Local_LightGBM','Local_XGBoost'])}}
        r, _ = paired_counts(c.label, preds, c.patient_group, c.outer,
                              [('Joint_LR', key) for key in ['Local_LR','Local_LightGBM','Local_XGBoost']],
                              f'Community_local_algorithms_policy_{k}', RAW_N, SEED+10+k)
        local_results.append(r)
    local_results = pd.concat(local_results, ignore_index=True)
    local_results['p_holm_family'] = holm(local_results.p_raw)
    local_results['family_size'] = len(local_results)
    local_results.to_csv(OUT/'community_joint_vs_all_local_algorithms.csv', index=False)
    # The source cohort changed: rebuild the paired tests for every transfer
    # method. Never copy a previous effect estimate into the new results.
    transfer_dirs = {
        'Score_correction': STUDY/'04_score_and_parameter_transfer/02_少量修正项迁移',
        'Anchored_LR': STUDY/'04_score_and_parameter_transfer/03_医院参数锚定迁移',
        'Joint_LR': jointdir,
        'FEDA': STUDY/'05_joint_and_domain_augmentation/03_域特征增强',
    }
    methods = []
    for k in range(4):
        local = np.load(fingerprint(STUDY/f'06_local_tree_models/社康留出提醒_{k}.npy'))
        local_names = ['Local_LR', 'Local_LightGBM', 'Local_XGBoost', 'Local_foldwise_selection']
        local_preds = {n: local[i] for i,n in enumerate(local_names[:local.shape[0]])}
        transfer = {n: np.load(fingerprint(p/f'合并留出提醒_{k//2}_{k%2}.npy')) for n,p in transfer_dirs.items()}
        predictors = {**transfer, **local_preds}
        pairs = [(m,b) for m in transfer for b in local_preds]
        r, points = paired_counts(c.label, predictors, c.patient_group, c.outer, pairs,
                                  f'Community_transfer_policy_{k}', RAW_N, SEED+30+k)
        methods.append(r)
        points.to_csv(OUT/f'community_transfer_policy_{k}_points.csv', index=False)
    methods = pd.concat(methods, ignore_index=True)
    for _, idx in methods.groupby('comparator').groups.items():
        methods.loc[idx, 'p_holm_all_endpoints'] = holm(methods.loc[idx, 'p_raw'])
        methods.loc[idx, 'family_size'] = len(idx)
    methods.to_csv(OUT/'community_all_transfer_vs_local.csv', index=False)
    pd.DataFrame(AUDITS).to_csv(OUT/'resampling_unit_audit.csv', index=False)
    assert sum(a['cases'] == 78 for a in AUDITS) == 12
    for name, digest in INPUTS.items():
        assert hashlib.sha256((STUDY/name).read_bytes()).hexdigest() == digest
    (OUT/'verification.json').write_text(json.dumps(dict(B=B, seed=SEED, fixed_input_hashes=INPUTS,
        changed_models=False, threshold_search=False, all_input_hashes_unchanged=True,
        method='paired patient-group basic bootstrap, fold-stratified in community; centered approximate P; Holm families',
        limitations=['post hoc', 'conditional on fixed predictions', 'not a retraining bootstrap',
                     'local patient identifiers do not establish cross-institution identity',
                     'missing-text raw rows standardized using fixed retained/raw ratio']), indent=2))
    print('All outputs and unchanged input hashes verified.', flush=True)


if __name__ == '__main__':
    main()
