"""Check weighted metrics, compressed sampling and exported inference tables."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('paired', Path(__file__).with_name('01_paired_statistics.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
rng = np.random.default_rng(13)
for j in range(100):
    y = rng.integers(0, 2, 100)
    s = rng.integers(0, 12, 100)/12
    w = rng.integers(1, 8, 100)
    observed = module.weighted_rank_metrics(y, s)(w)
    expected = [roc_auc_score(y,s,sample_weight=w), average_precision_score(y,s,sample_weight=w)]
    assert np.allclose(observed, expected, atol=1e-12)
assert np.allclose(module.holm([.03,.01,.04]), [.06,.03,.06])
# Enumerate group multiplicities and compare the original and compressed counts.
group = np.array([[1,0,1,0],[1,0,1,0],[2,1,1,1]])
patterns, inverse = np.unique(group, axis=0, return_inverse=True)
for _ in range(100):
    multiplicity = rng.multinomial(len(group), np.full(len(group),1/len(group)))
    compressed = np.bincount(inverse,weights=multiplicity,minlength=len(patterns))
    assert np.array_equal(multiplicity @ group, compressed @ patterns)
files = list((ROOT/'results').glob('*.csv'))
tests = 0
for file in files:
    df = pd.read_csv(file)
    if 'p_raw' not in df.columns:
        continue
    assert df[['difference','ci_low','ci_high','p_raw','p_holm_family']].notna().all().all()
    assert (df.ci_low <= df.ci_high).all()
    assert df.p_raw.between(0,1).all() and df.p_holm_family.between(0,1).all()
    assert (df.p_holm_family >= df.p_raw-1e-12).all()
    assert df.B.eq(5000).all()
    tests += len(df)
audit = pd.read_csv(ROOT/'results/resampling_unit_audit.csv')
assert audit.loc[~audit.frame.eq('Hospital_institution_cluster_sensitivity'),'max_cases_per_group'].eq(1).all()
verification = json.loads((ROOT/'results/verification.json').read_text())
assert verification['all_input_hashes_unchanged'] and not verification['threshold_search']
output = dict(weighted_rank_tests=100, compressed_group_tests=100, holm_test=True,
              exported_new_hypotheses_checked=tests, input_hashes_unchanged=True,
              case_groups_unique_within_available_proxy=True)
(ROOT/'results/independent_checks.json').write_text(json.dumps(output,indent=2))
print(output)
