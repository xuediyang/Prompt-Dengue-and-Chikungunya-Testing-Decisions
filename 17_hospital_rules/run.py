"""Local aggregate analysis. Run with python -B."""
import ast
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MAIN = ROOT / "12_hospital_temporal/main"
RULE = ROOT / "07_published_rule_benchmarks/scripts"
sys.path[:0] = [str(RULE), str(ROOT / "10_temporal_sensitivity")]
from hospital import prepare_structured_matrix, H
from benchmark_rules import FIELDS, extract, rules


def functions(path, names, constants=()):
    # Skip original entry points and output directory initialization.
    nodes = [n for n in ast.parse(path.read_text()).body
             if (isinstance(n, ast.FunctionDef) and n.name in names)
             or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in constants)]
    ns = globals().copy()
    exec(compile(ast.Module(nodes, []), str(path), 'exec'), ns)
    return ns


point = functions(RULE/'02_compare_strategies.py', ['wilson', 'metrics'])['metrics']
stats = functions(next(ROOT.glob('08_*/scripts/01_paired_statistics.py')),
                  ['holm','inference','metrics','paired_counts'], ['AUDITS','SEED','METRICS','B'])
pattern = functions(ROOT/'study_audit.py', [], ['PATTERN'])['PATTERN']
bundle = joblib.load(MAIN/'research_candidate.joblib')
assert bundle['algorithm'] == 'xgboost'
start, end = bundle['training_end_exclusive'], bundle['validation_end_exclusive']
assert (start, end) == ('2025-09-01','2025-10-11')
d = pd.read_pickle(H/'intermediate/08_feature_table.pkl')
raw = pd.read_pickle(H/'intermediate/05_step2_all_with_rules.pkl')
key = '访问唯一ID'
assert raw[key].is_unique and d[key].is_unique
t = d.就诊日期时间
tr, val, te = d[t < start], d[(t >= start) & (t < end)], d[t >= end]
base = raw[raw.就诊日期时间 >= end].reset_index(drop=True)
n = len(base)
cand = (base.第一层通过 & ~base.第二层排除).to_numpy(bool)
assert (len(tr), len(val), len(te), n) == (30468,7805,13415,38933)
idx = pd.Index(base[key]).get_indexer(te[key])
assert np.array_equal(np.sort(idx), np.flatnonzero(cand))
y = base.双热阳性.to_numpy(bool)
assert np.array_equal(y[idx], te.双热阳性) and y.sum() == 370 and y[idx].sum() == 349
sc = bundle['scaler']
structured = sc.transform(prepare_structured_matrix(te,bundle['structured_cols'],sc.impute_values_))
text = te.合并文本_建模.fillna('')
clean = text.str.replace(pattern,'',regex=True)
hard = te.硬规则保护.to_numpy(bool)
threshold = bundle['threshold']


def score(notes):
    x = sparse.hstack([bundle['vectorizer'].transform(notes), structured]).tocsr()
    s = bundle['model'].predict_proba(x)[:,1]
    p = np.zeros(n,bool)
    p[idx] = hard | (s >= threshold)
    return s,p


s,p = score(text)
with np.load(MAIN/'internal.npz') as ref:
    assert np.array_equal(s,ref['xgboost'])
winner = pd.read_csv(MAIN/'results.csv').query("model == 'xgboost' and method == 'grid'").iloc[0]
assert np.isclose(threshold,winner.threshold) and (p.sum(),p[y].sum()) == (winner.alerts,winner.capture)
z,q = score(clean)
affected = text.ne(clean).to_numpy()
assert np.array_equal(z[~affected],s[~affected])
rows = []
for name,a,b in [('original',s,p),('removed',z,q)]:
    rows.append(dict(version=name, threshold=threshold, candidates=len(te), candidate_cases=y[idx].sum(),
                     candidate_auroc=roc_auc_score(y[idx],a),candidate_ap=average_precision_score(y[idx],a),
                     visits=n,cases=y.sum(),alerts=b.sum(),captured=b[y].sum(),sensitivity=b[y].mean(),
                     ppv=y[b].mean(),alerts_per_1000=b.mean()*1000))
pd.DataFrame(rows).to_csv(OUT/'text_sensitivity.csv',index=False)
pd.DataFrame([dict(notes_changed=affected.sum(),case_notes_changed=affected[y[idx]].sum(),
                   scores_changed=(s!=z).sum(),max_absolute_change=abs(s-z).max(),
                   score_threshold_flips=((s>=threshold)!=(z>=threshold)).sum(),
                   alerts_lost=(p&~q).sum(),alerts_gained=(q&~p).sum(),
                   captures_lost=(p&~q&y).sum(),captures_gained=(q&~p&y).sum())]).to_csv(OUT/'text_changes.csv',index=False)

available = raw.严格本院患者键可用.fillna(False).astype(bool)
assert raw.loc[available,'本院患者键'].notna().all()
keys = raw.本院患者键.astype(str).where(available)
lookup = pd.Series(keys.to_numpy(),index=raw[key])
test = base[key].map(lookup)
groups = np.where(test.notna(),'patient:'+test,'visit:'+base[key].astype(str))
overlap = []
for source,train,valid in [('model_candidates',tr,val),
                           ('all_visits',raw[raw.就诊日期时间<start],raw[(raw.就诊日期时间>=start)&(raw.就诊日期时间<end)])]:
    a,b = [set(x[key].map(lookup).dropna()) for x in (train,valid)]
    for target,mask in [('all_test',np.ones(n,bool)),('test_candidates',cand)]:
        for period,pool in [('train',a),('validation',b),('either',a|b),('both',a&b)]:
            hit = mask & test.isin(pool).to_numpy()
            overlap.append(dict(source=source,target=target,period=period,prior_keys=len(pool),
                                visits=mask.sum(),missing_key_visits=test[mask].isna().sum(),
                                test_keys=test[mask].nunique(),shared_keys=test[hit].nunique(),
                                shared_visits=hit.sum(),shared_cases=y[hit].sum(),shared_captured=p[hit&y].sum()))
pd.DataFrame(overlap).to_csv(OUT/'key_overlap.csv',index=False)
h = pd.DataFrame([extract(x) for x in base.合并文本_建模.fillna('')],columns=FIELDS)
h['label'] = y
h['disease'] = base.病例来源病种
points = []
for mapping in ['strict','broad']:
    rp,_ = rules(h,broad=mapping=='broad')
    preds = {'XGBoost':p,**rp}
    for name,pred in preds.items():
        for outcome,label in [('Either','Either'),('Dengue','登革热'),('Chikungunya','基孔肯雅热')]:
            row = point(h,pred,'Hospital','Full_test',mapping,name,n,label)
            row['outcome'] = outcome
            points.append(row)
    result,_ = stats['paired_counts'](y,preds,groups,np.zeros(n,int),[('XGBoost',k) for k in rp],
                                      'Hospital_'+mapping,n,stats['SEED'])
    result.to_csv(OUT/f'paired_{mapping}.csv',index=False)
pd.DataFrame(points).to_csv(OUT/'performance.csv',index=False)
pd.DataFrame(stats['AUDITS']).to_csv(OUT/'bootstrap_audit.csv',index=False)
