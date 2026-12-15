from shared import *
import importlib.util
spec=importlib.util.spec_from_file_location('oldstats',R/'08_paired_statistics/scripts/01_paired_statistics.py')
stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats)
df,idx,c=data()
keys=idx[c.scope.to_numpy(bool)]
p={}
with np.load(W/'alerts.npz') as z:
 for k in z.files:
  p[k]=np.zeros(len(df),bool)
  p[k][keys]=z[k]
refs=['local','LR_fusion']
pairs=[(k,r) for k in p if k not in refs for r in refs]
assert len(pairs)==22
res,_=stats.paired_counts(df.双热阳性.to_numpy(bool),p,df.patient_group,df.outer,pairs,'Futian_score_only',4580466,20261213)
assert len(res)==66
res.to_csv(O/'paired.csv',index=False,mode='x',encoding='utf-8-sig')
print(res[res.metric=='ppv_difference_pp'][['strategy','comparator','difference','ci_low','ci_high','p_holm_family']].to_string(index=False))
