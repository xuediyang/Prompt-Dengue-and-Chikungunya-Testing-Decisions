from pathlib import Path
import numpy as np,pandas as pd,joblib,sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'10_temporal_sensitivity'))
from hospital import prepare_structured_matrix,H,sparse
df=pd.read_pickle(H/'intermediate/08_feature_table.pkl')
t=df.就诊日期时间
val=df[(t>='2025-09-01')&(t<'2025-10-11')]
te=df[t>='2025-10-11']
p=joblib.load(O/'main/research_candidate.joblib')
assert not p['clinical_readiness']
r=pd.read_csv(O/'main/results.csv',float_precision='round_trip')
z=np.load(O/'main/internal.npz')
for d,saved in [(val,z['valid_predictions'][-1]),(te,z['xgboost'])]:
 num=prepare_structured_matrix(d,p['structured_cols'],p['scaler'].impute_values_)
 x=sparse.hstack([p['vectorizer'].transform(d.合并文本_建模.fillna('')),p['scaler'].transform(num)],format='csr')
 s=p['model'].predict_proba(x)[:,1]
 assert np.array_equal(s,saved)
 alert=d.硬规则保护.to_numpy(bool)|(s.astype(float)>=p['threshold'])
 print(len(d),alert.sum(),d.双热阳性[alert].sum())
assert alert.sum()==10467 and d.双热阳性[alert].sum()==344
old=pd.read_csv(O.parent/'10_temporal_sensitivity/converged/01_hospital_and_calendar.csv')
for row in old[old.calendar].itertuples():
 x=r[(r.method=='grid')&(r.model==('LR' if row.algorithm=='logistic_regression' else row.algorithm))].iloc[0]
 assert x.capture==row.capture and x.alerts==row.alerts and x.val_alerts==row.val_alerts and abs(x.threshold-row.threshold)<1e-13
# Re-select on each patient-cluster bootstrap validation sample. All fitted models fixed.
keys=val.本院患者键.astype(str).where(val.严格本院患者键可用.astype(bool),'single_'+val.访问唯一ID.astype(str))
ids,unique=pd.factorize(keys)
assert ids.min()>=0
rng=np.random.default_rng(20261213)
hard=val.硬规则保护.to_numpy(bool)
masks=[val.病例来源病种.eq(k).to_numpy() for k in ['登革热','基孔肯雅热']]
scores=z['valid_predictions'][1:]
names=z['names'][1:]
orders=np.argsort(scores,axis=1)
N=3000
rows=[]
for i in range(N):
 w=np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))[ids]
 opts=[]
 for name,score,order in zip(names,scores,orders):
  cutoff=1.
  for mask in masks:
   need=(95*w[mask].sum()+99)//100-w[hard&mask].sum()
   if need>0:
    ix=order[::-1];ix=ix[(mask&~hard)[ix]]
    cutoff=min(cutoff,score[ix[np.searchsorted(np.cumsum(w[ix]),need)]])
  rank=np.linspace(.01,.99,199)*(w.sum()-1)
  below=rank.astype(int);cdf=np.cumsum(w[order])
  a=score[order[np.searchsorted(cdf,below,side='right')]]
  b=score[order[np.searchsorted(cdf,np.ceil(rank).astype(int),side='right')]]
  grid=a+(b-a)*(rank-below)
  h=grid[grid<=cutoff].max(initial=-np.inf)
  opts.append(w[hard|(score>=h)].sum())
 rows.append(opts)
x=np.array(rows)
win=x==x.min(axis=1)[:,None]
wins=np.sum(win/win.sum(axis=1)[:,None],axis=0)/N
report=pd.DataFrame({'model':names,'selection_share_split_ties':wins,'sole_winner':(win&(win.sum(axis=1)[:,None]==1)).sum(axis=0),'tied_first':(win&(win.sum(axis=1)[:,None]>1)).sum(axis=0)})
print(report.to_string(index=False))
report.to_csv(O/'validation_stability.csv',index=False,mode='x')

