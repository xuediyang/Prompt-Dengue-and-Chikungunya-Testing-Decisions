from pathlib import Path
import sys,json,joblib,warnings,hashlib,os
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'10_temporal_sensitivity'))
from hospital import build_xy,fit_algorithm,H
I=H/'intermediate'
d=pd.read_pickle(I/'08_feature_table.pkl')
raw=pd.read_pickle(I/'05_step2_all_with_rules.pkl')
pack=joblib.load(H/'models/double_fever_screening_model.joblib')
cols=json.loads((I/'08_feature_metadata.json').read_text())['structured_feature_cols']
assert cols==pack['structured_cols']
assert set(raw.loc[raw.第一层通过&~raw.第二层排除,'访问唯一ID'])==set(d.访问唯一ID)
assert d.访问唯一ID.is_unique and not d.就诊日期时间.isna().any()
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for duplicate in H.glob('登*/double_fever_screening_model.joblib'):
 assert digest(H/'models/double_fever_screening_model.joblib')==digest(duplicate)
mode=sys.argv[1]
out=O/mode
out.mkdir(exist_ok=False)
t=d.就诊日期时间
if mode=='legacy':
 tr=d[d.split_time=='train'];v=d[d.split_time=='valid'];te=v
 assert tr.就诊日期时间.max()<v.就诊日期时间.min()
 base=raw[raw.就诊日期时间>t.quantile(.75)]
 prev=pd.read_pickle(I/'09_validation_predictions.pkl')
 prev=prev[prev.验证类型=='split_time']
elif mode=='full':
 tr=d;v=d;te=d
else:
 cut='2025-09-01' if mode=='main' else mode
 tr=d[t<cut];v=d[(t>=cut)&(t<'2025-10-11')];te=d[t>='2025-10-11']
 base=raw[raw.就诊日期时间>='2025-10-11']
 assert len(tr)+len(v)+len(te)==len(d)
 assert not set(tr.访问唯一ID)&set(te.访问唯一ID)
a,b,vec,scaler=build_xy(tr,pd.concat([v,te]),cols)
y=tr.双热阳性.to_numpy(int)
print(mode,len(tr),len(v),len(te),flush=True)
def audit_fit(m):
 p=m.predict_proba(a)[:,1]
 w=len(y)/(2*np.bincount(y)[y])
 r=(p-y)*w
 g=np.r_[a.T@r+m.coef_[0],r.sum()]/len(y)
 z=m.decision_function(a)
 return dict(iterations=int(m.n_iter_[0]),gradient=float(abs(g).max()),loss=float((w@(np.logaddexp(0,z)-y*z)+.5*(m.coef_[0]@m.coef_[0]))/len(y)))
def masks(data):
 return [(data.病例来源病种==name).to_numpy() for name in ['登革热','基孔肯雅热']]
def measure(data,p):
 D,C=masks(data)
 return dict(alerts=int(p.sum()),d=int(p[D].sum()),c=int(p[C].sum()),nd=int(D.sum()),nc=int(C.sum()))
def select(s,data):
 h=data.硬规则保护.to_numpy(bool)
 thresholds=[]
 for mask in masks(data):
  k=(95*int(mask.sum())+99)//100-int((h&mask).sum())
  thresholds.append(float(np.sort(s[mask&~h])[-k]) if k>0 else 1.)
 exact=min(thresholds)
 grid=np.unique(np.quantile(s,np.linspace(.01,.99,199)))
 choices=[]
 for th in grid:
  m=measure(data,h|(s>=th))
  if m['d']*100>=95*m['nd'] and m['c']*100>=95*m['nc']:choices.append((m['alerts'],th))
 return dict(grid=float(min(choices)[1]),exact=exact)
reports=[];rows=[];models={};scores={}
for name in (['SAGA','LR'] if mode=='full' else (['SAGA','LR','lightgbm','xgboost'] if mode in ['legacy','main'] else ['LR','lightgbm','xgboost'])):
 with warnings.catch_warnings(record=True) as warns:
  warnings.simplefilter('always',ConvergenceWarning)
  if name=='LR':
   m=LogisticRegression(solver='lbfgs',class_weight='balanced',max_iter=5000,tol=1e-8).fit(a,y)
  else:m=fit_algorithm('logistic_regression' if name=='SAGA' else name,a,y)
  assert m is not None
  z=m.predict_proba(b)[:,1]
  info=dict(model=name,warning=any(issubclass(u.category,ConvergenceWarning) for u in warns))
 if name in ('SAGA','LR'): info.update(audit_fit(m))
 if mode=='full':
  assert pack['vectorizer'].vocabulary_==vec.vocabulary_ and np.allclose(scaler.scale_,pack['scaler'].scale_)
  info['coef_diff_export']=float(abs(m.coef_-pack['model'].coef_).max())
  info['intercept_diff_export']=float(abs(m.intercept_-pack['model'].intercept_).max())
  if name=='SAGA':assert info['coef_diff_export']<1e-8 and info['intercept_diff_export']<1e-8
 if mode=='legacy' and name!='LR':
  saved=prev[prev.模型==('logistic_regression' if name=='SAGA' else name)].set_index('访问唯一ID').loc[v.访问唯一ID]
  info['score_diff']=float(abs(z[:len(v)]-saved.score.to_numpy()).max())
  assert info['score_diff']<1e-6
 reports.append(info);print(info,flush=True)
 if mode=='full':continue
 assert name=='SAGA' or not info['warning']
 models[name]=m
 s=z[:len(v)];scores[name]=z[len(v):]
 opts=select(s,v)
 if mode=='legacy' and name=='SAGA':opts['export_cutoff']=pack['threshold']
 for method,h in opts.items():
  u=measure(v,v.硬规则保护.to_numpy(bool)|(s>=h))
  rows.append(dict(method=method,model=name,threshold=h,valid_AP=average_precision_score(v.双热阳性,s),**{'val_'+k:j for k,j in u.items()}))
 print(name,opts,flush=True)
pd.DataFrame(reports).to_csv(out/'fits.csv',index=False)
if mode=='full':sys.exit()
for method in ['grid','exact']:
 eligible=[r for r in rows if r['method']==method and r['model']!='SAGA']
 best=min(eligible,key=lambda r:(r['val_alerts'],-r['valid_AP']))
 best['winner']=True
 if mode=='main' and method=='grid':
  name=best['model']
  bundle=dict(model=models[name],vectorizer=vec,scaler=scaler,structured_cols=cols,threshold=best['threshold'],algorithm=name,clinical_readiness=False,research_only=True,policy='candidate hard rule OR score >= threshold',training_end_exclusive='2025-09-01',validation_end_exclusive='2025-10-11')
  joblib.dump(bundle,out/'research_candidate.joblib')
  check=joblib.load(out/'research_candidate.joblib')
  assert np.array_equal(check['model'].predict_proba(b[len(v):])[:,1],scores[name])
for r in rows:
 s=scores[r['model']]
 hard=te.硬规则保护.to_numpy(bool)
 pure=s>=r['threshold'];p=pure|hard
 u=measure(te,p)
 assert u['d']+u['c']==te.双热阳性[p].sum()
 r.update(u,AUROC=roc_auc_score(te.双热阳性,s),AP=average_precision_score(te.双热阳性,s),test_candidates=len(te),full_visits=len(base),full_cases=base.双热阳性.sum(),capture=u['d']+u['c'],rule_extra_alerts=(hard&~pure).sum(),rule_extra_cases=te.双热阳性[hard&~pure].sum(),PPV=te.双热阳性[p].sum()/p.sum())
pd.DataFrame(rows).fillna({'winner':False}).to_csv(out/'results.csv',index=False)
pd.DataFrame([dict(group=k,visits=len(x),cases=x.双热阳性.sum(),d=masks(x)[0].sum(),c=masks(x)[1].sum()) for k,x in [('train',tr),('validation',v),('test',te),('all_test',base)]]).to_csv(out/'sample.csv',index=False)
np.savez(out/'internal.npz',**scores,valid_predictions=np.stack([m.predict_proba(b[:len(v)])[:,1] for m in models.values()]),names=np.array(list(models)))

