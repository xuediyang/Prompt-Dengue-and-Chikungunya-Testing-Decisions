from pathlib import Path
import numpy as np,pandas as pd
from compare import evaluate,blend
from weighted_import import COMMON
O=Path(__file__).resolve().parent
R=O.parent
d=pd.read_parquet(COMMON/'共同评价数据.parquet',columns=['outer','patient_group','双热阳性','病种','建模候选','就诊月份','症状_发热','症状_皮疹','症状_关节肌肉痛']+[f'inner_{i}' for i in range(5)])
gate=d.建模候选.to_numpy(bool)
scope=gate&d.就诊月份.between(7,11).to_numpy(bool)&d[['症状_发热','症状_皮疹','症状_关节肌肉痛']].any(axis=1).to_numpy(bool)
y=d.双热阳性.to_numpy(bool)
o=d.outer.to_numpy()
J=R/'05_joint_and_domain_augmentation/02_加权联合训练'
pred={}
rows=[]
for f in range(5):
 di,ti=[np.flatnonzero(scope&m) for m in (o!=f,o==f)]
 xs=np.full(len(d),np.nan,np.float32)
 for j in range(4):
  with np.load(R/f'06_local_tree_models/fold{f}_part{j}.npz') as data:
   ix=data['index']
   m=(o!=f)&(d[f'inner_{f}'].to_numpy()==j) if j<3 else o==f
   assert np.array_equal(np.sort(ix),np.flatnonzero(gate&m))
   xs[ix]=data['XGBoost']
 x=xs[di],xs[ti]
 lr={a:[np.load(J/f'fold{f}_param{a}_{phase}.npy',mmap_mode='r')[idx] for phase,idx in [('development',di),('test',ti)]] for a in (0.,.1,.5)}
 assert all(np.isfinite(u).all() and np.max(u)>0 for pair in [x,*lr.values()] for u in pair)
 n=y[o!=f].sum()
 results=evaluate(x,lr,y[di],n)
 w=results['transfer'][1][0][1]
 results['fixed_weight_zero']=(0,blend(x,lr[0],y[di],n,[w]))
 for name,(a,((count,weight),alerts,t)) in results.items():
  pred.setdefault(name,np.zeros(len(d),bool))[ti]=alerts
  rows.append(dict(fold=f+1,method=name,alpha=a,weight=weight,threshold=t,dev_alerts=count,cases=y[o==f].sum(),capture=y[ti][alerts].sum(),alerts=alerts.sum()))
for name,label in [('XGB','本地XGBoost'),('joint','既有加权联合LR'),('transfer','迁移LR与本地XGBoost融合')]:
 assert np.array_equal(pred[name],np.load(R/f'09_fusion_and_sensitivity_analyses/01_分数融合/{label}.npy'))
pd.DataFrame(rows).to_csv(O/'02_folds.csv',index=False,mode='x')
s=[]
for name,p in pred.items():
 s.append(dict(method=name,cases=y.sum(),capture=y[p].sum(),alerts=p.sum(),PPV=y[p].mean(),dengue=(d.病种[p]=='登革热').sum(),chik=(d.病种[p]=='基孔肯雅热').sum(),shared=(p&y&pred['transfer']).sum()))
print(pd.DataFrame(s))
pd.DataFrame(s).to_csv(O/'02_ablation.csv',index=False,mode='x')
# Grouped bootstrap compressed by identical event count vectors, conditional on predictions.
rng=np.random.default_rng(20261213)
B=5000
for ref in ('blend0','fixed_weight_zero'):
 a=pred['transfer'];b=pred[ref]
 sums=np.zeros((B,5))
 for f in range(5):
  m=o==f
  g=pd.DataFrame(dict(y=y[m],a=a[m],b=b[m],ta=(y&a)[m],tb=(y&b)[m]),dtype=int).groupby(d.patient_group.to_numpy()[m],dropna=False).sum()
  freqs=g.value_counts()
  vals=freqs.index.to_frame(index=False).to_numpy()
  sums+=rng.multinomial(len(g),freqs.to_numpy()/len(g),size=B)@vals
 def diff(Y,A,B,X,Z):return np.array([100*(X-Z)/Y,A-B,100*(X/A-Z/B)])
 obs=diff(y.sum(),a.sum(),b.sum(),y[a].sum(),y[b].sum())
 delta=diff(*sums.T)-obs[:,None]
 lo,hi=obs-np.quantile(delta,.975,axis=1),obs-np.quantile(delta,.025,axis=1)
 res=pd.DataFrame(dict(metric=['capture_pp','alerts','PPV_pp'],estimate=obs,low=lo,high=hi))
 print(ref,res)
 res.to_csv(O/f'02_CI_vs_{ref}.csv',index=False,mode='x')
