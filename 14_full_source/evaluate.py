from shared import *
from scipy.special import expit
from pathlib import Path
import math
df,idx,c=data()
scope=c.scope.to_numpy(bool)
Y=df.双热阳性.to_numpy(bool)
out=df.outer.to_numpy()
assert Y.sum()==78 and df.patient_group.notna().all() and df.groupby('patient_group').outer.nunique().max()==1
ref=R/'09_fusion_and_sensitivity_analyses/01_分数融合'
local_old=np.load(ref/'本地XGBoost.npy')
lr_old=np.load(ref/'迁移LR与本地XGBoost融合.npy')
stored=np.load(W/'hospital.npz')
threshold=float(stored['threshold'])
hs=stored['score']
fams=sys.argv[1:] or ['continue','residual','joint','domain']
assert all(m in ['continue','residual','joint','domain'] for m in fams)
counts={};logs=[];tuning=[]
for f in range(5):
 dev,te=split(c,f,3)
 di,ti=dev&scope,te&scope
 v=Y[idx[di]]
 n=int(Y[out!=f].sum())
 assert df.loc[out!=f].groupby('patient_group')[f'inner_{f}'].nunique().max()==1
 scores={'local':np.zeros(len(c),np.float32),'hospital':hs}
 check=np.zeros(len(c),int)
 for j in range(4):
  tr,va=split(c,f,j)
  q=va&scope
  check[q]+=1
  with np.load(T/f'fold{f}_part{j}.npz') as t:
   assert np.array_equal(t['index'],idx[va])
   scores['local'][q]=t['XGBoost'][scope[va]]
  kinds=set('reuse' if s in ('continue','residual') else s for s in fams)
  for k in kinds:
   with np.load((W if k=='reuse' else R/'13_joint_trees/internal')/f'{k}_{f}_{j}.npz') as m:
    for key in m.files:
     scores.setdefault(key,np.zeros(len(c),np.float32))[q]=m[key]
 assert np.array_equal(check,scope.astype(int))
 pairs={k:(a[di],a[ti]) for k,a in scores.items()}
 x=pairs['local']
 def record(name,key,pred,th,w,devnum):
  assert not np.isnan(th)
  counts.setdefault(name,np.zeros(len(df),bool))[idx[ti]]=pred
  logs.append(dict(fold=f+1,method=name,model=key,transfer_fraction=w,threshold=th,dev_alerts=devnum,dev_cases=n,test_cases=int(Y[out==f].sum()),capture=int(Y[idx[ti]][pred].sum()),alerts=int(pred.sum())))
 record('direct','hospital',hs[ti].astype(float)>=threshold,threshold,1,int((hs[di].astype(float)>=threshold).sum()))
 for method,key in [('local','local'),('retune','hospital')]:
  (num,w),p,t=pick(*pairs[key],v,n,int(method!='local'))
  record(method,key,p,t,w,num)
 assert np.array_equal(counts['local'][out==f],local_old[out==f])
 # Select standalone hyperparameters before rank fusion. Test labels do not enter selection.
 for family in ['hospital']+fams:
  choices=[]
  for key,values in pairs.items():
   if key.split('_')[0]!=family:continue
   (num,_),p,t=pick(*values,v,n,1)
   tp=int((v&(values[0]>=t)).sum())
   assert tp>=math.ceil(.9*n)
   tuning.append(dict(fold=f+1,setting=key,threshold=t,alerts=num,capture=tp,cases=n))
   choices.append((num,key,p,t))
  num,key,p,t=min(choices,key=lambda r:r[:2])
  if family!='hospital':record(family,key,p,t,1,num)
  (num,w),p,t=blend(x,pairs[key],v,n)
  record(family+'_fusion',key,p,t,w,num)
counts['LR_fusion']=lr_old
months=[];rows=[]
for name,p in counts.items():
 assert not p[~df.建模候选.to_numpy(bool)].any() and not p[idx[~scope]].any()
 cap=int(Y[p].sum());alerts=int(p.sum())
 rows.append(dict(method=name,capture=cap,cases=78,passes=cap>=71,alerts=alerts,sensitivity=cap/78,PPV_pct=100*cap/alerts,alerts_per_case=alerts/max(1,cap),per_1000_active=1000*alerts/1894567,per_1000_raw=1000*alerts/4580466,dengue=(df.病种[p]=='登革热').sum(),chik=(df.病种[p]=='基孔肯雅热').sum(),lost_vs_LR=(lr_old&Y&~p).sum(),gained_vs_LR=(p&Y&~lr_old).sum()))
 for i in range(7,12):
  mask=df.就诊月份.eq(i).to_numpy(bool)
  months.append(dict(month=i,method=name,capture=(mask&p&Y).sum(),cases=(mask&Y).sum(),alerts=(mask&p).sum()))
summary=pd.DataFrame(rows).sort_values(['passes','alerts'],ascending=[False,True])
print(summary.to_string(index=False),flush=True)
if sys.argv[1:]:sys.exit()
assert len(logs)==60 and len(tuning)==80
for table,name in [(summary,'summary'),(logs,'folds'),(months,'months'),(tuning,'development')]:
 pd.DataFrame(table).to_csv(O/(name+'.csv'),index=False,mode='x',encoding='utf-8-sig')
save(W/'alerts.npz',**{k:p[idx[scope]] for k,p in counts.items()})
