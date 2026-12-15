from common import *
from compare import evaluate
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--plans',default='ABC')
parser.add_argument('--folds',type=int,default=5)
args=parser.parse_args()
df,idx,c=data()
scope=c.scope.to_numpy(bool)
y=df.双热阳性.to_numpy(bool)
assert df.patient_group.notna().all() and df.groupby('patient_group').outer.nunique().max()==1
assert y.sum()==78
rows=[];diag=[];pred={}
def scores(f,k):
 x=np.zeros(len(idx),np.float32)
 lr={a:np.zeros_like(x) for a in [0.,.1,.5]}
 coverage=np.zeros(len(idx),int)
 for j in range(4):
  tr,va=split(c,f,j)
  assert not (tr&va).any()
  m=va&scope
  coverage[m]+=1
  if k=='A':
   with np.load(T/f'fold{f}_part{j}.npz') as saved:
    assert np.array_equal(saved['index'],idx[va])
    x[m]=saved['XGBoost'][scope[va]]
   field='development' if j<3 else 'test'
   for a in lr:
    lr[a][m]=np.load(H/f'02_加权联合训练/fold{f}_param{a}_{field}.npy',mmap_mode='r')[idx[m]]
  else:
   with np.load(file('tree',f,j)) as saved:x[m]=saved[k]
   with np.load(file('LR'+k,f,j)) as saved:
    for a in lr:
     lr[a][m]=saved[str(a)]
     it,grad=saved['diag'+str(a)]
     diag.append(dict(plan=k,fold=f+1,part=j+1,alpha=a,iterations=it,gradient=grad))
 assert np.array_equal(coverage,scope.astype(int))
 assert all(np.isfinite(z).all() and z[scope].max()>0 for z in [x,*lr.values()])
 return x,lr
for f in range(args.folds):
 dev=c.outer.ne(f).to_numpy(bool)
 train,test=scope&dev,scope&~dev
 count=y[df.outer.ne(f).to_numpy()].sum()
 assert df[df.outer!=f].groupby('patient_group')[f'inner_{f}'].nunique().max()==1
 for k in args.plans:
  x,lr=scores(f,k)
  res=evaluate((x[train],x[test]),{a:(z[train],z[test]) for a,z in lr.items()},y[idx[train]],count)
  for method,(a,((num,w),p,t)) in res.items():
   pred.setdefault((k,method),np.zeros(len(df),bool))[idx[test]]=p
   rows.append(dict(plan=k,method=method,fold=f+1,alpha=a,weight=w,threshold=t,development_alerts=num,cases=int(y.sum()-count),capture=int(y[idx[test]][p].sum()),alerts=int(p.sum())))
for m,label in [('transfer','迁移LR与本地XGBoost融合'),('joint','既有加权联合LR'),('XGB','本地XGBoost')]:
 if 'A' in args.plans:
  ref=np.load(R/f'09_fusion_and_sensitivity_analyses/01_分数融合/{label}.npy')
  assert np.array_equal(pred['A',m],ref&(df.outer.to_numpy()<args.folds))
summary=[];months=[]
for (k,m),p in pred.items():
 ref=pred['A',m]
 mask=df.outer.to_numpy()<args.folds
 n=y[mask].sum()
 alerts=int(p.sum());tp=int(y[p].sum())
 summary.append(dict(plan=k,method=m,capture=tp,cases=n,sensitivity=tp/n,alerts=alerts,PPV_pct=100*tp/alerts,alerts_per_case=alerts/tp,per_1000_raw=1000*alerts/4580466 if args.folds==5 else np.nan,dengue=int(df.病种[p].eq('登革热').sum()),chik=int(df.病种[p].eq('基孔肯雅热').sum()),lost_vs_A=int((ref&~p&y).sum()),gained_vs_A=int((p&~ref&y).sum())))
 for month in range(7,12):
  b=df.就诊月份.eq(month).to_numpy(bool)&mask
  months.append(dict(plan=k,method=m,month=month,cases=y[b].sum(),capture=y[b&p].sum(),alerts=p[b].sum()))
print(pd.DataFrame(summary).to_string(index=False),flush=True)
if args.plans!='ABC' or args.folds!=5:sys.exit(0)
assert len(diag)==120 and len(rows)==75
def write(table,name):
 pd.DataFrame(table).to_csv(O/(name+'.csv'),index=False,mode='x',encoding='utf-8-sig')
write(summary,'summary');write(rows,'folds');write(months,'months');write(diag,'convergence')
# Paired patient-group bootstrap, stratified by outer fold; condition on the held-out predictions.
rng=np.random.default_rng(20261213)
ci=[]
for m in ('transfer','XGB','joint'):
 for a,b in [('A','B'),('A','C'),('B','C')]:
  u,v=pred[a,m],pred[b,m]
  draws=np.zeros((5000,5))
  for f in range(5):
   q=df.outer.to_numpy()==f
   g=pd.DataFrame(dict(y=y[q],a=u[q],b=v[q],ta=(y&u)[q],tb=(y&v)[q]),dtype=int).groupby(df.patient_group.to_numpy()[q]).sum()
   freqs=g.value_counts()
   draws+=rng.multinomial(len(g),freqs.to_numpy()/len(g),size=len(draws))@freqs.index.to_frame(index=False).to_numpy()
  def diff(n,r,s,x,z):return np.array([100*(z-x)/n,s-r,100*(z/s-x/r)])
  obs=diff(y.sum(),u.sum(),v.sum(),y[u].sum(),y[v].sum())
  delta=diff(*draws.T)-obs[:,None]
  lo,hi=obs-np.quantile(delta,.975,axis=1),obs-np.quantile(delta,.025,axis=1)
  for i,label in enumerate(['capture_pp','alerts','PPV_pp']):
   ci.append(dict(method=m,contrast=b+'-'+a,metric=label,estimate=obs[i],lower=lo[i],upper=hi[i]))
write(ci,'paired_intervals')
