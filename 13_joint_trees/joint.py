from shared import *
import xgboost as xgb,gc,time
from scipy import sparse
df,idx,c=data()
del df
y=c.双热阳性.to_numpy(int)
ys=np.load(H/'intermediate/hospital_source_labels.npy').astype(int)
xs=sparse.load_npz(H/'intermediate/hospital_source_features.npz').astype(np.float32)
xt=sparse.load_npz(S/'hospital_features.npz').astype(np.float32)
assert xs.shape==(51688,6019) and ys.sum()==1791 and xt.shape==(len(idx),6019)
assert np.allclose(xt[:,-1].toarray().ravel(),c.流行季)
def weights(labels):
 return .5/np.bincount(labels)[labels]
def fit(f,j,tr,va,task):
 begin=time.time()
 u=xt[tr];test=xt[va]
 if task=='domain':
  # Sparse feature copies: [shared, hospital, Futian].
  def aug(a,source):
   zero=sparse.csr_matrix(a.shape,dtype=np.float32)
   return sparse.hstack([a,a,zero] if source else [a,zero,a],format='csr')
  x=sparse.vstack([aug(xs,True),aug(u,False)],format='csr')
  test=aug(test,False)
 else:
  x=sparse.vstack([xs,u],format='csr')
 del u
 Y=np.r_[ys,y[tr]]
 outputs={}
 for alpha in ([.5] if task=='domain' else [.1,.5]):
  w=np.r_[weights(ys)*alpha,weights(y[tr])*(1-alpha)]
  assert np.isclose(w[Y==1].sum(),.5) and np.isclose(w.sum(),1)
  # Keep the effective loss mass equal to local scale_pos_weight training.
  w*=2*(y[tr]==0).sum()
  dm=xgb.QuantileDMatrix(x,label=Y,weight=w,max_bin=32,nthread=4)
  params=dict(objective='binary:logistic',max_depth=3,max_bin=32,eta=.08,colsample_bytree=.3,nthread=4,tree_method='hist',seed=20261105,base_score=.5)
  m=xgb.train(params,dm,num_boost_round=60)
  for n in [15,30,60]:
   outputs[f'{task}_{alpha}_{n}']=m.inplace_predict(test,iteration_range=(0,n))
  del m,dm
 save_fold(task,f,j,outputs)
 print(task,f,j,round(time.time()-begin),flush=True)
for f,j,tr,va in splits(c):
 for task in sys.argv[1:]:
  assert task in ('joint','domain')
  if not (W/f'{task}_{f}_{j}.npz').exists():
   fit(f,j,tr,va,task)
   gc.collect()
