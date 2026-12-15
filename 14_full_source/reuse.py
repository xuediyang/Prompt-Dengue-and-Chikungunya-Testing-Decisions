from shared import *
import joblib,xgboost as xgb,time,gc
from scipy import sparse
from scipy.special import expit
from sklearn.base import clone
import hospital
from hospital import build_xy
p=joblib.load(source/'research_candidate.joblib')
h=pd.read_pickle(R/'01_hospital_training/intermediate/08_feature_table.pkl')
a,_,vec,scaler=build_xy(h,h.iloc[:1],p['structured_cols'])
ys=h.双热阳性.to_numpy(int)
assert len(h)==51688 and ys.sum()==1791
assert np.array_equal(ys,np.load(H/'intermediate/hospital_source_labels.npy'))
stored=sparse.load_npz(H/'intermediate/hospital_source_features.npz')
print('maximum difference',abs(a-stored).max())
assert abs(a-stored).max()<1e-10
a=stored
fit=clone(p['model']).set_params(n_jobs=4,scale_pos_weight=(ys==0).sum()/ys.sum()).fit(a,ys)
joblib.dump(dict(model=fit,vectorizer=vec,scaler=scaler,structured_cols=p['structured_cols'],threshold=None,research_only=True),W/'full.joblib')
model=fit.get_booster()
del h,a
df,idx,c=data()
del df
X=sparse.load_npz(S/'hospital_features.npz').astype(np.float32)
assert X.shape==(687661,6019)
y=c.双热阳性.to_numpy(int)
Z=X[:,-len(p['structured_cols']):]
offset=model.inplace_predict(X,predict_type='margin')
score=model.inplace_predict(X)
assert np.allclose(expit(offset),score)
if not (W/'hospital.npz').exists():save(W/'hospital.npz',score=score,threshold=p['threshold'])
print('source ready',X.shape,flush=True)
for f,j,tr,va in splits(c):
 if (W/f'reuse_{f}_{j}.npz').exists():continue
 start=time.time();o={}
 for task,A in [('residual',Z),('continue',X)]:
  res=task=='residual'
  par=dict(objective='binary:logistic',max_depth=3,max_bin=32,eta=.08,colsample_bytree=.3,scale_pos_weight=(~y[tr].astype(bool)).sum()/y[tr].sum(),nthread=4,tree_method='hist',seed=20261105,subsample=1.0,base_score=.5)
  dm=xgb.QuantileDMatrix(A[tr],label=y[tr],max_bin=32,nthread=4,base_margin=offset[tr] if res else None)
  m=xgb.train(par,dm,num_boost_round=60,xgb_model=None if res else model)
  del dm
  original=0 if res else 250
  assert m.num_boosted_rounds()==original+60 and model.num_boosted_rounds()==250
  b=A[va]
  if not res:assert np.allclose(m.inplace_predict(b,iteration_range=(0,250)),score[va],atol=1e-6)
  for n in (15,30,60):
   o[f'{task}_{n}']=m.inplace_predict(b,iteration_range=(0,original+n),base_margin=offset[va] if res else None)
  del m,b
 save_fold('reuse',f,j,o)
 print('reuse',f,j,round(time.time()-start),flush=True)
 gc.collect()
