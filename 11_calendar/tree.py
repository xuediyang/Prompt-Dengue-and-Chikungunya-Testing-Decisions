from common import *
import gc,time
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from xgboost import XGBClassifier
df,idx,c=data()
del df
y=c.双热阳性.to_numpy(int)
txt=pd.read_parquet(COMMON/'候选文本.parquet')
assert np.array_equal(txt.row_index.to_numpy(),idx)
docs=txt['合并文本_建模'].fillna('')
def job(f,j):
 start=time.monotonic()
 path=file('tree',f,j)
 if path.exists():return
 tr,va=split(c,f,j)
 with np.load(T/f'fold{f}_part{j}.npz') as orig:
  assert np.array_equal(orig['index'],idx[va])
  reference=orig['XGBoost']
 scope=c.scope.to_numpy(bool)[va]
 vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,max_features=6000,sublinear_tf=True,dtype=np.float32)
 a=vec.fit_transform(docs[tr]);b=vec.transform(docs[va])
 cols=FEATURES+['年龄','就诊月份','流行季']
 u=c.loc[tr,cols].copy();v=c.loc[va,cols].copy()
 for key in ['年龄','就诊月份']:
  m=u[key].median()
  u[key]=u[key].fillna(m);v[key]=v[key].fillna(m)
 scaler=MaxAbsScaler()
 aa=scaler.fit_transform(u.fillna(0));bb=scaler.transform(v.fillna(0))
 out={}
 for k in ('ABC' if f==j==0 else 'BC'):
  keep=[i for i,col in enumerate(cols) if not ((col=='就诊月份' and k!='A') or (col=='流行季' and k=='C'))]
  mat=sparse.hstack([a,sparse.csr_matrix(aa[:,keep])],format='csr',dtype=np.float32)
  model=XGBClassifier(n_estimators=60,max_depth=3,max_bin=32,learning_rate=.08,colsample_bytree=.3,scale_pos_weight=(y[tr]==0).sum()/y[tr].sum(),n_jobs=4,tree_method='hist',random_state=20261105)
  model.fit(mat,y[tr])
  del mat
  mat=sparse.hstack([b,sparse.csr_matrix(bb[:,keep])],format='csr',dtype=np.float32)
  z=model.predict_proba(mat)[:,1]
  assert np.isfinite(z).all()
  if k=='A':
   print('A max diff',np.max(abs(reference-z)),flush=True)
   assert np.allclose(z,reference,atol=1e-6)
  out[k]=z[scope]
  del model,mat
 save(path,**out)
 print(f,j,round(time.monotonic()-start),flush=True)
for f in range(5):
 for j in range(4):
  job(f,j);gc.collect()
