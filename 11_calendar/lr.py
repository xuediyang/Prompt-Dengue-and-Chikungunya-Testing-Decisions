from common import *
import joblib,time,gc
from scipy import sparse
from scipy.special import expit
from new_methods import fit_implicit
from concurrent.futures import ThreadPoolExecutor
df,idx,c=data()
y=c.双热阳性.to_numpy(int)
del df
cols=joblib.load(R/'01_hospital_training/models/transfer_source_lr.joblib')['structured_cols']
assert cols[-2:]==['就诊月份','流行季']
xs=sparse.load_npz(H/'intermediate/hospital_source_features.npz')
ys=np.load(H/'intermediate/hospital_source_labels.npy')
xt=sparse.load_npz(S/'hospital_features.npz')
assert xt.shape==(len(y),xs.shape[1]) and ys.sum()==1791
assert np.allclose(xt[:,-1].toarray().ravel(),c.流行季)
scope=c.scope.to_numpy(bool)
def job(arg):
 k,f,j=arg
 path=file('LR'+k,f,j)
 if path.exists():return
 tr,va=split(c,f,j)
 va=va&scope
 out={}
 start=time.monotonic()
 for a in (0.,.1,.5):
  fit=fit_implicit(Xs,Xt,ys,y,tr,'joint',a)
  z=expit(Xt[va]@fit['target_coef']+fit['target_intercept'])
  assert fit['converged'] and np.isfinite(z).all()
  out[str(a)]=z.astype(np.float32)
  out['diag'+str(a)]=np.array([fit['iterations'],fit['gradient_inf']])
 save(path,**out)
 print(k,f,j,round(time.monotonic()-start),flush=True)
# Mask the two columns without refitting the frozen, column-wise hospital encoder.
with ThreadPoolExecutor(max_workers=int(sys.argv[1])) as pool:
 for k in ['B','C']:
  keep=np.arange(xs.shape[1])!=xs.shape[1]-2
  if k=='C':keep[-1]=False
  Xs=xs[:,keep];Xt=xt[:,keep]
  print(k,'ready',Xt.shape,flush=True)
  list(pool.map(job,[(k,f,j) for f in range(5) for j in range(4)]))
  del Xs,Xt
  gc.collect()
