from hospital import *
from compare import evaluate
from weighted_import import fit,score,FEATURES,COMMON
from xgboost import XGBClassifier
import gc,sys
month=int(sys.argv[1])
assert month in (10,11)
df=pd.read_parquet(COMMON/'共同评价数据.parquet',columns=FEATURES+['双热阳性','年龄','就诊月份','建模候选','patient_group'])
txt=pd.read_parquet(COMMON/'候选文本.parquet')
idx=txt.row_index.to_numpy()
assert np.array_equal(np.sort(idx),np.flatnonzero(df.建模候选))
c=df.iloc[idx].reset_index(drop=True)
c['流行季']=c.就诊月份.between(6,11).astype(int)
core=c[['症状_发热','症状_皮疹','症状_关节肌肉痛']].any(axis=1)
tr=c.就诊月份.lt(month-1).to_numpy(bool)
va=(core&c.就诊月份.eq(month-1)).to_numpy(bool)
te=(core&c.就诊月份.eq(month)).to_numpy(bool)
y=c.双热阳性.to_numpy(bool)
n=df.loc[df.就诊月份==month-1,'双热阳性'].sum()
test=df[df.就诊月份==month]
total=test.双热阳性.sum()
assert n==y[va].sum()+(month==11)
print('train,val,test',tr.sum(),y[tr].sum(),n,total,flush=True)
order=np.r_[np.flatnonzero(tr),np.flatnonzero(va),np.flatnonzero(te)]
z=c.iloc[order].copy()
z['合并文本_建模']=txt.合并文本_建模.iloc[order].fillna('').to_numpy()
del txt
def split(s):return np.split(s.astype(np.float32),[va.sum()])
def tree():
 cols=FEATURES+['年龄','就诊月份','流行季']
 a=z[cols].copy()
 for k in ['年龄','就诊月份']:a[k]=a[k].astype(float).fillna(a[k].iloc[:tr.sum()].median())
 a=a.fillna(0)
 num=MaxAbsScaler().fit(a.iloc[:tr.sum()]).transform(a)
 vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,max_features=6000,sublinear_tf=True,dtype=np.float32)
 docs=z.合并文本_建模
 mat=sparse.vstack([vec.fit_transform(docs.iloc[:tr.sum()]),vec.transform(docs.iloc[tr.sum():])],format='csr')
 ans={}
 for cal in [True,False]:
  X=sparse.hstack([mat,sparse.csr_matrix(num if cal else num[:,:-2])],format='csr',dtype=np.float32)
  m=XGBClassifier(n_estimators=60,max_depth=3,max_bin=32,learning_rate=.08,colsample_bytree=.3,scale_pos_weight=(~y[tr]).sum()/y[tr].sum(),n_jobs=3,tree_method='hist',random_state=20261105)
  m.fit(X[:tr.sum()],y[tr].astype(int))
  ans[cal]=split(m.predict_proba(X[tr.sum():])[:,1])
  del X,m
  print('XGB ready',month,cal,flush=True)
 return ans
x=tree()
gc.collect()
h=pd.read_pickle(H/'intermediate/08_feature_table.pkl')
h=h[h.就诊日期时间<pd.Timestamp(2025,month-1,1)]
cols=json.loads((H/'intermediate/08_feature_metadata.json').read_text())['structured_feature_cols']
assert cols[-2:]==['就诊月份','流行季']
source,target,_,_=build_xy(h,z,cols)
rows=[]
for cal in (True,False):
 src=source if cal else source[:,:-2]
 X=target if cal else target[:,:-2]
 train,assess=X[:tr.sum()],X[tr.sum():]
 lr={}
 for alpha in [0.,.1,.5]:
  params=fit(train,y[tr],src,h.双热阳性.to_numpy(int),alpha)
  lr[alpha]=split(score(params,assess))
  print(month,cal,alpha,params[2],flush=True)
 for method,(a,((dev,w),p,t)) in evaluate(x[cal],lr,y[va],n).items():
  rows.append(dict(test_month=month,calendar=cal,method=method,hospital_train_cases=h.双热阳性.sum(),local_train_cases=y[tr].sum(),validation_cases=n,validation_alerts=dev,alpha=a,weight=w,threshold=t,eligible=len(test),scored=te.sum(),cases=total,capture=y[te][p].sum(),alerts=p.sum(),PPV=y[te][p].sum()/max(1,p.sum()),seen_patient_visits=test.patient_group.isin(df.loc[df.就诊月份<month,'patient_group']).sum()))
  print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(O/f'04_forward_{month}.csv',index=False,mode='x')
