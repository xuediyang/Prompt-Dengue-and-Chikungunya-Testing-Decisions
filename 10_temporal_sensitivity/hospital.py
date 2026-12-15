from pathlib import Path
import numpy as np,pandas as pd,json,ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy import sparse
O=Path(__file__).resolve().parent
H=O.parent/'01_hospital_training'
src=ast.parse((H/'scripts/09_train_double_fever_models.py').read_text())
exec(compile(ast.Module([n for n in src.body if isinstance(n,ast.FunctionDef) and n.name in ('prepare_structured_matrix','build_xy','fit_algorithm')],[]),'original','exec'))
def run():
 d=pd.read_pickle(H/'intermediate/08_feature_table.pkl')
 raw=pd.read_pickle(H/'intermediate/05_step2_all_with_rules.pkl')
 cols=json.loads((H/'intermediate/08_feature_metadata.json').read_text())['structured_feature_cols']
 t=d.就诊日期时间
 train=d[t<'2025-09-01']; v=d[(t>='2025-09-01')&(t<'2025-10-11')]; test=d[t>='2025-10-11']
 base=raw[raw.就诊日期时间>='2025-10-11']
 assert len(train)+len(v)+len(test)==len(d)
 rows=[]
 for cal in [True,False]:
  a,b,_,_=build_xy(train,pd.concat([v,test]),cols if cal else cols[:-2])
  opts=[]
  for name in ['logistic_regression','lightgbm','xgboost']:
   model=fit_algorithm(name,a,train.双热阳性.to_numpy(int))
   s=model.predict_proba(b[:len(v)])[:,1]
   def count(z,p):
    return [(p[z.病例来源病种.eq(k).to_numpy()]).sum() for k in ('登革热','基孔肯雅热')]
   n,m=count(v,np.ones(len(v),int))
   cand=[]
   for h in np.unique(np.quantile(s,np.linspace(.01,.99,199))):
    p=v.硬规则保护.to_numpy(bool)|(s>=h)
    x,y=count(v,p)
    if min(x/n,y/m)>=.95:cand.append((p.sum(),h,x,y))
   num,h,x,y=min(cand)
   opts.append((num,-average_precision_score(v.双热阳性,s),name,model,h,x,y))
   print(cal,name,num,h,flush=True)
  winner=min(opts)[2]
  for num,_,name,model,h,x,y in opts:
   s=model.predict_proba(b[len(v):])[:,1]
   p=test.硬规则保护.to_numpy(bool)|(s>=h)
   i,j=count(test,p);u,w=count(test,np.ones(len(test),int))
   rows.append(dict(calendar=cal,algorithm=name,selected=name==winner,train=len(train),train_cases=train.双热阳性.sum(),validation=len(v),val_dengue=f'{x}/{n}',val_chik=f'{y}/{m}',val_alerts=num,threshold=h,test_candidates=len(test),test_dengue=f'{i}/{u}',test_chik=f'{j}/{w}',candidate_cases=u+w,all_test=len(base),all_cases=base.双热阳性.sum(),capture=i+j,alerts=p.sum(),PPV=(i+j)/p.sum(),AUROC=roc_auc_score(test.双热阳性,s),AP=average_precision_score(test.双热阳性,s)))
  print(rows[-3])
 pd.DataFrame(rows).to_csv(O/'01_hospital_and_calendar.csv',index=False,mode='x')
if __name__=='__main__':run()
