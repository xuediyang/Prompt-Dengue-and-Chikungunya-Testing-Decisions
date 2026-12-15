from pathlib import Path
import pandas as pd,numpy as np
from weighted_import import COMMON
O=Path(__file__).resolve().parent
H=O.parent/'01_hospital_training/intermediate'
h=pd.read_pickle(H/'08_feature_table.pkl')
raw=pd.read_pickle(H/'05_step2_all_with_rules.pkl')
rows=[]
def audit(d,dates,patients,mask,cutoffs,field):
 for name,l,r in cutoffs:
  m=(dates>=l)&(dates<r)
  prior=set(patients[mask&(dates<l)])
  cross=mask&m&patients.isin(prior)
  cases=d.双热阳性.astype(bool)
  rows.append(dict(period=name,rows=m.sum(),cases=cases[m].sum(),prior_patient_visits=cross.sum(),prior_patient_cases=(cross&cases).sum(),dengue=(m&d[field].eq('登革热')).sum(),chik=(m&d[field].eq('基孔肯雅热')).sum()))
cutoffs=[('train','2024-01-01','2025-09-01'),('validation','2025-09-01','2025-10-11'),('test','2025-10-11','2026-01-01')]
for t,k in [(h,'hospital_candidates'),(raw,'hospital_all')]:
 audit(t,t.就诊日期时间,t.本院患者键,t.严格本院患者键可用.astype(bool),[(k+'_'+name,l,r) for name,l,r in cutoffs],'病例来源病种')
d=pd.read_parquet(COMMON/'共同评价数据.parquet',columns=['patient_group','就诊月份','双热阳性','病种','outer'])
assert d.patient_group.notna().all() and d.groupby('patient_group').outer.nunique().max()==1
audit(d,d.就诊月份,d.patient_group,d.patient_group.notna(),[('Futian_month_'+str(i),i,i+1) for i in range(1,13)],'病种')
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(O/'audit.csv',index=False,mode='x')
