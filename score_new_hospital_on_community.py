"""新医院模型评分新社康候选；未通过筛选者不评分，仍保留评价分母。"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy import sparse
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'02_futian_preprocessing'
OUT=WORK/'intermediate/08_baseline_predictions';OUT.mkdir(parents=True,exist_ok=True)
pack=joblib.load(ROOT/'01_hospital_training/models/double_fever_screening_model.joblib')
cols=pack['structured_cols'];imp=pack['scaler'].impute_values_
audit=[]
for file in sorted((WORK/'intermediate/05_all_with_rules').glob('*.parquet')):
    df=pd.read_parquet(file);df=df[df['建模候选']].copy()
    scores=[]
    for start in range(0,len(df),15000):
        part=df.iloc[start:start+15000]
        struct=part.reindex(columns=cols).copy()
        struct['年龄']=pd.to_numeric(struct['年龄'],errors='coerce').fillna(imp['年龄']).clip(0,120)
        struct['就诊月份']=pd.to_numeric(struct['就诊月份'],errors='coerce').fillna(imp['就诊月份'])
        struct['流行季']=struct['就诊月份'].isin([6,7,8,9,10,11]).astype(int)
        x=sparse.hstack([pack['vectorizer'].transform(part['合并文本_建模']),sparse.csr_matrix(pack['scaler'].transform(struct))],format='csr')
        scores.extend(pack['model'].predict_proba(x)[:,1])
    df['新医院风险分数']=np.asarray(scores)
    df.to_parquet(OUT/file.name,index=False)
    audit.append({'分片':file.name,'评分记录':len(df),'评分病例':int(df['双热阳性'].sum())})
    print(file.name,len(df),flush=True)
pd.DataFrame(audit).to_csv(WORK/'results/新医院模型全量评分审计.csv',index=False,encoding='utf-8-sig')
