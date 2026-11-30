from pathlib import Path
import gc, sys
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'03_futian_baselines'
sys.path.insert(0,str(OLD/'00_shared_cohort_and_folds'))
from analysis_core import COMMON, FEATURES, load_meta

def main():
    repair='--repair-lightgbm' in sys.argv
    df=load_meta(); text=pd.read_parquet(COMMON/'候选文本.parquet')
    idx=text.row_index.to_numpy(); c=df.iloc[idx].reset_index(drop=True)
    docs=text['合并文本_建模'].fillna(''); cols=FEATURES+['年龄','就诊月份','流行季']
    x=c.reindex(columns=cols); x['流行季']=x['就诊月份'].isin([6,7,8,9,10,11]).astype(int)
    y=c['双热阳性'].to_numpy(int); n=len(df); del df
    for f in range(5):
        dev=c.outer.ne(f).to_numpy(); inner=c[f'inner_{f}'].to_numpy()
        for j in range(4):
            path=OUT/f'fold{f}_part{j}.npz'
            if path.exists() and (not repair or np.load(path).files.count('lightgbm_balanced_init')): continue
            tr=dev&(inner!=j) if j<3 else dev
            va=dev&(inner==j) if j<3 else ~dev
            assert not (tr&va).any()
            vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,max_features=6000,sublinear_tf=True,dtype=np.float32)
            a=vec.fit_transform(docs[tr]); b=vec.transform(docs[va]); u=x.loc[tr].copy(); v=x.loc[va].copy()
            impute={}
            for key,default in [('年龄',30.),('就诊月份',10.)]:
                u[key]=pd.to_numeric(u[key],errors='coerce'); v[key]=pd.to_numeric(v[key],errors='coerce')
                m=u[key].median(); m=float(m) if np.isfinite(m) else default
                impute[key]=m; u[key]=u[key].fillna(m); v[key]=v[key].fillna(m)
            scaler=MaxAbsScaler(); aa=scaler.fit_transform(u.fillna(0)); bb=scaler.transform(v.fillna(0))
            a=sparse.hstack([a,sparse.csr_matrix(aa)],format='csr',dtype=np.float32)
            b=sparse.hstack([b,sparse.csr_matrix(bb)],format='csr',dtype=np.float32)
            ratio=float((y[tr]==0).sum()/(y[tr]==1).sum())
            models={'LightGBM':LGBMClassifier(n_estimators=60,max_depth=3,num_leaves=8,max_bin=31,learning_rate=.08,colsample_bytree=.3,scale_pos_weight=ratio,n_jobs=4,verbosity=-1,random_state=20261105,force_col_wise=True,boost_from_average=False),
                    'XGBoost':XGBClassifier(n_estimators=60,max_depth=3,max_bin=32,learning_rate=.08,colsample_bytree=.3,scale_pos_weight=ratio,n_jobs=4,tree_method='hist',random_state=20261105)}
            out={'index':idx[va],'n':n}
            out['lightgbm_balanced_init']=True
            if repair and path.exists():
                with np.load(path) as prior:
                    assert np.array_equal(prior['index'],out['index']);out['XGBoost']=prior['XGBoost']
                models.pop('XGBoost')
            for name,m in models.items():
                m.fit(a,y[tr]); out[name]=m.predict_proba(b)[:,1].astype(np.float32)
                assert np.isfinite(out[name]).all()
                print(f, j, name, len(out[name]), flush=True)
            if j==3:
                destination=OUT/f'outer{f}_trees.joblib'
                if repair and destination.exists():models={'XGBoost':joblib.load(destination)['models']['XGBoost'],**models}
                joblib.dump(dict(models=models,vectorizer=vec,scaler=scaler,impute=impute,features=cols,research_only=True),destination)
            temp=path.with_suffix('.tmp.npz');np.savez(temp,**out);temp.replace(path)
            del a,b,models;gc.collect()
if __name__=='__main__':main()
