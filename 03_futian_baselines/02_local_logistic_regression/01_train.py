"""社康从头拟合：每个内/外层训练部分独立重建TF-IDF、缩放和逻辑回归。
独立医院式06—14另比较三类算法，本重采样路线预先固定逻辑回归。
"""
from pathlib import Path
import sys,gc,warnings
import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'00_shared_cohort_and_folds'))
from analysis_core import ROOT,COMMON,load_meta,choose_threshold,predict,metrics,export_table,save_json,FEATURES
FOLDER=Path(__file__).resolve().parent

def main():
    df=load_meta();texts=pd.read_parquet(COMMON/'候选文本.parquet')
    idx=texts.row_index.to_numpy();candidate=df.iloc[idx].reset_index(drop=True)
    docs=texts['合并文本_建模'].fillna('').reset_index(drop=True);del texts
    cols=FEATURES+['年龄','就诊月份','流行季']
    structured=candidate.reindex(columns=cols).copy()
    structured['流行季']=structured['就诊月份'].isin([6,7,8,9,10,11]).astype(int)
    y=candidate['双热阳性'].to_numpy(int);outer=candidate.outer.to_numpy();n=len(df)
    logs=[];rows=[];oof=np.zeros(n,np.float32)
    (FOLDER/'models').mkdir(exist_ok=True)
    def fit_model(train,valid,label):
        vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,max_features=6000,sublinear_tf=True,dtype=np.float32)
        xtr_text=vec.fit_transform(docs[train]);xva_text=vec.transform(docs[valid])
        tr=structured.loc[train].copy();va=structured.loc[valid].copy();impute={}
        for field,fallback in [('年龄',30.),('就诊月份',10.)]:
            tr[field]=pd.to_numeric(tr[field],errors='coerce');va[field]=pd.to_numeric(va[field],errors='coerce')
            med=float(tr[field].median());med=med if np.isfinite(med) else fallback;impute[field]=med
            tr[field]=tr[field].fillna(med);va[field]=va[field].fillna(med)
        scaler=MaxAbsScaler();xtr_num=scaler.fit_transform(tr.fillna(0));xva_num=scaler.transform(va.fillna(0));scaler.impute_values_=impute
        xtr=sparse.hstack([xtr_text,sparse.csr_matrix(xtr_num)],format='csr',dtype=np.float32)
        xva=sparse.hstack([xva_text,sparse.csr_matrix(xva_num)],format='csr',dtype=np.float32)
        model=LogisticRegression(C=1.,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=20261103)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always',ConvergenceWarning);model.fit(xtr,y[train])
        converged=not any(issubclass(w.category,ConvergenceWarning) for w in captured)
        logs.append({'拟合':label,'训练记录数':int(train.sum()),'训练病例数':int(y[train].sum()),'词表大小':len(vec.vocabulary_),'收敛':converged,'迭代数':int(max(model.n_iter_))})
        print(logs[-1],flush=True)
        if not converged:raise RuntimeError('新社康LR未收敛')
        score=model.predict_proba(xva)[:,1].astype(np.float32)
        return {'model':model,'vectorizer':vec,'scaler':scaler,'structured_cols':cols,'impute_values':impute,'research_only':True},score
    for fold in range(5):
        development=outer!=fold;test=~development;inner=candidate[f'inner_{fold}'].to_numpy()
        calibration=np.zeros(n,np.float32)
        for j in range(3):
            train=development&(inner!=j);valid=development&(inner==j)
            bundle,score=fit_model(train,valid,f'outer{fold}_inner{j}')
            calibration[idx[valid]]=score;del bundle;gc.collect()
        np.save(FOLDER/f'outer_{fold}_development_oof.npy',calibration)
        bundle,score=fit_model(development,test,f'outer{fold}_refit');oof[idx[test]]=score
        joblib.dump(bundle,FOLDER/'models'/f'outer_{fold}_model.joblib')
        for policy in ['原保护联合','单独模型评分']:
            tr=df.outer.ne(fold).to_numpy();te=~tr;gate=df['建模候选'].to_numpy(bool)
            hard=df['硬规则保护'].to_numpy(bool) if policy=='原保护联合' else np.zeros(n,bool)
            threshold,ok=choose_threshold(df['双热阳性'].to_numpy()[tr],calibration[tr],gate[tr],hard[tr])
            pred=predict(oof[te],gate[te],hard[te],threshold)
            rows.append({'外层折':fold,'提醒策略':policy,'开发阈值':threshold,'开发可满足90%':ok,**metrics(df.loc[te],pred,gate[te])})
        del bundle;gc.collect()
    np.save(FOLDER/'外层留出风险分数.npy',oof)
    export_table(pd.DataFrame(logs),FOLDER,'全部拟合与收敛记录')
    export_table(pd.DataFrame(rows),FOLDER,'全范围分折评价')
    save_json({'特征':'每次拟合独立重建社康TF-IDF和scaler','模型':'逻辑回归 balanced C=1 LIBLINEAR','内层':3,'外层':5,'病例分母':int(df['双热阳性'].sum()),'评价性质':'探索性重采样；所有对照参与评价'},FOLDER/'训练说明.json')
if __name__=='__main__':main()
