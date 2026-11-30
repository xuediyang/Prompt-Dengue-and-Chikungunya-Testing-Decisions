from pathlib import Path
import sys,hashlib,json
import joblib,numpy as np,pandas as pd
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from new_methods import ROOT,STUDY,PREVIOUS

def main():
    out=ROOT/'intermediate';out.mkdir(exist_ok=True)
    file=STUDY/'01_hospital_training/intermediate/08_feature_table.pkl'
    packfile=STUDY/'01_hospital_training/models/transfer_source_lr.joblib'
    df=pd.read_pickle(file);pack=joblib.load(packfile);cols=pack['structured_cols'];impute=pack['scaler'].impute_values_
    for c in cols:
        if c=='流行季':df[c]=df['就诊月份'].isin([6,7,8,9,10,11]).astype(float)
        else:df[c]=pd.to_numeric(df[c],errors='coerce').fillna(impute.get(c,0)).astype(float)
    text=pack['vectorizer'].transform(df['合并文本_建模'].fillna(''))
    num=pack['scaler'].transform(df[cols]);x=sparse.hstack([text,sparse.csr_matrix(num)],format='csr')
    y=df['双热阳性'].to_numpy(int)
    assert x.shape == (len(df), pack['model'].coef_.shape[1]) and 0 < y.sum() < len(y)
    sparse.save_npz(out/'hospital_source_features.npz',x);np.save(out/'hospital_source_labels.npy',y)
    inputs=[file,packfile,PREVIOUS/'intermediate/hospital_features.npz',PREVIOUS/'intermediate/candidate_indices.npy']
    fingerprints={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    (ROOT/'输入只读指纹.json').write_text(json.dumps(fingerprints,ensure_ascii=False,indent=2))
    (ROOT/'源数据核验.json').write_text(json.dumps({'源候选记录数':len(df),'源阳性数':int(y.sum()),'特征数':x.shape[1],'处理':'冻结原医院编码；目标留出未用于转换拟合'},ensure_ascii=False,indent=2))
    print('源数据准备完成',x.shape,'病例',int(y.sum()),flush=True)
if __name__=='__main__':main()
