"""Train matched local and hospital-plus-local models within the fixed scope."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from xgboost import XGBClassifier
from weighted_lr import fit, score

spec = importlib.util.spec_from_file_location("shared", Path(__file__).with_name("00_shared.py"))
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
OUT = s.HERE / "03_使用范围内训练"
NAMES = ["范围内训练本地LR", "范围内训练联合LR", "范围内训练本地XGBoost"]


def main():
    OUT.mkdir(exist_ok=True)
    pack = joblib.load(s.STUDY / "01_hospital_training/models/transfer_source_lr.joblib")
    cols = pack["structured_cols"]
    df, scope = s.frame(c for c in cols if c != "流行季")
    idx = np.flatnonzero(scope)
    local = df.iloc[idx].copy()
    local["流行季"] = local["就诊月份"].isin([6,7,8,9,10,11]).astype(int)
    hospital = pd.read_pickle(s.STUDY / "01_hospital_training/intermediate/08_feature_table.pkl")
    h_scope = (hospital["就诊月份"].between(7,11) &
               hospital[["症状_发热","症状_皮疹","症状_关节肌肉痛"]].any(axis=1))
    h = hospital.loc[h_scope, [*cols, "双热阳性", "合并文本_建模"]].copy()
    del hospital
    h["流行季"] = h["就诊月份"].isin([6,7,8,9,10,11]).astype(int)
    assert len(h) and h["双热阳性"].nunique()==2
    docs = pd.read_parquet(s.COMMON / "候选文本.parquet", columns=["row_index","合并文本_建模"])
    assert docs.row_index.is_unique
    texts = docs.set_index("row_index")["合并文本_建模"].loc[idx].fillna("").to_numpy()
    del docs
    placements = local[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    h_numbers = h[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    h_text = h["合并文本_建模"].fillna("").to_numpy()
    hy = h["双热阳性"].to_numpy(bool)
    y = local["双热阳性"].to_numpy(bool)
    outer = local.outer.to_numpy()
    choices = s.prior_choices()

    def one_fold(f):
        d = outer != f
        i = local[f"inner_{f}"].to_numpy()
        alpha = float(choices.loc[f, "开发选择参数"])
        scores = {name:np.full(len(idx), np.nan) for name in NAMES}
        records = []
        for j in range(4):
            tr, va = (d & (i != j), d & (i == j)) if j < 3 else (d, ~d)
            assert not np.any(tr & va)
            vec = TfidfVectorizer(analyzer="char", ngram_range=(1,3), min_df=2, max_features=6000,
                                  sublinear_tf=True, dtype=np.float64)
            t = vec.fit_transform(texts[tr])
            ht, vt = vec.transform(h_text), vec.transform(texts[va])
            fills = np.zeros(len(cols))
            for key, default in [("年龄", 30.), ("就诊月份", 10.)]:
                pos = cols.index(key)
                m = np.nanmedian(placements[tr,pos])
                fills[pos] = m if np.isfinite(m) else default
            clean = lambda a: np.where(np.isfinite(a), a, fills)
            scaler = MaxAbsScaler().fit(clean(placements[tr]))
            stack = lambda a,b: sparse.hstack([a,sparse.csr_matrix(scaler.transform(clean(b)))],format="csr")
            x, hx, v = stack(t, placements[tr]), stack(ht, h_numbers), stack(vt, placements[va])
            for name, a in zip(NAMES[:2], [0.,alpha]):
                params = fit(x, y[tr], hx, hy, a)
                scores[name][va] = score(params, v)
                records.append({"外折":f, "拟合":j, "方法":name, "医院总权重":a, **params[2]})
            xgb = XGBClassifier(n_estimators=60,max_depth=3,max_bin=32,learning_rate=.08,
                                colsample_bytree=.3,scale_pos_weight=(~y[tr]).sum()/y[tr].sum(),
                                n_jobs=1,tree_method="hist",random_state=20261105)
            xgb.fit(x,y[tr])
            scores[NAMES[2]][va] = xgb.predict_proba(v)[:,1]
            print("范围内训练完成",f,j,"福田训练记录",int(tr.sum()),flush=True)
        assert all(np.isfinite(z).all() for z in scores.values())
        ti = idx[~d]
        outputs = {name:s.threshold_prediction(df, scope, f, val[d], val[~d], idx[d], ti)
                   for name,val in scores.items()}
        return f,ti,outputs,records

    pred = {name:np.zeros(len(df),bool) for name in NAMES}
    audit, thresholds = [], []
    with ThreadPoolExecutor(max_workers=int(os.getenv("SCOPE_WORKERS","2"))) as pool:
        for f,ti,outputs,records in pool.map(one_fold,range(5)):
            audit.extend(records)
            for name,(p,th) in outputs.items():
                pred[name][ti] = p
                thresholds.append({"外折":f,"方法":name,**th})
    s.export_predictions(OUT,pred,df,scope)
    pd.DataFrame(audit).to_csv(OUT/"拟合核验.csv", index=False,encoding="utf-8-sig")
    pd.DataFrame(thresholds).to_csv(OUT/"阈值.csv", index=False,encoding="utf-8-sig")
    pd.DataFrame([{"医院范围内候选":len(h),"医院范围内病例":int(hy.sum()),"福田范围内候选":len(idx),
                   "福田范围内病例":int(y.sum()),"福田总病例":78}]).to_csv(
                       OUT/"队列核验.csv",index=False,encoding="utf-8-sig")


if __name__ == "__main__":
    main()
