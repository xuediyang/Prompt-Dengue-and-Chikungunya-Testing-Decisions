from pathlib import Path
import importlib.util,sys
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
STUDY=OUT.parent
sys.path.insert(0,str(STUDY/'05_joint_and_domain_augmentation'))
from new_methods import load_meta,scopes,SCOPE_NAMES,choose_threshold,predict,metrics,RAW_N
spec=importlib.util.spec_from_file_location('stats',STUDY/'05_joint_and_domain_augmentation/scripts/05_statistics.py'); stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats)
NAMES=['社康LR','社康LightGBM','社康XGBoost']

def main():
    fixed='--fixed-xgboost' in sys.argv
    comparator=NAMES[2] if fixed else '社康折内选型'
    df=load_meta(); n=len(df); y=df['双热阳性'].to_numpy(bool); outer=df.outer.to_numpy(int)
    gate=df['建模候选'].to_numpy(bool); hard=df['硬规则保护'].to_numpy(bool); sm=scopes(df)
    old=STUDY/'03_futian_baselines/02_local_logistic_regression'; lr=np.load(old/'外层留出风险分数.npy',mmap_mode='r')
    cfg=[(s,p) for s in SCOPE_NAMES for p in ['单独模型评分','原保护联合']]
    predictions={(s,p):np.zeros((4,n),bool) for s,p in cfg}; picks=[]
    for f in range(5):
        tr=outer!=f;te=~tr
        covered=np.zeros(n,np.int8)
        dev=[np.load(old/f'outer_{f}_development_oof.npy'),np.zeros(n,np.float32),np.zeros(n,np.float32)]
        test=[lr,np.zeros(n,np.float32),np.zeros(n,np.float32)]
        for j in range(4):
            with np.load(OUT/f'fold{f}_part{j}.npz') as data:
                idx=data['index']; assert len(idx)==len(np.unique(idx)) and (tr[idx] if j<3 else te[idx]).all()
                covered[idx]+=1
                for i,name in enumerate(['LightGBM','XGBoost'],1):(dev if j<3 else test)[i][idx]=data[name]
        assert np.array_equal(covered,gate.astype(np.int8))
        for scope,policy in cfg:
            eligible=gate&sm[scope];h=hard if policy=='原保护联合' else np.zeros(n,bool); choices=[]
            for i,name in enumerate(NAMES):
                th,ok=choose_threshold(y[tr],dev[i][tr],eligible[tr],h[tr]); pr=predict(dev[i][tr],eligible[tr],h[tr],th)
                tp=int((pr&y[tr]).sum()); a=int(pr.sum()); choices.append(((not ok,-tp if not ok else 0,a,i),i,th,tp,a))
                predictions[scope,policy][i,te]=predict(test[i][te],eligible[te],h[te],th)
            _,i,th,tp,a=min(choices); predictions[scope,policy][3,te]=predictions[scope,policy][i,te]
            picks.append(dict(外层折=f,使用范围=scope,提醒策略=policy,入选=NAMES[i],阈值=th,开发捕获=tp,开发提醒=a))
    pd.DataFrame(picks).to_csv(OUT/'社康逐折选型.csv',index=False,encoding='utf-8-sig')
    codes,keys=pd.factorize(df.patient_group,sort=False);g=len(keys); group=np.empty((g,42),np.int64)
    group[:,0]=np.bincount(codes,minlength=g);group[:,1]=np.bincount(codes,weights=y,minlength=g)
    gf=outer[np.flatnonzero(~pd.Series(codes).duplicated().to_numpy())]; assert np.array_equal(gf[codes],outer)
    paths=[STUDY/'04_score_and_parameter_transfer/02_少量修正项迁移',STUDY/'04_score_and_parameter_transfer/03_医院参数锚定迁移',STUDY/'05_joint_and_domain_augmentation/02_加权联合训练',STUDY/'05_joint_and_domain_augmentation/03_域特征增强']
    rows=[]
    for k,(scope,policy) in enumerate(cfg):
        eligible=gate&sm[scope]; pp=predictions[scope,policy];np.save(OUT/f'社康留出提醒_{k}.npy',pp)
        def add(name,pred):
            r=metrics(df,pred,eligible);rows.append({'使用范围':scope,'提醒策略':policy,'方法':name,**r,'每千原始就诊提醒':r['提醒次数']/RAW_N*1000})
        for name,pred in zip(NAMES+['社康折内选型'],pp):add(name,pred)
        for m,path in enumerate([None]+paths):
            pred=pp[2 if fixed else 3] if path is None else np.load(path/f'合并留出提醒_{k//2}_{k%2}.npy')
            if path is not None:add(stats.METHODS[m],pred)
            group[:,2+k*10+2*m]=np.bincount(codes,weights=pred,minlength=g)
            group[:,3+k*10+2*m]=np.bincount(codes,weights=pred&y,minlength=g)
    # Historical LR baselines only. The primary XGB comparison runs separately.
    import joblib
    cutoff = joblib.load(STUDY/'01_hospital_training/models/double_fever_screening_model.joblib')['threshold']
    scores = df['新医院风险分数'].to_numpy()
    for scope, policy in cfg:
        eligible = gate & sm[scope]
        protect = hard if policy == '原保护联合' else np.zeros(n, bool)
        tuned = np.zeros(n, bool)
        for fold in range(5):
            tr = outer != fold
            t, _ = choose_threshold(y[tr], scores[tr], eligible[tr], protect[tr])
            tuned[~tr] = predict(scores[~tr], eligible[~tr], protect[~tr], t)
        for method, alerts in [('医院模型直接使用',predict(scores,eligible,protect,cutoff)),('医院固定模型调阈值',tuned)]:
            rows.append({'方法':method,'使用范围':scope,'提醒策略':policy,**metrics(df,alerts,eligible),'每千原始就诊提醒':alerts.sum()/RAW_N*1000})
    perf=pd.DataFrame(rows); assert len(perf)==40 and perf['病例数'].eq(78).all()
    perf.to_csv(OUT/'同折表现.csv',index=False,encoding='utf-8-sig')
    stats.PAIRS=[(i,0) for i in range(1,5)]
    observed=stats.calc(group.sum(axis=0),n); parts=[]
    for f in range(5):
        p,c=np.unique(group[gf==f],axis=0,return_counts=True); parts.append((p,c))
    rng=np.random.default_rng(20261105); boot=np.empty((5000,len(observed)))
    for j in range(0,5000,100):
        draw=sum(rng.multinomial(c.sum(),c/c.sum(),size=100)@p for p,c in parts)
        boot[j:j+100]=stats.calc(draw,n)
    assert np.isfinite(boot).all()
    rows=[]
    for k,(scope,policy) in enumerate(cfg):
        for m,name in enumerate(stats.METHODS[1:]):
            for t,metric in enumerate(stats.METRICS):
                z=k*12+m*3+t;rows.append({'使用范围':scope,'提醒策略':policy,'方法':name,'参照':comparator,'指标':metric,**stats.reference.inference(observed[z],boot[:,z])})
    result=pd.DataFrame(rows);p=result['指标'].eq('PPV差值');result.loc[p,'PPV_Holm16_P']=stats.reference.holm(result.loc[p,'近似双侧P'])
    result.to_csv(OUT/('固定XGBoost_补充配对统计.csv' if fixed else '配对统计.csv'),index=False,encoding='utf-8-sig')
if __name__=='__main__':main()
