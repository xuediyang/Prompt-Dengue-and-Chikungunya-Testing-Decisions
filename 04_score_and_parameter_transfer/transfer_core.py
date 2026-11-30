"""迁移拟合的损失、梯度和共用评价。所有target拟合仅限当次train。"""
from pathlib import Path
import sys,json,time,gc
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from scipy.optimize import minimize
import joblib

ROOT=Path(__file__).resolve().parent
STUDY=ROOT.parent
COMMON=STUDY/'03_futian_baselines/00_shared_cohort_and_folds'
sys.path.insert(0,str(COMMON))
from analysis_core import load_meta,scopes,choose_threshold,predict,metrics,RAW_N
LOW_COLS=['医院logit除以10','症状_发热','症状_皮疹','症状_关节肌肉痛','症状_头痛','症状_乏力','症状_胃肠道','症状_呼吸道','流行病学线索','流行季']
SCOPE_NAMES=['全年__全候选','7至11月__补充_发热或皮疹或关节肌肉痛']

def save_json(value,file):
    Path(file).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def balanced_weights(y):
    y=np.asarray(y,int);n1=int(y.sum());n0=len(y)-n1
    if min(n1,n0)==0:raise ValueError('训练部分必须有两类')
    return np.where(y==1,.5/n1,.5/n0)

def objective(theta,x,y,w,prior,offset,penalty):
    beta=theta[:-1];z=np.asarray(x@beta).ravel()+theta[-1]+offset
    residual=w*(expit(z)-y)
    delta=beta-prior
    loss=np.dot(w,np.logaddexp(0,z)-y*z)+.5*penalty*np.dot(delta,delta)
    grad=np.r_[np.asarray(x.T@residual).ravel()+penalty*delta,residual.sum()]
    return float(loss),grad

def fit_transfer(x,y,prior,offset,penalty,initial_intercept):
    start=time.time();w=balanced_weights(y)
    fit=minimize(objective,np.r_[prior,initial_intercept],args=(x,y,w,prior,offset,penalty),jac=True,method='L-BFGS-B',options={'maxiter':300,'gtol':1e-6,'ftol':1e-10,'maxls':40})
    grad=float(np.max(np.abs(fit.jac)))
    converged=bool(fit.success or grad<1e-5)
    result={'coef':fit.x[:-1],'intercept':float(fit.x[-1]),'penalty':penalty,'converged':converged,'iterations':int(fit.nit),'gradient_inf':grad,'message':str(fit.message),'seconds':round(time.time()-start,2)}
    if not converged:raise RuntimeError('优化未收敛，不将此分数用于选型：'+str(result))
    return result

def run_experiment(kind):
    out=ROOT/('02_少量修正项迁移' if kind=='lowdim' else '03_医院参数锚定迁移')
    out.mkdir(exist_ok=True);(out/'models').mkdir(exist_ok=True)
    df=load_meta();idx=np.load(ROOT/'intermediate/candidate_indices.npy')
    candidate=df.iloc[idx].reset_index(drop=True);y=candidate['双热阳性'].to_numpy(int)
    z=np.load(ROOT/'intermediate/source_logits.npy')
    pack=joblib.load(STUDY/'01_hospital_training/models/transfer_source_lr.joblib')
    if kind=='lowdim':
        num=candidate[LOW_COLS[1:-1]].to_numpy(float)
        season=candidate['就诊月份'].isin([6,7,8,9,10,11]).to_numpy(float)
        x=np.column_stack([z/10,num,season]);prior=np.zeros(x.shape[1]);offset=z
        intercept=0.;grid=[.001,.01,.1]
    else:
        x=sparse.load_npz(ROOT/'intermediate/hospital_features.npz')
        prior=pack['model'].coef_[0].copy();offset=np.zeros(len(y));intercept=float(pack['model'].intercept_[0]);grid=[.0001,.001,.01]
    n=len(df);gate=df['建模候选'].to_numpy(bool);hard=df['硬规则保护'].to_numpy(bool);yy=df['双热阳性'].to_numpy(bool)
    masks={name:gate&scopes(df)[name] for name in SCOPE_NAMES}
    configs=[(name,policy) for name in SCOPE_NAMES for policy in ['单独模型评分','原保护联合']]
    all_pred={key:np.zeros(n,bool) for key in configs}
    rows=[];selection=[];logs=[]
    for fold in range(5):
        develop=candidate.outer.ne(fold).to_numpy();test=~develop
        inner=candidate[f'inner_{fold}'].to_numpy();tr_all=df.outer.ne(fold).to_numpy();te_all=~tr_all
        scores={}
        for penalty in grid:
            cal=np.zeros(n,np.float32)
            for j in range(3):
                tr=develop&(inner!=j);va=develop&(inner==j)
                m=fit_transfer(x[tr],y[tr],prior,offset[tr],penalty,intercept)
                cal[idx[va]]=expit(np.asarray(x[va]@m['coef']).ravel()+m['intercept']+offset[va])
                record={k:v for k,v in m.items() if k!='coef'};record.update({'外层折':fold,'内层':j,'方法':kind,'训练记录数':int(tr.sum()),'训练病例数':int(y[tr].sum())});logs.append(record);print(record,flush=True)
                pd.DataFrame(logs).to_csv(out/'拟合进度.csv',index=False,encoding='utf-8-sig')
            np.save(out/f'fold{fold}_lambda{penalty}_development.npy',cal)
            # 同一个lambda的外层重拟合供四个范围/提醒策略共享，绝不使用test标签。
            m=fit_transfer(x[develop],y[develop],prior,offset[develop],penalty,intercept)
            ext=np.zeros(n,np.float32)
            ext[idx[test]]=expit(np.asarray(x[test]@m['coef']).ravel()+m['intercept']+offset[test])
            m.update({'method':kind,'research_only':True,'source_model':'01_hospital_training/models/transfer_source_lr.joblib','lowdim_cols':LOW_COLS if kind=='lowdim' else None,'outer_fold':fold})
            joblib.dump(m,out/'models'/f'fold{fold}_lambda{penalty}.joblib')
            np.save(out/f'fold{fold}_lambda{penalty}_test.npy',ext)
            record={k:v for k,v in m.items() if k not in ['coef','lowdim_cols']};record.update({'外层折':fold,'内层':'外层重拟合','训练记录数':int(develop.sum()),'训练病例数':int(y[develop].sum())});logs.append(record);print(record,flush=True)
            scores[penalty]=(cal,ext)
        for scope,policy in configs:
            eligible=masks[scope];h=hard if policy=='原保护联合' else np.zeros(n,bool);options=[]
            for penalty,(cal,ext) in scores.items():
                threshold,ok=choose_threshold(yy[tr_all],cal[tr_all],eligible[tr_all],h[tr_all])
                dev=predict(cal[tr_all],eligible[tr_all],h[tr_all],threshold)
                captured=int((dev&yy[tr_all]).sum());count=int(dev.sum())
                options.append(((not ok,-captured if not ok else 0,count,-penalty),penalty,threshold,ok,count,captured))
            _,penalty,th,ok,count,captured=min(options,key=lambda v:v[0])
            pred=predict(scores[penalty][1][te_all],eligible[te_all],h[te_all],th)
            all_pred[(scope,policy)][te_all]=pred
            row={'方法':kind,'外层折':fold,'使用范围':scope,'提醒策略':policy,'开发选择lambda':penalty,'开发阈值':th,'开发满足90%':ok,'开发提醒数':count,'开发捕获数':captured,**metrics(df.loc[te_all],pred,eligible[te_all])}
            rows.append(row);selection.extend([{'方法':kind,'外层折':fold,'使用范围':scope,'提醒策略':policy,'lambda':a[1],'阈值':a[2],'开发满足90%':a[3],'开发提醒数':a[4],'开发捕获数':a[5]} for a in options])
        del scores;gc.collect()
        pd.DataFrame(rows).to_csv(out/'外层分折结果.csv',index=False,encoding='utf-8-sig')
    summary=[]
    for (scope,policy),pred in all_pred.items():
        row={'方法':kind,'使用范围':scope,'提醒策略':policy,**metrics(df,pred,masks[scope])};row['每千全部原始就诊提醒数']=row['提醒次数']/RAW_N*1000;summary.append(row)
        suffix=f'{SCOPE_NAMES.index(scope)}_{int(policy=="原保护联合")}'
        np.save(out/f'合并留出提醒_{suffix}.npy',pred)
    pd.DataFrame(summary).to_csv(out/'合并结果.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(selection).to_csv(out/'仅开发数据选择强度明细.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(logs).to_csv(out/'全部拟合记录.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
