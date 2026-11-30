"""有限的源/目标联合训练实验；目标表现决定配置，不在外层调参。"""
from pathlib import Path
import sys,time,warnings,gc,json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import joblib
ROOT=Path(__file__).resolve().parent
STUDY=ROOT.parent
PREVIOUS=STUDY/'04_score_and_parameter_transfer'
sys.path.insert(0,str(PREVIOUS))
from transfer_core import load_meta,scopes,SCOPE_NAMES,choose_threshold,predict,metrics,RAW_N,balanced_weights

def augment(xs,xt,kind):
    """固定变换，不学习目标数据统计量。偏置用显式常数特征100。"""
    ns,d=xs.shape;nt=xt.shape[0]
    cs=sparse.csr_matrix(np.full((ns,1),100.));ct=sparse.csr_matrix(np.full((nt,1),100.))
    if kind=='joint':return sparse.vstack([sparse.hstack([xs,cs]),sparse.hstack([xt,ct])],format='csr')
    zs=sparse.csr_matrix((ns,d));zt=sparse.csr_matrix((nt,d))
    a=sparse.hstack([xs,xs,zs,cs,sparse.csr_matrix((ns,1))],format='csr')
    b=sparse.hstack([xt,zt,xt,sparse.csr_matrix((nt,1)),ct],format='csr')
    return sparse.vstack([a,b],format='csr')

def effective_target(coef,d,kind):
    if kind=='joint':return coef[:d],float(coef[-1]*100)
    return coef[:d]+coef[2*d:3*d],float(coef[-1]*100)

def fit_one(matrix,xt,ys,yt,train,kind,parameter):
    ns=len(ys);d=xt.shape[1]
    alpha=float(parameter) if kind=='joint' else .5
    penalty=1e-5 if kind=='joint' else float(parameter)
    source=np.arange(ns) if alpha>0 else np.array([],dtype=int)
    ti=np.flatnonzero(train);indices=np.r_[source,ns+ti]
    labels=np.r_[ys[source],yt[train]]
    sw=np.r_[balanced_weights(ys)*alpha if alpha>0 else np.empty(0),balanced_weights(yt[train])*(1-alpha)]
    assert np.isclose(sw.sum(),1.) and np.isclose(sw[labels==1].sum(),.5)
    model=LogisticRegression(C=1/penalty,solver='liblinear',fit_intercept=False,tol=1e-5,max_iter=2000,random_state=20261105)
    start=time.time()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always',ConvergenceWarning);model.fit(matrix[indices],labels,sample_weight=sw)
    converged=not any(issubclass(w.category,ConvergenceWarning) for w in captured)
    if not converged:raise RuntimeError(f'{kind}参数{parameter}未收敛，不参与后续选择')
    beta,bias=effective_target(model.coef_[0],d,kind)
    return {'model':model,'target_coef':beta,'target_intercept':bias,'source_alpha':alpha,'lambda':penalty,'converged':converged,'iterations':int(max(model.n_iter_)),'seconds':round(time.time()-start,2),'target_training_n':len(ti),'target_training_cases':int(yt[train].sum()),'source_training_n':len(source),'source_training_cases':int(ys[source].sum())}

def implicit_objective(theta,xs,xt,ys,yt,ws,wt,kind,penalty):
    """与显式域特征复制相同的L2加权LR，按两域分块计算，避免存三份矩阵。"""
    d=xt.shape[1]
    if kind=='joint':
        beta=theta[:d];bias=theta[-1]
        zs=xs@beta+bias;zt=xt@beta+bias
    else:
        zs=xs@(theta[:d]+theta[d:2*d])+theta[-2]
        zt=xt@(theta[:d]+theta[2*d:3*d])+theta[-1]
    rs=ws*(expit(zs)-ys);rt=wt*(expit(zt)-yt)
    loss=np.dot(ws,np.logaddexp(0,zs)-ys*zs)+np.dot(wt,np.logaddexp(0,zt)-yt*zt)
    gs=np.asarray(xs.T@rs).ravel();gt=np.asarray(xt.T@rt).ravel()
    if kind=='joint':
        loss+=.5*penalty*(np.dot(theta[:d],theta[:d])+theta[-1]**2/10000)
        grad=np.r_[gs+gt+penalty*theta[:d],rs.sum()+rt.sum()+penalty*theta[-1]/10000]
    else:
        loss+=.5*penalty*(np.dot(theta[:-2],theta[:-2])+np.dot(theta[-2:],theta[-2:])/10000)
        grad=np.r_[gs+gt,gs,gt,rs.sum(),rt.sum()]
        grad[:-2]+=penalty*theta[:-2];grad[-2:]+=penalty*theta[-2:]/10000
    return float(loss),grad

def fit_implicit(xs,xt,ys,yt,train,kind,parameter):
    alpha=float(parameter) if kind=='joint' else .5;penalty=1e-5 if kind=='joint' else float(parameter)
    xtr=xt[train];ytr=yt[train];d=xt.shape[1]
    if alpha>0:source=xs;sy=ys;ws=balanced_weights(ys)*alpha
    else:source=sparse.csr_matrix((0,d));sy=np.empty(0);ws=np.empty(0)
    wt=balanced_weights(ytr)*(1-alpha)
    assert np.isclose(ws.sum()+wt.sum(),1.)
    start=time.time();initial=np.zeros(d+1 if kind=='joint' else 3*d+2)
    args=(source,xtr,sy,ytr,ws,wt,kind,penalty)
    fit=minimize(implicit_objective,initial,args=args,jac=True,method='L-BFGS-B',options={'maxiter':600,'gtol':1e-6,'ftol':1e-10,'maxls':40})
    if not fit.success and np.max(np.abs(fit.jac))>=1e-5:
        fit=minimize(implicit_objective,fit.x,args=args,jac=True,method='L-BFGS-B',options={'maxiter':1200,'gtol':1e-6,'ftol':1e-10,'maxls':40})
    gradient=float(np.max(np.abs(fit.jac)));converged=bool(fit.success or gradient<1e-5)
    if not converged:raise RuntimeError(f'{kind}参数{parameter}未收敛，迭代{fit.nit}，梯度{gradient}')
    if kind=='joint':beta=fit.x[:d];bias=float(fit.x[-1])
    else:beta=fit.x[:d]+fit.x[2*d:3*d];bias=float(fit.x[-1])
    return {'parameters':fit.x,'target_coef':beta,'target_intercept':bias,'source_alpha':alpha,'lambda':penalty,'converged':converged,'iterations':int(fit.nit),'gradient_inf':gradient,'seconds':round(time.time()-start,2),'target_training_n':len(ytr),'target_training_cases':int(ytr.sum()),'source_training_n':len(sy),'source_training_cases':int(sy.sum()),'solver':'scipy L-BFGS-B; exact implicit augmented LR objective'}

def run(kind):
    folder=ROOT/('02_加权联合训练' if kind=='joint' else '03_域特征增强')
    folder.mkdir(exist_ok=True);(folder/'models').mkdir(exist_ok=True)
    df=load_meta();idx=np.load(PREVIOUS/'intermediate/candidate_indices.npy')
    candidate=df.iloc[idx].reset_index(drop=True);y=candidate['双热阳性'].to_numpy(int)
    xs=sparse.load_npz(ROOT/'intermediate/hospital_source_features.npz')
    xt=sparse.load_npz(PREVIOUS/'intermediate/hospital_features.npz')
    ys=np.load(ROOT/'intermediate/hospital_source_labels.npy')
    grid=[0.,.1,.5] if kind=='joint' else [1e-5,1e-4,1e-3]
    all_y=df['双热阳性'].to_numpy(bool);gate=df['建模候选'].to_numpy(bool);hard=df['硬规则保护'].to_numpy(bool)
    scope_masks=scopes(df);configs=[(s,p) for s in SCOPE_NAMES for p in ['单独模型评分','原保护联合']]
    outputs={key:np.zeros(len(df),bool) for key in configs};rows=[];logs=[];choices=[]
    progress=folder/'拟合进度.csv'
    saved=pd.read_csv(progress) if progress.exists() else pd.DataFrame()
    for fold in range(5):
        develop=candidate.outer.ne(fold).to_numpy();test=~develop;inner=candidate[f'inner_{fold}'].to_numpy()
        tr_all=df.outer.ne(fold).to_numpy();te_all=~tr_all;scores={}
        for parameter in grid:
            stem=f'fold{fold}_param{parameter}'
            cal_file=folder/f'{stem}_development.npy';test_file=folder/f'{stem}_test.npy';model_file=folder/'models'/f'{stem}.joblib'
            if len(saved) and all(p.exists() for p in [cal_file,test_file,model_file]):
                inner_logs=saved[saved['外层折'].eq(fold)&saved['参数'].eq(parameter)&saved['内层'].astype(str).isin(['0','1','2'])]
                if len(inner_logs)==3 and inner_logs['converged'].eq(True).all():
                    cal=np.load(cal_file);ext=np.load(test_file);bundle=joblib.load(model_file)
                    assert cal.shape==ext.shape==(len(df),) and bundle['converged']
                    logs.extend(inner_logs.to_dict('records'))
                    record={k:v for k,v in bundle.items() if k not in ['model','parameters','target_coef']};record.update({'外层折':fold,'内层':'外层重拟合','参数':parameter,'方法':kind});logs.append(record)
                    scores[parameter]=(cal,ext)
                    print('复用已完成拟合',stem,flush=True)
                    continue
            cal=np.zeros(len(df),np.float32)
            for j in range(3):
                tr=develop&(inner!=j);va=develop&(inner==j)
                bundle=fit_implicit(xs,xt,ys,y,tr,kind,parameter)
                cal[idx[va]]=expit(xt[va]@bundle['target_coef']+bundle['target_intercept'])
                record={k:v for k,v in bundle.items() if k not in ['model','parameters','target_coef']};record.update({'外层折':fold,'内层':j,'参数':parameter,'方法':kind});logs.append(record)
                print(record,flush=True);pd.DataFrame(logs).to_csv(folder/'拟合进度.csv',index=False,encoding='utf-8-sig')
            np.save(folder/f'fold{fold}_param{parameter}_development.npy',cal)
            bundle=fit_implicit(xs,xt,ys,y,develop,kind,parameter)
            ext=np.zeros(len(df),np.float32);ext[idx[test]]=expit(xt[test]@bundle['target_coef']+bundle['target_intercept'])
            bundle.update({'research_only':True,'kind':kind,'parameter':parameter,'outer_fold':fold,'encoder_reference':'01_hospital_training/models/double_fever_screening_model.joblib'})
            joblib.dump(bundle,folder/'models'/f'fold{fold}_param{parameter}.joblib')
            np.save(folder/f'fold{fold}_param{parameter}_test.npy',ext)
            record={k:v for k,v in bundle.items() if k not in ['model','parameters','target_coef']};record.update({'外层折':fold,'内层':'外层重拟合','参数':parameter,'方法':kind});logs.append(record);print(record,flush=True)
            scores[parameter]=(cal,ext)
        for scope,policy in configs:
            eligible=gate&scope_masks[scope];h=hard if policy=='原保护联合' else np.zeros(len(df),bool);options=[]
            for parameter,(cal,ext) in scores.items():
                th,ok=choose_threshold(all_y[tr_all],cal[tr_all],eligible[tr_all],h[tr_all])
                dp=predict(cal[tr_all],eligible[tr_all],h[tr_all],th);tp=int((dp&all_y[tr_all]).sum());a=int(dp.sum())
                # 同样提醒数时，联合优先较少源权重；FEDA优先较强正则。
                tie=parameter if kind=='joint' else -parameter
                options.append(((not ok,-tp if not ok else 0,a,tie),parameter,th,ok,a,tp))
            _,parameter,th,ok,a,tp=min(options,key=lambda o:o[0])
            pred=predict(scores[parameter][1][te_all],eligible[te_all],h[te_all],th)
            outputs[(scope,policy)][te_all]=pred
            rows.append({'方法':kind,'外层折':fold,'使用范围':scope,'提醒策略':policy,'开发选择参数':parameter,'开发阈值':th,'开发满足90%':ok,'开发提醒数':a,'开发捕获数':tp,**metrics(df.loc[te_all],pred,eligible[te_all])})
            choices.extend([{'外层折':fold,'使用范围':scope,'提醒策略':policy,'参数':o[1],'阈值':o[2],'开发满足90%':o[3],'开发提醒数':o[4],'开发捕获数':o[5]} for o in options])
        pd.DataFrame(rows).to_csv(folder/'外层分折结果.csv',index=False,encoding='utf-8-sig');del scores;gc.collect()
    summary=[]
    for (scope,policy),pred in outputs.items():
        r={'方法':kind,'使用范围':scope,'提醒策略':policy,**metrics(df,pred,gate&scope_masks[scope])};r['每千全部原始就诊提醒数']=r['提醒次数']/RAW_N*1000;summary.append(r)
        np.save(folder/f'合并留出提醒_{SCOPE_NAMES.index(scope)}_{int(policy=="原保护联合")}.npy',pred)
    pd.DataFrame(summary).to_csv(folder/'合并结果.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(logs).to_csv(folder/'全部拟合记录.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(choices).to_csv(folder/'开发选择配置明细.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
