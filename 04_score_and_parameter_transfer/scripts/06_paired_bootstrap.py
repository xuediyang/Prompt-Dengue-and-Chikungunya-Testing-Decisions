"""固定OOF预测，按患者组在折内配对重抽样，比较迁移与直接训练。"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transfer_core import ROOT,STUDY,COMMON,load_meta,SCOPE_NAMES,scopes,predict,save_json,RAW_N

OUT=ROOT/'统计学比较'
B=5000
SEED=20261105
METRICS=['PPV差值','敏感性差值','每千原始就诊提醒数差值']

def holm(p):
    p=np.asarray(p,float);order=np.argsort(p)
    adjusted=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    out=np.empty_like(adjusted);out[order]=adjusted
    return out

def calc(counts,valid_n):
    """counts[...,0]=有效就诊数，1=阳性，后续每配置4列：直接/迁移提醒、直接/迁移TP。"""
    values=[]
    for j in range(4):
        a,m,t,u=np.moveaxis(counts[...,2+4*j:6+4*j],-1,0)
        ppv=u/m-t/a
        recall=(u-t)/counts[...,1]
        burden=(m-a)/counts[...,0]*valid_n/RAW_N*1000
        values.extend([ppv,recall,burden])
    return np.stack(values,axis=-1)

def inference(observed,samples):
    q=np.quantile(samples,[.025,.975])
    centered=samples-observed
    lower=(np.sum(centered<=observed)+1)/(len(samples)+1)
    upper=(np.sum(centered>=observed)+1)/(len(samples)+1)
    return {'差值':float(observed),'95%CI下限':float(2*observed-q[1]),'95%CI上限':float(2*observed-q[0]),
            '百分位CI下限':float(q[0]),'百分位CI上限':float(q[1]),'Bootstrap标准误':float(np.std(samples,ddof=1)),
            '近似双侧P':float(min(1,2*min(lower,upper))),'有效重采样次数':len(samples)}

def main():
    OUT.mkdir(exist_ok=True)
    df=load_meta();n=len(df);y=df['双热阳性'].to_numpy(bool)
    old=STUDY/'03_futian_baselines';new=ROOT/'03_医院参数锚定迁移'
    oldscore=np.load(old/'02_local_logistic_regression/外层留出风险分数.npy',mmap_mode='r')
    folds=pd.read_csv(old/'03_定向使用比较/所有预设方案_分折结果.csv')
    previous=pd.read_csv(ROOT/'迁移学习与直接训练_配对条件比较.csv')
    masks=scopes(df);gate=df['建模候选'].to_numpy(bool);hard=df['硬规则保护'].to_numpy(bool)
    codes,unique=pd.factorize(df['patient_group'],sort=False);g=len(unique)
    # 聚合患者组；每个组的所有就诊、阳性和各配置输出都一起重抽。
    group=np.empty((g,18),np.int64)
    group[:,0]=np.bincount(codes,minlength=g)
    group[:,1]=np.bincount(codes,weights=y,minlength=g).astype(np.int64)
    unique_rows=np.flatnonzero(~pd.Series(codes).duplicated().to_numpy())
    outer=df.outer.to_numpy(int);group_fold=outer[unique_rows]
    assert np.array_equal(group_fold[codes],outer)
    configs=[];audits=[];fingerprints={}
    for i,scope in enumerate(SCOPE_NAMES):
        for j,policy in enumerate(['单独模型评分','原保护联合']):
            k=len(configs);configs.append((scope,policy))
            eligible=gate&masks[scope];h=hard if j else np.zeros(n,bool)
            transfer_file=new/f'合并留出提醒_{i}_{j}.npy'
            mig=np.load(transfer_file)
            direct=np.zeros(n,bool)
            for f in range(5):
                r=folds[folds['评分来源'].eq('社康重训LR')&folds['提醒策略'].eq(policy)&folds['使用范围'].eq(scope)&folds['外层折'].eq(f)]
                assert len(r)==1
                te=outer==f;th=float(r.iloc[0]['开发阈值'])
                direct[te]=predict(oldscore[te],eligible[te],h[te],th)
            for method,pred in [('社康直接训练LR',direct),('医院参数锚定微调',mig)]:
                ref=previous[previous['方法'].eq(method)&previous['使用范围'].eq(scope)&previous['提醒策略'].eq(policy)].iloc[0]
                tp=int((pred&y).sum());a=int(pred.sum())
                assert tp==ref['捕获数'] and a==ref['提醒次数']
                audits.append({'使用范围':scope,'提醒策略':policy,'方法':method,'捕获数':tp,'病例数':int(y.sum()),'提醒数':a,'PPV':tp/a,'敏感性':tp/y.sum(),'每千原始就诊提醒数':a/RAW_N*1000})
            vectors=[direct,mig,direct&y,mig&y]
            for v,arr in enumerate(vectors):group[:,2+4*k+v]=np.bincount(codes,weights=arr,minlength=g).astype(np.int64)
            fingerprints[str(transfer_file)]=hashlib.sha256(transfer_file.read_bytes()).hexdigest()
    for path in [old/'02_local_logistic_regression/外层留出风险分数.npy',old/'03_定向使用比较/所有预设方案_分折结果.csv']:
        fingerprints[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    totals=group.sum(axis=0);assert totals[0]==n and totals[1]==78
    observed=calc(totals,n)
    compressed=[];group_audit=[]
    for fold in range(5):
        part=group[group_fold==fold];patterns,counts=np.unique(part,axis=0,return_counts=True)
        compressed.append((patterns,counts,len(part)))
        assert np.array_equal(counts@patterns,part.sum(axis=0))
        group_audit.append({'外层折':fold,'患者组数':len(part),'有阳性病例的患者组数':int((part[:,1]>0).sum()),'病例数':int(part[:,1].sum()),'充分统计量模式数':len(counts)})
        np.savez_compressed(OUT/f'fold{fold}_group_patterns.npz',patterns=patterns,counts=counts)
    pd.DataFrame(group_audit).to_csv(OUT/'患者组抽样核验.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(audits).to_csv(OUT/'固定留出结果核验.csv',index=False,encoding='utf-8-sig')
    del df,group,codes; rng=np.random.default_rng(SEED)
    boot=np.empty((B,12));denom=[]
    for start in range(0,B,100):
        batch=min(100,B-start);draw=np.zeros((batch,18),np.int64)
        for patterns,counts,num in compressed:
            weights=rng.multinomial(num,counts/counts.sum(),size=batch)
            draw+=weights@patterns
        assert (draw[:,1]>0).all()
        boot[start:start+batch]=calc(draw,n);denom.extend(draw[:,[0,1]].tolist())
        if start%1000==0:print('已完成重采样',start+batch,'/',B,flush=True)
    assert np.isfinite(boot).all()
    columns=[f'{i}_{policy}_{metric}' for i,(_,policy) in enumerate(configs) for metric in METRICS]
    pd.DataFrame(boot,columns=columns).assign(重采样有效就诊数=np.asarray(denom)[:,0],重采样病例数=np.asarray(denom)[:,1]).to_csv(OUT/'5000次配对重采样差值.csv',index=False,encoding='utf-8-sig')
    rows=[]
    for k,(scope,policy) in enumerate(configs):
        for j,metric in enumerate(METRICS):
            r={'使用范围':scope,'提醒策略':policy,'指标':metric,'单位':'比例' if j<2 else '次/千原始就诊','分析性质':'固定OOF、折内患者组配对Bootstrap',**inference(observed[3*k+j],boot[:,3*k+j])}
            rows.append(r)
    table=pd.DataFrame(rows)
    ppv=table['指标'].eq('PPV差值');directed=table['使用范围'].eq(SCOPE_NAMES[1])
    table.loc[ppv,'PPV四组比较_Holm4_P']=holm(table.loc[ppv,'近似双侧P'].to_numpy())
    table.loc[ppv&directed,'定向PPV两组_Holm2_P']=holm(table.loc[ppv&directed,'近似双侧P'].to_numpy())
    table.loc[directed,'定向全部六项_Holm6_P']=holm(table.loc[directed,'近似双侧P'].to_numpy())
    table['全部十二项_Holm12_P']=holm(table['近似双侧P'].to_numpy())
    table.to_csv(OUT/'全部统计比较.csv',index=False,encoding='utf-8-sig')
    main=table[directed].copy();main.to_csv(OUT/'定向使用_统计比较.csv',index=False,encoding='utf-8-sig')
    for path,sha in fingerprints.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
    payload={'summary':main.replace({np.nan:None}).to_dict('records'),'all':table.replace({np.nan:None}).to_dict('records'),'baseline':audits,'groups':group_audit,'B':B,'seed':SEED}
    save_json(payload,OUT/'统计结果数据.json');save_json(fingerprints,OUT/'固定输入指纹.json')
    text=['# 定向使用的迁移微调与直接训练：统计比较','',
      '差值统一为迁移减直接训练。使用同一患者组重采样、同组全部就诊一并抽取，外层折内配对Bootstrap5000次，随机种子20261105。模型、阈值和月份范围全冻结。',
      '主CI为basic Bootstrap，百分位CI另存；双侧P为中心化Bootstrap近似检验，不是精确检验。PPV的两种定向策略用Holm2校正，并提供此前四种条件PPV的Holm4敏感性结果。',
      '|策略|指标|差值|95%CI|原始P|Holm2 P（仅PPV）|Holm4 P（仅PPV）|','|---|---|---:|---|---:|---:|---:|']
    for _,r in main.iterrows():
        scale=100 if r['指标']!='每千原始就诊提醒数差值' else 1
        unit='个百分点' if scale==100 else '次/千就诊'
        p2=f"{r['定向PPV两组_Holm2_P']:.4f}" if pd.notna(r['定向PPV两组_Holm2_P']) else '—'
        p4=f"{r['PPV四组比较_Holm4_P']:.4f}" if pd.notna(r['PPV四组比较_Holm4_P']) else '—'
        text.append(f"|{r['提醒策略']}|{r['指标']}|{r['差值']*scale:.6f} {unit}|[{r['95%CI下限']*scale:.6f}, {r['95%CI上限']*scale:.6f}]|{r['近似双侧P']:.4f}|{p2}|{p4}|")
    text+=['','## 本轮结果','']
    for policy in ['单独模型评分','原保护联合']:
        row=main[main['提醒策略'].eq(policy)&main['指标'].eq('PPV差值')].iloc[0]
        text.append(f"- {policy}：PPV两次比较Holm2校正P={row['定向PPV两组_Holm2_P']:.4f}；考虑此前四组PPV比较的Holm4 P={row['PPV四组比较_Holm4_P']:.4f}。"+('两种校正范围均有差异证据。' if row['PPV四组比较_Holm4_P']<.05 else '仅两次比较校正时显著，扩大校正范围后不显著，结论不稳健。'))
    text+=['- 两种策略的敏感性差值均未检出统计学差异，不能据此宣称敏感性等效或非劣。提醒率均有减少的证据；其P值、CI和Holm6结果已全部保存。',
      '', '## 解读边界','',
      '以上95%CI是各指标边际区间，不是多重比较同时区间。判断主PPV比较优先看Holm2，并同时检查Holm4敏感性分析。提醒减少和敏感性差值的Holm6结果在CSV/Excel中另列。',
      '统计显著不等于临床有用，PPV绝对值仍很低。敏感性差异不显著不代表非劣效，未预设或验证非劣效界值。',
      '当前Bootstrap仅反映固定留出预测的患者组抽样不确定性，没有完整反映重新训练、嵌套调参、阈值选取和反复看结果造成的不确定性；本轮为探索性，不是独立确认性检验。',
      '重复记录以现有patient_group聚类；未证明可跨机构唯一识别患者。原始缺失文本等记录未进入共同评价表，全就诊提醒率按固定有效记录占比进行标准化，PPV和敏感性无需此处理。',
      '不能从5000次中筛选有利重复，也未根据P值改模型。充分统计量压缩与直接患者组抽样数学等价，模式与频数均已保存。']
    (OUT/'统计比较解读.md').write_text('\n'.join(text),encoding='utf-8')
    print(main.to_string(index=False),flush=True)
if __name__=='__main__':main()
