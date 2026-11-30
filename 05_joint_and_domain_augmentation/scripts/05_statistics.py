"""扩展方法的配对统计；全部16个PPV比较校正，而非只检验事后最好者。"""
from pathlib import Path
import sys,json,hashlib,importlib.util
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from new_methods import ROOT,STUDY,PREVIOUS,SCOPE_NAMES,load_meta,scopes,predict,RAW_N
spec=importlib.util.spec_from_file_location('bootstrap_reference',PREVIOUS/'scripts/06_paired_bootstrap.py')
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
OUT=ROOT/'统计学比较'
B=5000;SEED=20261105
METHODS=['社康直接训练LR','医院评分＋少量修正项','医院参数锚定微调','源样本加权联合LR','域特征增强FEDA']
METRICS=['PPV差值','敏感性差值','每千原始就诊提醒数差值']
PAIRS=[(m,0) for m in range(1,5)]+[(m,2) for m in (3,4)]
def calc(stats,valid_n):
    values=[]
    for cfg in range(4):
        start=2+cfg*10
        for method,base in PAIRS:
            da=stats[...,start+base*2];dt=stats[...,start+base*2+1]
            ma=stats[...,start+method*2];mt=stats[...,start+method*2+1]
            values.extend([mt/ma-dt/da,(mt-dt)/stats[...,1],(ma-da)/stats[...,0]*valid_n/RAW_N*1000])
    return np.stack(values,axis=-1)

def main():
    OUT.mkdir(exist_ok=True)
    df=load_meta();n=len(df);y=df['双热阳性'].to_numpy(bool);outer=df.outer.to_numpy(int)
    gate=df['建模候选'].to_numpy(bool);hard=df['硬规则保护'].to_numpy(bool);mask=scopes(df)
    old=STUDY/'03_futian_baselines'
    original=np.load(old/'02_local_logistic_regression/外层留出风险分数.npy',mmap_mode='r')
    folds=pd.read_csv(old/'03_定向使用比较/所有预设方案_分折结果.csv')
    table=pd.read_csv(ROOT/'六条路线完整数值比较.csv')
    codes,keys=pd.factorize(df.patient_group,sort=False);g=len(keys)
    group=np.empty((g,42),np.int64);group[:,0]=np.bincount(codes,minlength=g);group[:,1]=np.bincount(codes,weights=y,minlength=g)
    first=np.flatnonzero(~pd.Series(codes).duplicated().to_numpy());groupfold=outer[first]
    assert np.array_equal(groupfold[codes],outer)
    configs=[];input_files=[]
    paths={1:PREVIOUS/'02_少量修正项迁移',2:PREVIOUS/'03_医院参数锚定迁移',3:ROOT/'02_加权联合训练',4:ROOT/'03_域特征增强'}
    for i,scope in enumerate(SCOPE_NAMES):
        for j,policy in enumerate(['单独模型评分','原保护联合']):
            k=len(configs);configs.append((scope,policy));eligible=gate&mask[scope];h=hard if j else np.zeros(n,bool)
            baseline=np.zeros(n,bool)
            for f in range(5):
                r=folds[folds['评分来源'].eq('社康重训LR')&folds['使用范围'].eq(scope)&folds['提醒策略'].eq(policy)&folds['外层折'].eq(f)]
                assert len(r)==1;te=outer==f
                baseline[te]=predict(original[te],eligible[te],h[te],float(r.iloc[0]['开发阈值']))
            for m,name in enumerate(METHODS):
                if m==0:pred=baseline
                else:
                    path=paths[m]/f'合并留出提醒_{i}_{j}.npy';pred=np.load(path);input_files.append(path)
                r=table[table['方法'].eq(name)&table['使用范围'].eq(scope)&table['提醒策略'].eq(policy)].iloc[0]
                assert int(pred.sum())==r['提醒次数'] and int((pred&y).sum())==r['捕获数']
                group[:,2+10*k+2*m]=np.bincount(codes,weights=pred,minlength=g)
                group[:,3+10*k+2*m]=np.bincount(codes,weights=pred&y,minlength=g)
    observed=calc(group.sum(axis=0),n);compressed=[];group_audit=[]
    for f in range(5):
        part=group[groupfold==f];patterns,counts=np.unique(part,axis=0,return_counts=True)
        assert np.array_equal(counts@patterns,part.sum(axis=0))
        compressed.append((patterns,counts,len(part)))
        np.savez_compressed(OUT/f'fold{f}_patterns.npz',patterns=patterns,counts=counts)
        group_audit.append({'外层折':f,'患者组数':len(part),'阳性病例数':int(part[:,1].sum()),'统计模式数':len(counts)})
    del df,group,codes
    rng=np.random.default_rng(SEED);boot=np.empty((B,len(observed)))
    for start in range(0,B,100):
        batch=min(100,B-start);draw=np.zeros((batch,42),np.int64)
        for patterns,counts,num in compressed:draw+=rng.multinomial(num,counts/counts.sum(),size=batch)@patterns
        assert (draw[:,1]>0).all();boot[start:start+batch]=calc(draw,n)
        if start%1000==0:print('配对重采样',start+batch,'/',B,flush=True)
    assert np.isfinite(boot).all();np.save(OUT/'5000次配对差值.npy',boot)
    rows=[];index=0
    for scope,policy in configs:
        for method,base in PAIRS:
            for metric in METRICS:
                r={'方法':METHODS[method],'参照':METHODS[base],'使用范围':scope,'提醒策略':policy,'指标':metric,**reference.inference(observed[index],boot[:,index])}
                rows.append(r);index+=1
    statistics=pd.DataFrame(rows);ppv=statistics['指标'].eq('PPV差值');directed=statistics['使用范围'].eq(SCOPE_NAMES[1])
    anchor=statistics['参照'].eq(METHODS[2]); extra=statistics[anchor].copy()
    extra.loc[ppv&anchor,'相对锚定8个PPV_Holm_P']=reference.holm(statistics.loc[ppv&anchor,'近似双侧P'])
    extra.to_csv(OUT/'新增方法相对锚定微调_24项统计.csv',index=False,encoding='utf-8-sig')
    statistics=statistics[~anchor].copy();ppv=statistics['指标'].eq('PPV差值');directed=statistics['使用范围'].eq(SCOPE_NAMES[1])
    assert ppv.sum()==16 and (ppv&directed).sum()==8
    statistics.loc[ppv,'全部16个PPV_Holm_P']=reference.holm(statistics.loc[ppv,'近似双侧P'])
    statistics.loc[ppv&directed,'定向8个PPV_Holm_P']=reference.holm(statistics.loc[ppv&directed,'近似双侧P'])
    statistics['全部48指标_Holm_P']=reference.holm(statistics['近似双侧P'])
    statistics.to_csv(OUT/'全部方法48项统计.csv',index=False,encoding='utf-8-sig')
    directed_stats=statistics[directed];directed_stats.to_csv(OUT/'定向使用24项统计.csv',index=False,encoding='utf-8-sig')
    result=table.copy()
    for idx,row in result.iterrows():
        if row['方法'] not in METHODS[1:]:continue
        r=statistics[statistics['方法'].eq(row['方法'])&statistics['使用范围'].eq(row['使用范围'])&statistics['提醒策略'].eq(row['提醒策略'])&statistics['指标'].eq('PPV差值')].iloc[0]
        for col in ['差值','95%CI下限','95%CI上限','近似双侧P','全部16个PPV_Holm_P','定向8个PPV_Holm_P']:result.loc[idx,'PPV_'+col]=r[col]
    result['数值改善且PPV校正显著']=result['达到90且数值改善']&result['PPV_全部16个PPV_Holm_P'].lt(.05)&result['PPV_差值'].gt(0)
    result.to_csv(ROOT/'数值及统计完整比较.csv',index=False,encoding='utf-8-sig')
    directed_result=result[result['使用范围'].eq(SCOPE_NAMES[1])]
    directed_result.to_csv(ROOT/'定向使用_数值及统计比较.csv',index=False,encoding='utf-8-sig')
    fingerprints={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files}
    source=json.loads((ROOT/'输入只读指纹.json').read_text())
    for path,sha in source.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
    (OUT/'固定预测指纹.json').write_text(json.dumps(fingerprints,ensure_ascii=False,indent=2))
    pd.DataFrame(group_audit).to_csv(OUT/'患者组核验.csv',index=False,encoding='utf-8-sig')
    payload={'rows':result.replace({np.nan:None}).to_dict('records'),'directed':directed_result.replace({np.nan:None}).to_dict('records'),'stats':statistics.replace({np.nan:None}).to_dict('records'),'anchor_stats':extra.replace({np.nan:None}).to_dict('records'),'groups':group_audit}
    (ROOT/'汇总数据.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    text=['# 新增迁移学习方法：结果与统计比较','',
      '新比较源样本加权联合LR、域特征增强FEDA。所有范围、网格和方法在本轮留出结果计算前固定；没有根据测试结果继续加网格。两方法各60次拟合，均在同一5外层/3内层目标社康数据中选参数和阈值，源编码冻结。',
      '与之前一样，全部合格病例78例，捕获至少71例才达到本轮90%目标；源医院53144候选、1859阳性，目标候选不抽样。',
      '|策略|方法|捕获|提醒次数|PPV|PPV差值95%CI（百分点）|Holm16 P|','|---|---|---:|---:|---:|---|---:|']
    for _,r in directed_result.iterrows():
        ci=f"[{r['PPV_95%CI下限']*100:.6f}, {r['PPV_95%CI上限']*100:.6f}]" if pd.notna(r.get('PPV_95%CI下限',np.nan)) else '—'
        p=f"{r['PPV_全部16个PPV_Holm_P']:.4f}" if pd.notna(r.get('PPV_全部16个PPV_Holm_P',np.nan)) else '—'
        text.append(f"|{r['提醒策略']}|{r['方法']}|{int(r['捕获数'])}/78|{int(r['提醒次数']):,}|{r['PPV']:.4%}|{ci}|{p}|")
    text+=['','## 如何判断','',
      '“数值改善”定义为同条件下达到≥90%捕获、提醒更少、PPV更高；不代表敏感性非劣。若捕获下降但仍过90%，必须明确报告取舍。',
      '新增方法不保证胜过前轮参数锚定模型；即使优于直接训练，也应与前轮更强基线比较，不只挑较弱参照。',
      'PPV统计同时覆盖四类迁移×四条件共16次，用Holm16；定向八次Holm8另列。5000次固定预测的折内患者组配对Bootstrap，basic CI及中心化近似双侧P，沿用前轮公式。所有48指标和原始P保留，不只检验最好者。',
      '扩展了比较族，不能把前轮Holm2与本轮Holm16 P直接混为一谈。CI为边际区间而非同时区间。',
      '统计仍条件于已训练模型和参数选择，未覆盖重训与反复探索不确定性；该数据不是新增独立外部验证。源目标跨机构患者/episode重叠未核验，可能存在泄漏风险。',
      '联合alpha=0是固定医院表示后仅用社康标签的消融；若被选中，不能宣称源医院样本联合训练带来收益。逐折源权重在源权重实际选择_逐折.csv。FEDA学习共用与域特有参数，不强迫目标接近医院。',
      '目前保存各折研究模型，不自动生成最终统一部署包，不覆盖现有医院或社康工程交付。',
      '全就诊提醒率在Bootstrap中按有效记录占比固定标准化，PPV与敏感性不受影响。跨患者组独立假设与机构组合键局限均沿用前轮。']
    improved=directed_result[directed_result['方法'].isin(METHODS[-2:])&directed_result['达到90且数值改善']]
    text+=['','## 新方法数值结果','',f'新增定向配置中，{len(improved)}项达到预设数值改善条件。是否比前轮锚定模型更好，需同时看同策略的捕获与提醒，不按PPV单项决定。']
    (ROOT/'其他迁移方法结果解读.md').write_text('\n'.join(text),encoding='utf-8')
    print(directed_result[['方法','提醒策略','捕获数','提醒次数','PPV','PPV_全部16个PPV_Holm_P','达到90且数值改善','数值改善且PPV校正显著']].to_string(index=False),flush=True)
if __name__=='__main__':main()
