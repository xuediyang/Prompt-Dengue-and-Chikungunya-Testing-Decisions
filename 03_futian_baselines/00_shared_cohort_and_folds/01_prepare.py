"""第一步：复用已清理的全部社康记录，重新建立病例和对照统一的患者折。"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from analysis_core import ROOT,COMMON,FEATURES,export_table,save_json

PROJECT=ROOT.parent.parent
SOURCE=ROOT.parent/'02_futian_preprocessing/intermediate/03_cleaned'
SCORES=SOURCE.parent/'08_baseline_predictions'
KEY='严格本院患者键'

def group_number(value):
    return int.from_bytes(hashlib.sha256(('ppv20261103:'+str(value)).encode()).digest()[:8],'little')

def main():
    fields=['行级记录键',KEY,'严格本院患者键可用','精确就诊键','双热阳性','病种','年龄','就诊月份','合并文本_建模']
    cases=pd.read_parquet(SOURCE/'cases.parquet',columns=fields)
    def get_groups(part):
        keys=part[KEY].where(part['严格本院患者键可用'].eq(1),part['精确就诊键'])
        keys=keys.where(keys.notna()&keys.ne(''),part['行级记录键'])
        return keys.map(group_number).to_numpy(np.uint64)
    cases['patient_group']=get_groups(cases)
    labels=cases.groupby('patient_group')['病种'].agg(lambda x:'+'.join(sorted(set(x))))
    outer_map={}
    inner_maps=[]
    for disease in sorted(labels.unique()):
        groups=sorted(labels[labels.eq(disease)].index)
        for i,g in enumerate(groups):outer_map[int(g)]=i%5
    for outer in range(5):
        mapping={}
        for disease in sorted(labels.unique()):
            gs=sorted(g for g in labels[labels.eq(disease)].index if outer_map[int(g)]!=outer)
            for i,g in enumerate(gs):mapping[int(g)]=i%3
        inner_maps.append(mapping)
    meta=[];text=[];audit=[];offset=0
    for file in sorted(SOURCE.glob('*.parquet')):
        part=pd.read_parquet(file,columns=fields)
        scored=pd.read_parquet(SCORES/file.name,columns=['行级记录键','建模候选','新医院风险分数']+FEATURES)
        part=part.merge(scored,on='行级记录键',how='left',validate='one_to_one',sort=False)
        for col in ['建模候选']+FEATURES:part[col]=part[col].fillna(0).astype('int8')
        groups=get_groups(part)
        part['patient_group']=groups
        part['outer']=[outer_map.get(int(g),int(g)%5) for g in groups]
        for f,mapping in enumerate(inner_maps):part[f'inner_{f}']=[mapping.get(int(g),(int(g)//5)%3) for g in groups]
        part['row_index']=np.arange(offset,offset+len(part));offset+=len(part)
        candidate=part['建模候选'].eq(1)
        text.append(part.loc[candidate,['row_index','合并文本_建模']].copy())
        part=part.drop(columns=[KEY,'严格本院患者键可用','精确就诊键','合并文本_建模'])
        part['新医院风险分数']=pd.to_numeric(part['新医院风险分数'],errors='coerce').fillna(0)
        meta.append(part)
        audit.append({'源分片':file.name,'记录数':len(part),'病例数':int(part['双热阳性'].sum()),'候选数':int(candidate.sum())})
        print(file.name,len(part),'候选',int(candidate.sum()),flush=True)
    df=pd.concat(meta,ignore_index=True);texts=pd.concat(text,ignore_index=True)
    assert df['双热阳性'].sum()==len(cases) and df['行级记录键'].is_unique
    # Preserve only the published patient-split assignments, not old predictors.
    ref=ROOT.parent/'inputs/fixed_folds.parquet'
    keys=['outer']+[f'inner_{j}' for j in range(5)]
    check=['row_index','双热阳性','病种','年龄','就诊月份','建模候选']+FEATURES
    old=pd.read_parquet(ref,columns=check+['patient_group']+keys)
    assert len(df)==len(old)
    for k in check:
        pd.testing.assert_series_equal(df[k].reset_index(drop=True),old[k].reset_index(drop=True),check_dtype=False,check_exact=True)
    left=pd.factorize(df.patient_group,sort=False)[0]
    right=pd.factorize(old.patient_group,sort=False)[0]
    assert np.array_equal(left,right) and (left>=0).all()
    print('Row checks and group partition passed',len(df),len(np.unique(left)),flush=True)
    df[keys]=old[keys].reset_index(drop=True)
    df[['row_index']+keys].to_parquet(COMMON/'verified_split_manifest.parquet',index=False)
    del old,left,right
    assert df.groupby('patient_group')['outer'].nunique().max()==1
    for f in range(5):assert df[df.outer.ne(f)].groupby('patient_group')[f'inner_{f}'].nunique().max()==1
    df.to_parquet(COMMON/'共同评价数据.parquet',index=False)
    texts.to_parquet(COMMON/'候选文本.parquet',index=False)
    export_table(pd.DataFrame(audit),COMMON,'输入分片审计')
    folds=[]
    for f in range(5):
        train=df[df.outer.ne(f)];test=df[df.outer.eq(f)]
        overlap=np.intersect1d(train.patient_group.unique(),test.patient_group.unique())
        assert not len(overlap)
        folds.append({'外层折':f,'开发病例数':int(train['双热阳性'].sum()),'留出病例数':int(test['双热阳性'].sum()),'开发记录数':len(train),'留出记录数':len(test),'患者组重叠数':len(overlap)})
    export_table(pd.DataFrame(folds),COMMON,'患者统一分折核验')
    packs=[COMMON/'verified_split_manifest.parquet']
    save_json({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in packs},COMMON/'原模型只读指纹.json')
    save_json({'原始就诊数':4580466,'有效就诊数':len(df),'双热病例数':int(df['双热阳性'].sum()),'建模候选数':len(texts),'患者组数':df.patient_group.nunique(),'分折说明':'原试验和version4行级哈希不同，不强行关联；本轮由原版严格本院患者键重新统一分折。病例组近似分病种均衡，所有对照同一患者继承相同折号。','输入目录':str(SOURCE),'候选范围':list(__import__('analysis_core').scopes(df).keys())},COMMON/'数据与固定设计.json')

if __name__=='__main__':main()
