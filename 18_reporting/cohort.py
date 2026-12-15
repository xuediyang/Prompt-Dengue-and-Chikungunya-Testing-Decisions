from pathlib import Path
import pandas as pd,numpy as np,json
root=Path(__file__).resolve().parent
p=root.parent
def one(g):return next(p.glob(g))
h=pd.read_pickle(one('01*/intermediate/05_step2_all*'))
df=pd.read_parquet(one('03*/00*/共同评价数据.parquet'),columns=['就诊月份','建模候选','双热阳性','病种','症状_发热','症状_皮疹','症状_关节肌肉痛','outer','patient_group']+[f'inner_{i}' for i in range(5)])
for i in range(5):
 sub=df[df.outer!=i]
 assert sub.groupby('patient_group')['inner_'+str(i)].nunique().max()==1 and sub['inner_'+str(i)].nunique()==3
assert df.groupby('patient_group').outer.nunique().max()==1
scope=df.建模候选 & df.就诊月份.between(7,11) & df[['症状_发热','症状_皮疹','症状_关节肌肉痛']].any(axis=1)
assert df.loc[df.建模候选.astype(bool),'双热阳性'].sum()==77
assert df.建模候选.sum()==687661
fmonths=df.groupby('就诊月份').双热阳性.sum()
print('months',fmonths.to_dict())
ages=[];sites=set();zs=zzms=0
for file in sorted(p.glob('02*/intermediate/03_cleaned/*.parquet')):
 a=pd.read_parquet(file,columns=['YLJGDM','年龄','ZS','ZZMS'])
 sites.update(a.YLJGDM.dropna().unique())
 ages.extend(a.年龄.values)
 zs+=a.ZS.fillna('').str.strip().eq('').sum()
 zzms+=a.ZZMS.fillna('').str.strip().eq('').sum()
def stats(a):
 a=pd.to_numeric(a,errors='coerce')
 a=a.where(a.between(0,120))
 return [*a.quantile([.5,.25,.75]),(a<18).sum(),((a>=18)&(a<65)).sum(),(a>=65).sum(),a.isna().sum()]
def diseases(a,key):
 return [a.双热阳性.sum()]+[a.loc[a[key].eq(t),'双热阳性'].sum() for t in ('登革热','基孔肯雅热')]
H=[len(h),h.YLJGDM.nunique(),len(pd.read_pickle(one('01*/intermediate/05_step2_candidates*'))),h.就诊日期时间.dt.month.between(7,11).sum(),*stats(h.年龄),h.SEX_ID_CARD.eq('女').sum(),h.SEX_ID_CARD.eq('男').sum(),h.SEX_ID_CARD.isna().sum(),h.主诉.fillna('').eq('').sum(),h.症状描述.fillna('').eq('').sum(),*diseases(h,'病例来源病种')]
F=[len(df),len(sites),df.建模候选.sum(),df.就诊月份.between(7,11).sum(),*stats(pd.Series(ages)),None,None,None,zs,zzms,*diseases(df,'病种')]
assert len(ages)==len(df)
print(H,F)
flow=[]
a=pd.read_excel(one('01*/results/01*.xlsx'))
flow.append([a.原始记录数.sum(),a.loc[a.数据集.str.endswith("病例"),'原始记录数'].sum()])
for pat in ['01_standard','02_before','02_label','04_sym','05_step2_candidates']:
 a=pd.read_pickle(one('01*/intermediate/'+pat+'*'))
 if pat=='04_sym':a=a[a.第一层通过]
 flow.append([len(a),a.双热阳性.sum()])
print(flow)
(root/'counts.json').write_text(json.dumps(dict(H=H,F=F,flow=flow,scope=[scope.sum(),df.双热阳性[scope].sum()],monthly=fmonths.tolist()),default=int))
