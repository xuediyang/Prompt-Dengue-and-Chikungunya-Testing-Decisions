"""完整保存新旧数值，不根据外层结果继续改参数网格。"""
from pathlib import Path
import sys,hashlib,json
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from new_methods import ROOT,PREVIOUS,SCOPE_NAMES

def main():
    old=pd.read_csv(PREVIOUS/'迁移学习与直接训练_配对条件比较.csv')
    keep=[c for c in old.columns if not c.startswith('相对社康') and c!='达到90且提醒更少且PPV更高']
    frames=[old[keep]]
    labels={'02_加权联合训练':'源样本加权联合LR','03_域特征增强':'域特征增强FEDA'}
    for folder,name in labels.items():
        part=pd.read_csv(ROOT/folder/'合并结果.csv');part['方法']=name;frames.append(part)
        fits=pd.read_csv(ROOT/folder/'全部拟合记录.csv');assert len(fits)==60 and fits['converged'].eq(True).all()
    all_rows=pd.concat(frames,ignore_index=True)
    result=[]
    for _,r in all_rows.iterrows():
        base=old[old['方法'].eq('社康直接训练LR')&old['使用范围'].eq(r['使用范围'])&old['提醒策略'].eq(r['提醒策略'])].iloc[0]
        row=r.to_dict();row['捕获变化']=int(r['捕获数']-base['捕获数']);row['提醒变化']=int(r['提醒次数']-base['提醒次数'])
        row['提醒减少比例']=1-r['提醒次数']/base['提醒次数'];row['PPV变化']=r['PPV']-base['PPV']
        row['达到90且数值改善']=bool(r['敏感性']>=.9 and r['提醒次数']<base['提醒次数'] and r['PPV']>base['PPV'])
        result.append(row)
    table=pd.DataFrame(result).sort_values(['使用范围','提醒策略','提醒次数'])
    assert len(table)==24 and table['病例数'].eq(78).all()
    assert table['提醒次数'].eq(table['捕获数']+table['假阳性数']).all()
    table.to_csv(ROOT/'六条路线完整数值比较.csv',index=False,encoding='utf-8-sig')
    directed=table[table['使用范围'].eq(SCOPE_NAMES[1])]
    directed.to_csv(ROOT/'定向使用数值比较.csv',index=False,encoding='utf-8-sig')
    selections=pd.read_csv(ROOT/'02_加权联合训练/外层分折结果.csv')
    selections.to_csv(ROOT/'源权重实际选择_逐折.csv',index=False,encoding='utf-8-sig')
    fingerprints=json.loads((ROOT/'输入只读指纹.json').read_text())
    for path,sha in fingerprints.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
    (ROOT/'数值比较核验.json').write_text(json.dumps({'配置数':24,'病例数':78,'新增拟合数':120,'原输入不变':True,'数值改善的新配置数':int(table[table['方法'].isin(labels.values())]['达到90且数值改善'].sum())},ensure_ascii=False,indent=2))
    print(directed[['方法','提醒策略','捕获数','提醒次数','PPV','达到90且数值改善']].to_string(index=False),flush=True)
if __name__=='__main__':main()
