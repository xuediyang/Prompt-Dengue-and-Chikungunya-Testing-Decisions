"""Collect fixed comparisons and replay the hospital's unchanged threshold."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from new_methods import ROOT, STUDY, SCOPE_NAMES, load_meta, scopes, predict, metrics, RAW_N

def main():
    df=load_meta()
    threshold=float(pd.read_csv(STUDY/'新医院模型时间验证结果.csv').iloc[0]['阈值'])
    table=pd.read_csv(ROOT/'数值及统计完整比较.csv')
    assert len(table)==24
    rows=table.to_dict('records'); masks=scopes(df)
    for scope in SCOPE_NAMES:
        eligible=df['建模候选'].to_numpy(bool)&masks[scope]
        for policy in ['单独模型评分','原保护联合']:
            hard=df['硬规则保护'].to_numpy(bool) if policy=='原保护联合' else False
            pred=predict(df['新医院风险分数'].to_numpy(),eligible,hard,threshold)
            rows.append({'方法':'医院模型直接使用','使用范围':scope,'提醒策略':policy,'原医院阈值':threshold,**metrics(df,pred,eligible)})
    result=pd.DataFrame(rows)
    assert len(result)==28 and result['病例数'].eq(78).all()
    assert result['提醒次数'].eq(result['捕获数']+result['假阳性数']).all()
    stats=ROOT/'统计学比较'
    def records(frame):return frame.astype(object).where(pd.notna(frame),None).to_dict('records')
    payload={'rows':records(result),'stats':records(pd.read_csv(stats/'全部方法48项统计.csv')),'anchor':records(pd.read_csv(stats/'新增方法相对锚定微调_24项统计.csv')),'raw':RAW_N,'valid':len(df),'threshold':threshold}
    (ROOT/'.build/total_data.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(result[result['方法'].eq('医院模型直接使用')][['使用范围','提醒策略','捕获数','提醒次数','PPV']].to_string(index=False))
if __name__=='__main__':main()
