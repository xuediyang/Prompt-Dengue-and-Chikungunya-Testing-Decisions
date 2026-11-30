"""共同指标定义；各路线仍由自己的程序执行，不由此文件驱动训练。"""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / '00_shared_cohort_and_folds'
TARGET = .90
RAW_N = 4580466
SYMPTOMS = ['症状_发热','症状_皮疹','症状_关节肌肉痛','症状_全身疼痛','症状_白细胞减少','症状_出血','症状_头痛','症状_乏力','症状_胃肠道','症状_呼吸道']
FEATURES = SYMPTOMS + ['流行病学线索','强症状任一','弱症状任一','登革热样入口','基孔肯雅热样入口','硬规则保护']

def load_meta():
    return pd.read_parquet(COMMON/'共同评价数据.parquet')

def scopes(df):
    fever = df['症状_发热'].to_numpy(bool)
    rash = df['症状_皮疹'].to_numpy(bool)
    joint = df['症状_关节肌肉痛'].to_numpy(bool)
    other = df[['症状_皮疹','症状_关节肌肉痛','症状_头痛','症状_乏力','症状_胃肠道','流行病学线索']].any(axis=1).to_numpy()
    symptoms = {'全候选':np.ones(len(df),bool),'发热':fever,'发热伴其他线索':fever&other,'皮疹或关节肌肉痛':rash|joint,'三核心至少两项':fever.astype(int)+rash.astype(int)+joint.astype(int)>=2,'关节肌肉痛':joint,'补充_发热或皮疹或关节肌肉痛':fever|rash|joint,'补充_发热或关节肌肉痛':fever|joint}
    months = df['就诊月份'].to_numpy()
    periods = {'全年':np.ones(len(df),bool),'6至11月':(months>=6)&(months<=11),'7至11月':(months>=7)&(months<=11),'8至11月':(months>=8)&(months<=11)}
    return {f'{a}__{b}': x&y for a,x in periods.items() for b,y in symptoms.items()}

def choose_threshold(y, score, eligible, hard):
    """在全部开发病例分母下满足90%；对照不参与阈值数值拟合。"""
    y = np.asarray(y,bool)
    required = math.ceil(TARGET*int(y.sum())-1e-10)
    captured = y & eligible & hard
    need = required-int(captured.sum())
    possible = y & eligible
    feasible = int(possible.sum())>=required and required>0
    if not feasible:
        return float('-inf'), False
    if need<=0:
        return float('inf'), True
    positive_scores = np.asarray(score)[possible & ~hard]
    return float(np.sort(positive_scores)[-need]), True

def predict(score, eligible, hard, threshold):
    return np.asarray(eligible,bool) & (np.asarray(hard,bool) | (np.asarray(score)>=threshold))

def metrics(df, pred, eligible=None):
    y=df['双热阳性'].to_numpy(bool)
    pred=np.asarray(pred,bool)
    tp=int((pred&y).sum()); fp=int((pred&~y).sum()); npos=int(y.sum()); alerts=tp+fp
    result={'评价记录数':len(df),'病例数':npos,'捕获数':tp,'漏诊数':npos-tp,'提醒次数':alerts,'假阳性数':fp,'敏感性':tp/npos if npos else np.nan,'PPV':tp/alerts if alerts else np.nan,'每捕获1例提醒数':alerts/tp if tp else np.nan,'每千有效就诊提醒数':alerts/len(df)*1000,'留出是否达到90%':tp>=math.ceil(.9*npos-1e-10) if npos else False}
    for disease in ['登革热','基孔肯雅热']:
        m=y & df['病种'].eq(disease).to_numpy()
        result[disease+'病例数']=int(m.sum()); result[disease+'捕获数']=int((m&pred).sum())
        result[disease+'敏感性']=int((m&pred).sum())/int(m.sum()) if m.sum() else np.nan
    if eligible is not None:
        en=int(np.asarray(eligible,bool).sum())
        result['范围内候选记录数']=en
        result['范围外或门控漏诊数']=int((y&~np.asarray(eligible,bool)).sum())
        result['每千范围内候选提醒数']=alerts/en*1000 if en else np.nan
    return result

def export_table(frame, folder, stem):
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    frame.to_csv(folder/(stem+'.csv'),index=False,encoding='utf-8-sig')
    with pd.ExcelWriter(folder/(stem+'.xlsx'),engine='openpyxl') as writer:
        frame.to_excel(writer,index=False,sheet_name='结果')
        ws=writer.book['结果'];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        from openpyxl.styles import PatternFill,Font
        for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='164E7A');cell.font=Font(color='FFFFFF',bold=True)
        for column in ws.columns:
            name=str(column[0].value)
            ws.column_dimensions[column[0].column_letter].width=min(46,max(16,len(name)*2+3))
            if '敏感性' in name or name=='PPV':
                for cell in column[1:]:cell.number_format='0.0000%' if name=='PPV' else '0.00%'
    return frame

def save_json(obj,path):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
