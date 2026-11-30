"""路线1：冻结原医院模型，开发部分选90%阈值，留出部分只评价。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'00_shared_cohort_and_folds'))
from analysis_core import load_meta,choose_threshold,predict,metrics,export_table,save_json

def main():
    df=load_meta();pred=np.zeros(len(df),bool);rows=[];configs=[]
    score=df['新医院风险分数'].to_numpy();gate=df['建模候选'].to_numpy(bool);hard=df['硬规则保护'].to_numpy(bool);y=df['双热阳性'].to_numpy(bool)
    for fold in range(5):
        train=df.outer.ne(fold).to_numpy();test=~train
        threshold,ok=choose_threshold(y[train],score[train],gate[train],hard[train])
        pred[test]=predict(score[test],gate[test],hard[test],threshold)
        row={'外层折':fold,'开发阈值':threshold,'开发可满足90%':ok,**metrics(df.loc[test],pred[test],gate[test])};rows.append(row);configs.append(row)
        print(row,flush=True)
    folder=Path(__file__).resolve().parent
    export_table(pd.DataFrame(rows),folder,'分折结果')
    export_table(pd.DataFrame([metrics(df,pred,gate)]),folder,'外层合并结果')
    pd.DataFrame({'row_index':df.row_index,'提醒':pred}).to_parquet(folder/'留出提醒.parquet',index=False)
    save_json(configs,folder/'分折阈值.json')
if __name__=='__main__':main()
