"""比较相同外层留出患者、相同范围/提醒策略；不在外层重调阈值。"""
from pathlib import Path
import sys,hashlib,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transfer_core import ROOT,STUDY,load_meta,scopes,SCOPE_NAMES,predict,choose_threshold,metrics,RAW_N,save_json

def main():
    df=load_meta();n=len(df);y=df['双热阳性'].to_numpy(bool);gate=df['建模候选'].to_numpy(bool)
    hard=df['硬规则保护'].to_numpy(bool);scope_masks=scopes(df)
    previous=STUDY/'03_futian_baselines'
    hospital=df['新医院风险分数'].to_numpy()
    lr=np.load(previous/'02_local_logistic_regression/外层留出风险分数.npy',mmap_mode='r')
    rows=[];fold_rows=[]
    for method in ['医院固定模型调阈值','社康直接训练LR']:
        for scope in SCOPE_NAMES:
            eligible=gate&scope_masks[scope]
            for policy in ['单独模型评分','原保护联合']:
                h=hard if policy=='原保护联合' else np.zeros(n,bool);out=np.zeros(n,bool)
                for fold in range(5):
                    tr=df.outer.ne(fold).to_numpy();te=~tr
                    if method=='社康直接训练LR':
                        dev=np.load(previous/f'02_local_logistic_regression/outer_{fold}_development_oof.npy',mmap_mode='r');test=lr
                    else:dev=test=hospital
                    th,ok=choose_threshold(y[tr],dev[tr],eligible[tr],h[tr])
                    out[te]=predict(test[te],eligible[te],h[te],th)
                    fold_rows.append({'方法':method,'使用范围':scope,'提醒策略':policy,'外层折':fold,'开发阈值':th,'开发满足90%':ok,**metrics(df.loc[te],out[te],eligible[te])})
                r={'方法':method,'使用范围':scope,'提醒策略':policy,**metrics(df,out,eligible)}
                r['每千全部原始就诊提醒数']=r['提醒次数']/RAW_N*1000;rows.append(r)
    names={'lowdim':'医院评分＋少量修正项','anchored':'医院参数锚定微调'}
    for folder in ['02_少量修正项迁移','03_医院参数锚定迁移']:
        data=pd.read_csv(ROOT/folder/'合并结果.csv')
        for _,r in data.iterrows():
            suffix=f'{SCOPE_NAMES.index(r["使用范围"])}_{int(r["提醒策略"]=="原保护联合")}'
            pred=np.load(ROOT/folder/f'合并留出提醒_{suffix}.npy')
            check=metrics(df,pred,gate&scope_masks[r['使用范围']])
            for key in ['捕获数','提醒次数','敏感性','PPV']:assert np.isclose(r[key],check[key])
        data['方法']=data['方法'].map(names);rows.extend(data.to_dict('records'))
        fr=pd.read_csv(ROOT/folder/'外层分折结果.csv');fr['方法']=fr['方法'].map(names);fold_rows.extend(fr.to_dict('records'))
    table=pd.DataFrame(rows)
    assert len(table)==16 and table['病例数'].eq(78).all()
    assert table['提醒次数'].eq(table['捕获数']+table['假阳性数']).all()
    deltas=[]
    for _,r in table.iterrows():
        baseline=table[table['方法'].eq('社康直接训练LR')&table['使用范围'].eq(r['使用范围'])&table['提醒策略'].eq(r['提醒策略'])].iloc[0]
        r=r.to_dict();r['相对社康直接训练_捕获数变化']=r['捕获数']-baseline['捕获数'];r['相对社康直接训练_提醒变化']=r['提醒次数']-baseline['提醒次数']
        r['相对社康直接训练_提醒减少比例']=1-r['提醒次数']/baseline['提醒次数']
        r['相对社康直接训练_PPV变化']=r['PPV']-baseline['PPV']
        r['达到90且提醒更少且PPV更高']=bool(r['敏感性']>=.9 and r['提醒次数']<baseline['提醒次数'] and r['PPV']>baseline['PPV'])
        deltas.append(r)
    table=pd.DataFrame(deltas).sort_values(['使用范围','提醒策略','提醒次数'])
    table.to_csv(ROOT/'迁移学习与直接训练_配对条件比较.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(fold_rows).to_csv(ROOT/'全部方法_逐折评价.csv',index=False,encoding='utf-8-sig')
    # 复核旧目标LR的两个已公布数字，避免读错模型或折号。
    a=table[table['方法'].eq('社康直接训练LR')&table['使用范围'].eq(SCOPE_NAMES[0])&table['提醒策略'].eq('单独模型评分')].iloc[0]
    b=table[table['方法'].eq('社康直接训练LR')&table['使用范围'].eq(SCOPE_NAMES[1])&table['提醒策略'].eq('原保护联合')].iloc[0]
    assert (int(a['捕获数']),int(a['提醒次数']))==(71,92401)
    assert (int(b['捕获数']),int(b['提醒次数']))==(72,75071)
    fingerprints=json.loads((ROOT/'输入只读指纹.json').read_text())
    for path,sha in fingerprints.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
    logs=[]
    for folder in ['02_少量修正项迁移','03_医院参数锚定迁移']:
        l=pd.read_csv(ROOT/folder/'全部拟合记录.csv');assert len(l)==60 and l['converged'].eq(True).all();logs.append(l)
    log=pd.concat(logs,ignore_index=True)
    out=ROOT/'结果';out.mkdir(exist_ok=True)
    save_json({'rows':table.replace({np.nan:None}).to_dict('records'),'folds':pd.DataFrame(fold_rows).replace({np.nan:None}).to_dict('records'),'logs':log.replace({np.nan:None}).to_dict('records')},out/'汇总数据.json')
    text=['# 迁移学习尝试结果：与社康直接训练比较','',
      '本轮比较两种迁移：医院评分加少量修正项、全部系数向医院参数收缩的微调。源医院模型不变，均采用原78例和全量有效就诊，使用原患者组合键外层5折、内层3折。每次训练不抽样候选对照。',
      '每种迁移方法每个外层在开发部分的三折OOF中选择惩罚强度和阈值，然后预测外层留出。每例只用其外层留出预测评价；合并分母78，达到90%至少捕获71例。',
      '本轮在原数据已反复探索且7—11月范围已被查看后进行，不是独立新数据验证。未新增月份搜索，未根据留出结果补词或改排除。',
      '## 完整比较','',
      '|范围|提醒策略|方法|捕获|提醒次数|PPV|每千原始就诊提醒|达到90%|','|---|---|---|---:|---:|---:|---:|---|']
    for _,r in table.iterrows():text.append(f"|{r['使用范围']}|{r['提醒策略']}|{r['方法']}|{int(r['捕获数'])}/78|{int(r['提醒次数']):,}|{r['PPV']:.4%}|{r['每千全部原始就诊提醒数']:.2f}|{'是' if r['敏感性']>=.9 else '否'}|")
    winners=table[table['方法'].isin(names.values())&table['达到90且提醒更少且PPV更高']]
    text+=['','## 判断','']
    if len(winners):
        text.append('在以下同范围、同提醒策略条件下，迁移达到了本轮≥90%捕获目标，并较直接训练提醒更少、PPV更高：')
        for _,r in winners.iterrows():text.append(f"- {r['使用范围']}；{r['提醒策略']}；{r['方法']}：{int(r['捕获数'])}/78，提醒{int(r['提醒次数']):,}，PPV{r['PPV']:.4%}；提醒较直接训练减少{r['相对社康直接训练_提醒减少比例']:.2%}。")
    else:text.append('两种迁移在本轮预定条件下，没有得到同时满足“捕获≥90%、提醒较同条件社康直接训练更少、PPV更高”的方案。不能因为迁移方法更复杂就宣称优于直接训练。')
    text+=['','## 解释及限制','',
      '惩罚强度不是只根据测试集选择；各折选择明细另存。源医院词表、填补和scaler冻结；直接社康LR则在各训练折重建词表。这是在比较两条完整管线，不是只更换一个惩罚项的纯消融实验。',
      '方法A不是只做截距校准：除源评分外，预先指定的9个临床/季节变量可改变排序。方法B显式惩罚偏离医院参数，不是仅用医院参数初始化后无限制训练。',
      '正负训练损失各占0.5，仍需以自然分布对照评价；输出是筛查分数，不自动成为真实患病概率。',
      '门控与定向范围外阳性仍计入漏诊；同患者组不跨折，但组合键不能保证跨机构同一患者识别。每千全部原始就诊分母4,580,466；有效就诊另列，不能改成候选分母。',
      '本次未完成源医院与目标社康之间的跨机构患者及同病程去重核查，不能据此声称源目标之间已经证实完全患者独立；论文应报告该限制或后续补充核验。',
      '保护联合与单独评分分开，避免保护提醒量掩盖模型本身的改变。所有比较均报告未达90%的方案，不能只挑PPV较高者。',
      '已保存每折研究模型与分数，未自动拟合一个全量最终部署包。若选择某固定方案，仍需再确定全量拟合与统一部署阈值；不覆盖已交付医院或社康模型。',
      f'全部{len(log)}次拟合收敛；源模型、共同评价数据和原社康LR留出评分指纹均未变。',
      '', '## 程序与输出','',
      'scripts下01准备、02少量修正项、03参数锚定、04汇总，test_transfer为单元测试；transfer_core定义明确的损失和梯度。两个方法目录保存各折模型、开发OOF、留出分数、强度选择及合并提醒；结果目录保存Excel。']
    (ROOT/'迁移学习结果解读.md').write_text('\n'.join(text),encoding='utf-8')
    save_json({'病例数':78,'配置数':16,'拟合数':len(log),'原输入指纹不变':True,'基线数字复现':True,'达到90且优于同条件直接训练的迁移配置数':len(winners)},ROOT/'最终核验.json')
    print(table[['方法','使用范围','提醒策略','捕获数','提醒次数','PPV','达到90且提醒更少且PPV更高']].to_string(index=False),flush=True)
if __name__=='__main__':main()
