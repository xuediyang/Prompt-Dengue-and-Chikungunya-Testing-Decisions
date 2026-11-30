"""诊断前筛查研究资格，必须先于泄漏词删除执行，禁止用最终诊断列决定。"""
import re

DISEASE=r'(?:登革热|登革病毒|dengue|基孔肯雅热|基孔肯亚热|基孔肯雅|基孔肯亚|肯雅热|chikungunya|chikv)'
OUTSIDE=r'(?:外院|他院|其他医院|其它医院|市三院|上级医院|外地医院)'
HISTORY=r'(?:既往|去年|前年|往年|数年前|\d+年前|童年|幼年)'
ADMIN=r'(?:病假单|病假条|请假证明|开证明|隔离证明|居家隔离|确诊后随访|确诊后复诊|解除隔离)'
RECHECK=r'(?:现来.{0,8}复核|来诊复核|来院复核|前来复核|阳性.{0,12}复查|阳性.{0,12}复核|结果.{0,8}复核|转来.{0,8}复核)'

def eligibility(chief,description,config=None):
    config=config or {}
    DISEASE=config.get('DISEASE',globals()['DISEASE'])
    OUTSIDE=config.get('OUTSIDE',globals()['OUTSIDE'])
    HISTORY=config.get('HISTORY',globals()['HISTORY'])
    ADMIN=config.get('ADMIN',globals()['ADMIN'])
    RECHECK=config.get('RECHECK',globals()['RECHECK'])
    text='。'.join('' if x is None or str(x).lower()=='nan' else str(x) for x in [chief,description])
    if not re.search(DISEASE,text,re.I):return {'排除':False,'原因':'','待审核':False,'证据':''}
    clauses=re.split(r'[。；;\n\r]',text)
    uncertain=[]
    for clause in clauses:
        if not re.search(DISEASE,clause,re.I):continue
        if re.search(HISTORY,clause):
            uncertain.append('既往病史或时点待审核：'+clause);continue
        if re.search(r'(?:未|尚未|没有|并未|不能|排除|否认).{0,3}确诊',clause):continue
        confirmed=bool(re.search(OUTSIDE+r'.{0,22}(?:已经|已)确诊(?:为|感染)?[^。；;]{0,10}'+DISEASE,clause,re.I))
        if confirmed and re.search(ADMIN,text):
            return {'排除':True,'原因':'外院已确诊后行政或管理就诊','待审核':False,'证据':clause}
        positive=bool(re.search(DISEASE+r'[^。；;，,]{0,18}(?:可疑阳性|弱阳性|阳性)',clause,re.I))
        if positive and re.search(OUTSIDE,clause) and re.search(RECHECK,text):
            return {'排除':True,'原因':'既有外院双热阳性或可疑阳性结果后复核','待审核':False,'证据':clause}
        if confirmed or positive or re.search(r'确诊|阳性|复核|病假',clause):uncertain.append(clause)
    return {'排除':False,'原因':'','待审核':bool(uncertain),'证据':'；'.join(uncertain)}

def apply_eligibility(df,chief='主诉',description='症状描述'):
    import pandas as pd
    result=pd.DataFrame([eligibility(a,b) for a,b in zip(df[chief].fillna(''),df[description].fillna(''))],index=df.index)
    out=df.copy()
    for col in result:out['诊断前资格_'+col]=result[col]
    return out

if __name__=='__main__':
    tests=[
        ('患者前来咨询健康问题','居民表示其在外院已确诊为基孔肯雅热，居民要求开病假单。',True),
        ('流涕咽痛','今天上午在市三院检查登革热可疑阳性，现来诊复核。',True),
        ('发热','疑似登革热，拟查核酸。',False),
        ('发热','外院尚未确诊登革热，来我院就诊。',False),
        ('发热','去年外院已确诊为登革热，要求开病假单。',False),
        ('发热','流感核酸阳性，疑似登革热。',False),
        ('皮疹','皮疹、过敏性皮炎？基孔肯雅热？',False),
        ('发热','外院登革热核酸阴性，现来诊复核。',False),
    ]
    for chief,desc,expected in tests:assert eligibility(chief,desc)['排除']==expected,(chief,desc)
    print('资格规则8个边界测试通过')
