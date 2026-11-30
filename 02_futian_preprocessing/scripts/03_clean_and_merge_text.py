
from __future__ import annotations
import json, math, re, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import MaxAbsScaler
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[1]
DATA_DIR = PROJECT_ROOT / "数据"
INFO_DIR = PROJECT_ROOT / "资料"
INTERMEDIATE = ROOT / "intermediate"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
for _p in [INTERMEDIATE, RESULTS, MODELS]:
    _p.mkdir(parents=True, exist_ok=True)

TEXT_MISSING_VALUES = {"", "nan", "none", "null", "na", "n/a", "无", "未填写", "未填", "/", "\\", "-", "--"}
LEAK_PATTERNS = [r"登革热", r"古典登革热", r"登革病毒", r"dengue", r"基孔肯雅热", r"基孔肯亚热", r"基孔肯雅", r"基孔肯亚", r"肯雅热", r"chikungunya", r"chikv", r"ns1", r"igm", r"igg", r"核酸", r"抗原", r"抗体", r"报卡", r"传染病卡", r"疾控", r"流调", r"cdc"]
LEAK_SENTENCE_PATTERNS = [
    # 只删除检测/诊断相关短语本身，不吞掉前面的症状。例如“发热3天查登革热NS1阳性”保留“发热3天”。
    r"(?:查|检查|检测|检验|提示|结果|考虑|疑似|排查|完善|复查|查了|已查|筛查)?(?:登革热|古典登革热|基孔肯雅热|基孔肯亚热|基孔肯雅|基孔肯亚|肯雅热|chikungunya|登革病毒|dengue|chikv|ns1|igm|igg|核酸|抗原|抗体)[^。；;，,\n\r]*?(?:阳性|阴性|弱阳性|可疑阳性)?",
]
SYMPTOM_PATTERNS = {
    "症状_发热": [r"发热", r"发烧", r"高热", r"低热", r"体温升高", r"畏寒", r"寒战"],
    "症状_皮疹": [r"皮疹", r"红疹", r"斑疹", r"丘疹", r"风团", r"出疹", r"疹子", r"皮肤红", r"红斑", r"皮肤发红"],
    "症状_关节肌肉痛": [r"关节痛", r"关节疼", r"关节酸痛", r"关节肿", r"关节红肿", r"多关节痛", r"多发关节痛", r"腕痛", r"手腕痛", r"踝痛", r"脚踝痛", r"膝痛", r"膝关节痛", r"指关节痛", r"手指关节痛", r"晨僵", r"行走困难", r"走路困难", r"肌肉痛", r"肌痛", r"肌肉酸痛", r"四肢酸痛", r"全身酸痛", r"周身酸痛", r"肢体疼痛", r"全身肌酸"],
    "症状_全身疼痛": [r"全身痛", r"全身疼痛", r"浑身痛", r"周身痛", r"全身酸痛", r"周身酸痛"],
    "症状_白细胞减少": [r"白细胞减少", r"白细胞低", r"白细胞降低", r"白血球低", r"白血球减少", r"wbc低", r"wbc减少", r"白细胞血小板减少", r"白细胞和血小板减少", r"白细胞及血小板减少", r"白细胞、血小板减少", r"白细胞血小板降低", r"白细胞和血小板降低", r"白细胞及血小板降低", r"白细胞、血小板降低"],
    "症状_出血": [r"出血", r"牙龈出血", r"鼻出血", r"便血", r"血尿", r"瘀点", r"瘀斑"],
    "症状_头痛": [r"头痛", r"头疼"],
    "症状_乏力": [r"乏力", r"疲乏", r"疲劳", r"无力", r"精神差"],
    "症状_胃肠道": [r"恶心", r"呕吐", r"腹痛", r"腹泻", r"胃痛", r"纳差", r"食欲差"],
    "症状_呼吸道": [r"咳嗽", r"咳痰", r"咽痛", r"流涕", r"鼻塞", r"气促", r"胸闷"],
}
STRONG_SYMPTOMS = ["症状_发热", "症状_皮疹", "症状_关节肌肉痛", "症状_全身疼痛", "症状_白细胞减少", "症状_出血"]
WEAK_SYMPTOMS = ["症状_头痛", "症状_乏力", "症状_胃肠道"]
EPI_PATTERNS = [r"蚊", r"蚊虫", r"叮咬", r"疫区", r"境外", r"东南亚", r"印度", r"非洲", r"旅行", r"旅游", r"同住", r"同事", r"周围.*发热", r"接触史", r"聚集性"]
EXCLUSION_PATTERNS = {
    "体检/办证/筛查": [r"体检", r"健康证", r"入职", r"入学体检", r"驾驶证", r"办证"],
    "取药/续方/买药": [r"取药", r"开药", r"买药", r"续方", r"要求同前开药", r"复诊取药"],
    "外伤/骨科损伤": [r"外伤", r"扭伤", r"骨折", r"摔伤", r"车祸", r"刀伤", r"擦伤", r"烫伤", r"撞伤"],
    "口腔/眼耳鼻喉局部处理": [r"拔牙", r"补牙", r"牙痛", r"洗牙", r"眼镜", r"验光"],
    "孕产/疫苗": [r"产检", r"孕检", r"避孕", r"疫苗", r"接种"],
    "慢病随访": [r"高血压复诊", r"糖尿病复诊", r"慢病", r"复查血糖", r"复查血压", r"复查血脂"],
}
HARD_RULE_TEXT = []  # 已停用：硬规则保护改为基于否定识别后的结构化症状变量计算
CORE_PROTECTION = ["症状_发热", "症状_皮疹", "症状_关节肌肉痛", "症状_出血", "症状_白细胞减少", "流行病学线索"]
STRUCTURED_FEATURES = list(SYMPTOM_PATTERNS.keys()) + ["流行病学线索", "硬规则保护", "强症状任一", "弱症状任一", "登革热样入口", "基孔肯雅热样入口", "年龄", "就诊月份", "流行季"]

def norm_text(x):
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = re.sub(r"\s+", "", s)
    return "" if s.lower() in TEXT_MISSING_VALUES else s

def write_excel(path, sheets, max_rows=200000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            out = df.copy()
            if len(out) > max_rows:
                out = out.head(max_rows).copy()
                out["_说明"] = f"该sheet仅展示前{max_rows}行，完整数据见中间文件"
            out.to_excel(writer, sheet_name=str(name)[:31], index=False)

def clean_for_model(s):
    out = norm_text(s)
    # 先删除包含双热病名/检测项目/阳性阴性结果的整段短语，避免只删关键词后残留“阳性/阴性”造成后验泄漏。
    for pat in LEAK_SENTENCE_PATTERNS:
        out = re.sub(pat, "", out, flags=re.I)
    for pat in LEAK_PATTERNS:
        out = re.sub(pat, "", out, flags=re.I)
    return re.sub(r"\s+", "", out)

NEG_PREFIX = re.compile(r"(未出现|无明显|未见|否认|无伴|不伴|未诉|没有|无|未)")
STOP_CHARS = "。；;，,、.！!？?\n\r"
def is_negated(text, start):
    # 否定范围按动态“硬句界”截断，而不是固定回看若干字符。
    # 这样长排比句如“无明显诱因下出现恶心、呕吐、腹痛、腹泻、头痛、肌肉酸痛”不会因窗口过短丢失前面的“无”。
    hard_stops = "。；;，,.!！?？\n\r"
    prefix = text[:start]
    last_stop = max(prefix.rfind(ch) for ch in hard_stops)
    phrase = prefix[last_stop + 1:]
    matches = list(NEG_PREFIX.finditer(phrase))
    if not matches:
        return False
    tail = phrase[matches[-1].end():]
    if re.search(r"(但|但是|但有|伴|伴有|有|出现|可见|诉|自觉)", tail):
        return False
    if re.search(r"史[，,]", tail):
        return False
    return True

def find_positive_pattern(text, patterns):
    text = norm_text(text)
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.I):
            if not is_negated(text, m.start()):
                return True
    return False

def extract_symptoms(text):
    vals = {k: find_positive_pattern(text, pats) for k, pats in SYMPTOM_PATTERNS.items()}
    vals["流行病学线索"] = find_positive_pattern(text, EPI_PATTERNS)
    # 硬规则必须基于已经过否定识别的结构化症状变量，避免“无发热、无皮疹”被原始正则误判。
    vals["硬规则保护"] = (
        vals["症状_发热"] and (vals["症状_皮疹"] or vals["症状_关节肌肉痛"] or vals["症状_出血"] or vals["症状_白细胞减少"])
    ) or (
        vals["流行病学线索"] and (vals["症状_发热"] or vals["症状_皮疹"] or vals["症状_关节肌肉痛"])
    )
    vals["强症状任一"] = any(vals[c] for c in STRONG_SYMPTOMS)
    vals["弱症状任一"] = any(vals[c] for c in WEAK_SYMPTOMS)
    # 第一层分成两个入口：登革热样入口强调发热合并其他线索；基孔肯雅热样入口强调关节肌肉痛相关表现。
    vals["登革热样入口"] = vals["症状_发热"] and (
        vals["症状_皮疹"] or vals["症状_头痛"] or vals["症状_关节肌肉痛"] or vals["症状_全身疼痛"]
        or vals["症状_乏力"] or vals["症状_胃肠道"] or vals["症状_出血"] or vals["症状_白细胞减少"] or vals["流行病学线索"]
    )
    vals["基孔肯雅热样入口"] = vals["症状_关节肌肉痛"] or (vals["症状_皮疹"] and (vals["症状_发热"] or vals["流行病学线索"]))
    vals["第一层通过"] = vals["登革热样入口"] or vals["基孔肯雅热样入口"] or vals["强症状任一"] or (vals["弱症状任一"] and vals["流行病学线索"])
    return vals

def prepare_structured_matrix(df_part, structured_cols, impute_values):
    out = pd.DataFrame(index=df_part.index)
    for col in structured_cols:
        vals = pd.to_numeric(df_part[col], errors="coerce") if col in df_part.columns else pd.Series(np.nan, index=df_part.index)
        if col in ["年龄", "就诊月份"]:
            vals = vals.fillna(impute_values[col])
        else:
            vals = vals.fillna(0)
        out[col] = vals.astype(float)
    return out

def build_xy(train, valid, structured_cols):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, max_features=6000, sublinear_tf=True)
    xtr_text = vectorizer.fit_transform(train["合并文本_建模"].fillna(""))
    xva_text = vectorizer.transform(valid["合并文本_建模"].fillna(""))
    age_med = pd.to_numeric(train["年龄"], errors="coerce").median() if "年龄" in train.columns else np.nan
    month_med = pd.to_numeric(train["就诊月份"], errors="coerce").median() if "就诊月份" in train.columns else np.nan
    impute_values = {
        "年龄": float(age_med) if pd.notna(age_med) else 35.0,
        "就诊月份": float(month_med) if pd.notna(month_med) else 7.0,
    }
    scaler = MaxAbsScaler()
    xtr_struct = scaler.fit_transform(prepare_structured_matrix(train, structured_cols, impute_values))
    xva_struct = scaler.transform(prepare_structured_matrix(valid, structured_cols, impute_values))
    scaler.impute_values_ = impute_values
    return sparse.hstack([xtr_text, xtr_struct]).tocsr(), sparse.hstack([xva_text, xva_struct]).tocsr(), vectorizer, scaler

def fit_algorithm(name, x, y):
    if name == "logistic_regression":
        model = LogisticRegression(max_iter=2000, class_weight="balanced", solver="saga", n_jobs=1, random_state=20260622)
        model.fit(x, y)
        return model
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, class_weight="balanced", random_state=20260622, n_jobs=1, verbose=-1)
            model.fit(x, y)
            return model
        except Exception:
            return None
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
            pos = max(int(np.sum(y == 1)), 1); neg = max(int(np.sum(y == 0)), 1)
            model = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.04, subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", scale_pos_weight=neg / pos, random_state=20260622, n_jobs=1)
            model.fit(x, y)
            return model
        except Exception:
            return None
    return None

def predict_score(model, x):
    return model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(x)

def disease_sensitivity(df, pred, disease):
    mask = df["病例来源病种"].eq(disease)
    total = int(mask.sum())
    cap = int(np.asarray(pred)[mask.to_numpy()].sum()) if total else 0
    sens = cap / total if total else np.nan
    note = "验证病例数<10，不建议仅凭该结果上线判断" if total < 10 else ("验证病例数<20，小样本不稳定" if total < 20 else "")
    return {"捕获数": cap, "总数": total, "灵敏度": sens, "小样本提示": note}

def metric_row(y, score, hard_rule, threshold=0.5):
    y = np.asarray(y).astype(int); score = np.asarray(score)
    pure = score >= threshold
    final = np.asarray(hard_rule).astype(bool) | pure
    out = {}
    for prefix, pred in [("纯模型", pure), ("最终策略", final)]:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out[f"{prefix}_灵敏度"] = tp / (tp + fn) if tp + fn else np.nan
        out[f"{prefix}_特异度"] = tn / (tn + fp) if tn + fp else np.nan
        out[f"{prefix}_阳性捕获数"] = tp; out[f"{prefix}_阳性总数"] = tp + fn; out[f"{prefix}_漏诊数"] = fn
        out[f"{prefix}_每1000候选提醒数"] = (tp + fp) / len(y) * 1000 if len(y) else np.nan
    out["AUROC"] = roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan
    out["AUPRC"] = average_precision_score(y, score) if len(np.unique(y)) == 2 else np.nan
    out["Brier"] = brier_score_loss(y, score) if len(np.unique(y)) == 2 else np.nan
    return out

def choose_threshold(y, score, hard_rule, df_valid):
    thresholds = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 199)))
    best = None
    for th in thresholds:
        row = metric_row(y, score, hard_rule, th)
        pred = np.asarray(hard_rule).astype(bool) | (score >= th)
        den = disease_sensitivity(df_valid, pred, "登革热")
        chi = disease_sensitivity(df_valid, pred, "基孔肯雅热")
        ok = den["灵敏度"] >= 0.95 and chi["灵敏度"] >= 0.95
        degrade = row["最终策略_灵敏度"] >= 0.95 and den["灵敏度"] >= 0.90 and chi["灵敏度"] >= 0.90
        cand = {"threshold": float(th), "双病种95目标达标": ok, "降级目标达标": degrade, **row,
                "登革热捕获数": den["捕获数"], "登革热总数": den["总数"], "登革热灵敏度": den["灵敏度"], "登革热小样本提示": den["小样本提示"],
                "基孔肯雅热捕获数": chi["捕获数"], "基孔肯雅热总数": chi["总数"], "基孔肯雅热灵敏度": chi["灵敏度"], "基孔肯雅热小样本提示": chi["小样本提示"]}
        if ok or degrade:
            if best is None or (cand["最终策略_每1000候选提醒数"], -cand["AUPRC"]) < (best["最终策略_每1000候选提醒数"], -best["AUPRC"]):
                best = cand
    if best is None:
        th = float(np.quantile(score, 0.05)); best = {"threshold": th, **metric_row(y, score, hard_rule, th), "双病种95目标达标": False, "降级目标达标": False}
    return best

# 第05步：第二层排除。只排除明确无关就诊，并用第04步否定规则后的核心症状变量保护真实疑似病例。
STRONG_EXCLUSION_REASONS = ["体检/办证/筛查", "取药/续方/买药", "孕产/疫苗", "慢病随访"]
WEAK_EXCLUSION_REASONS = ["外伤/骨科损伤", "口腔/眼耳鼻喉局部处理"]
def exclusion_reason(text):
    hits=[]
    for reason,pats in EXCLUSION_PATTERNS.items():
        if any(re.search(p, text, flags=re.I) for p in pats): hits.append(reason)
    return "；".join(hits)
def exclusion_strength(reason):
    parts=[x for x in str(reason).split("；") if x]
    if any(x in STRONG_EXCLUSION_REASONS for x in parts):
        return "强排除"
    if any(x in WEAK_EXCLUSION_REASONS for x in parts):
        return "弱排除"
    return ""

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


"""社康分块研究资格、文本、纳入、排除。每阶段分别读取上一阶段产物。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'02_futian_preprocessing'
sys.path.insert(0,str(WORK/'scripts'))

def run_stage(stage):
    names={2:'02_label_cleaned',3:'03_cleaned',4:'04_gate',5:'05_all_with_rules'}
    inp=WORK/'intermediate'/names[stage-1];out=WORK/'intermediate'/names[stage]
    out.mkdir(exist_ok=True,parents=True);results=WORK/'results';results.mkdir(exist_ok=True)
    audit=[];excluded=[];review=[];candidates=[]
    for file in sorted(inp.glob('*.parquet')):
        df=pd.read_parquet(file);before=len(df);p0=int(df['双热阳性'].sum())
        if stage==3:
            df=apply_eligibility(df,'ZS','ZZMS')
            ex=df.loc[df['诊断前资格_排除']].copy();rv=df.loc[df['诊断前资格_待审核']].copy()
            excluded.append(ex);review.append(rv)
            df=df.loc[~df['诊断前资格_排除']].copy()
            df['合并文本_原始']=df['ZS'].map(norm_text)+'。'+df['ZZMS'].map(norm_text)
            df['合并文本_建模']=df['合并文本_原始'].map(clean_for_model)
            df['清洗前字符数']=df['合并文本_原始'].str.len();df['清洗后字符数']=df['合并文本_建模'].str.len()
        elif stage==4:
            sym=pd.DataFrame(df['合并文本_建模'].map(extract_symptoms).tolist(),index=df.index)
            for col in sym:df[col]=sym[col].astype(bool)
        else:
            df['第二层排除原因']=df['合并文本_建模'].map(exclusion_reason)
            strength=df['第二层排除原因'].map(exclusion_strength)
            df['第二层排除']=df['第一层通过'].astype(bool)&strength.eq('强排除')&~df[CORE_PROTECTION].any(axis=1)&~df['硬规则保护'].astype(bool)
            df['建模候选']=df['第一层通过'].astype(bool)&~df['第二层排除']
            chosen=df[df['建模候选']].copy()
            # Compatibility columns for the independent hospital-style steps06—14.
            aliases={'访问唯一ID':'行级记录键','本院患者键':'严格本院患者键','患者ID':'严格本院患者键','医院代码':'YLJGDM','就诊日期时间':'JZKSRQ','就诊科室':'JZKSMC','诊断名称':'JZZDSM','诊断编码':'JZZDBM','病例来源病种':'病种','主诉':'ZS','症状描述':'ZZMS'}
            for dest,src in aliases.items():chosen[dest]=chosen[src]
            chosen['严格本院患者键可用']=chosen['严格本院患者键可用'].astype(bool)
            chosen['就诊年份']=pd.to_datetime(chosen['JZKSRQ']).dt.year
            chosen['原始数据集']=chosen['数据来源'];chosen['原始标签']=chosen['双热阳性']
            candidates.append(chosen)
        df.to_parquet(out/file.name,index=False)
        audit.append({'分片':file.name,'输入记录':before,'输入病例':p0,'输出记录':len(df),'输出病例':int(df['双热阳性'].sum()),'进入下一层':int(df['第一层通过'].sum()) if stage==4 else int(df['建模候选'].sum()) if stage==5 else len(df)})
        print('阶段',stage,file.name,'输出',len(df),'病例',int(df['双热阳性'].sum()),flush=True)
    pd.DataFrame(audit).to_csv(results/f'{stage:02d}_分片审计.csv',index=False,encoding='utf-8-sig')
    with pd.ExcelWriter(results/f'{stage:02d}_阶段结果.xlsx',engine='openpyxl') as writer:
        pd.DataFrame(audit).to_excel(writer,sheet_name='分片汇总',index=False)
        if stage==3:
            for label,frames in [('资格排除明细',excluded),('待审核暂保留',review)]:
                data=pd.concat(frames,ignore_index=True)
                data.to_csv(results/(label+'.csv'),index=False,encoding='utf-8-sig')
                data.head(100000).to_excel(writer,sheet_name=label,index=False)
        if stage==5:
            pool=pd.concat(candidates,ignore_index=True)
            pool.to_pickle(WORK/'intermediate/05_step2_candidates.pkl')
            pool.head(3000).to_excel(writer,sheet_name='候选预览',index=False)

if __name__=='__main__':run_stage(3)
