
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
CORE_PROTECTION = STRONG_SYMPTOMS + ["流行病学线索"]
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

# 第11步：阈值评估。阈值直接在“硬规则 OR 模型分数≥阈值”的最终部署策略下搜索。
from sklearn.calibration import calibration_curve
preds=pd.read_pickle(INTERMEDIATE/"09_validation_predictions.pkl"); selected_alg=(INTERMEDIATE/"09_selected_algorithm.txt").read_text(encoding="utf-8").strip(); selected=preds[preds["模型"].eq(selected_alg)].copy(); rows=[]; cal_rows=[]
all_after_text=pd.read_pickle(INTERMEDIATE/"04_symptom_gated.pkl")
candidate_df=pd.read_pickle(INTERMEDIATE/"05_step2_candidates.pkl")
observed_candidate_entry_rate=len(candidate_df)/len(all_after_text) if len(all_after_text) else np.nan
for split_col,g in selected.groupby("验证类型"):
    best=choose_threshold(g["双热阳性"].to_numpy(), g["score"].to_numpy(), g["硬规则保护"].astype(bool).to_numpy(), g); best.update({"验证类型":split_col,"模型":selected_alg}); rows.append(best)
    try:
        prob_true, prob_pred=calibration_curve(g["双热阳性"], g["score"], n_bins=10, strategy="quantile")
        for i,(pt,pp) in enumerate(zip(prob_true, prob_pred),1): cal_rows.append({"验证类型":split_col,"校准分层":i,"平均预测分数":pp,"实际阳性比例":pt,"说明":"医院病例-对照数据内部校准结果"})
    except Exception: pass
out=pd.DataFrame(rows)
if not out.empty:
    out["医院数据候选进入率_仅供内部参考"]=observed_candidate_entry_rate
    out["医院数据估算每1000全部就诊提醒数_非社康真实值"]=out["最终策略_每1000候选提醒数"]*observed_candidate_entry_rate
    out["性能口径"]="内部开发/阈值开发性能：阈值在对应验证预测上选择，并在同一验证预测上汇总；不能称为最终上线验证性能。正式上线性能需社康静默期独立全量门诊分母评估。"
scenario_rows=[]
for _, row in out.iterrows():
    alert_rate_candidate=row["最终策略_每1000候选提醒数"]/1000
    for daily_visits in [50,80,100]:
        for entry_rate in [0.10,0.20,0.30]:
            scenario_rows.append({
                "验证类型":row["验证类型"],
                "模型":row["模型"],
                "假设每日门诊量":daily_visits,
                "假设第一层和第二层后候选进入率":entry_rate,
                "候选中最终提醒率":alert_rate_candidate,
                "预计每日提醒数":daily_visits*entry_rate*alert_rate_candidate,
                "说明":"压力情景，不代表真实社康提醒量；真实值需社康静默运行全量门诊分母计算",
            })
out.to_pickle(INTERMEDIATE/"11_thresholds.pkl")
write_excel(RESULTS/"11_threshold_evaluation.xlsx", {"阈值选择汇总":out.sort_values("验证类型"),"社康提醒负担压力情景":pd.DataFrame(scenario_rows),"内部校准分层表":pd.DataFrame(cal_rows),"口径说明":pd.DataFrame([{"口径":"纯模型","说明":"仅score≥阈值"},{"口径":"最终部署策略","说明":"硬规则命中 OR score≥阈值；阈值在该最终策略下重新搜索"},{"口径":"内部开发性能","说明":"当前医院数据中，阈值在对应验证预测上选择，并在同一验证预测上汇总性能；适合研发比较，不应称为最终上线验证性能"},{"口径":"最终上线性能","说明":"必须在社康静默期独立评估：记录全量门诊分母、第一层通过率、提醒数、检测结果、后续报卡和重复提醒抑制后提醒数"},{"口径":"每1000候选提醒数","说明":"分母是第一层通过且第二层未排除的建模候选，不是全部社康就诊"},{"口径":"每1000全部就诊提醒数","说明":"本轮只能用医院数据候选进入率做内部估算；不能替代社康真实全量门诊分母"},{"口径":"每日每社康预计提醒数","说明":"本轮输出10%、20%、30%候选进入率压力情景；静默期再用真实社康日志重算"},{"口径":"重复提醒抑制后","说明":"本轮医院数据不能计算；社康上线日志需同时记录raw_alert、suppression_recommended和final_alert_suggested"}])})
print("第11步完成：已输出阈值选择、纯模型/最终策略指标、内部校准表。")
