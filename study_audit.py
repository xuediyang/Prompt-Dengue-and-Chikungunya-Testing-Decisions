"""Generate aggregate checks for the revised hospital data and frozen community frame."""
import ast
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import MaxAbsScaler

BASE = Path(__file__).resolve().parent
SOURCE = BASE.parent / "医院社康模型20261103"
H = BASE / "01_hospital_training/intermediate"
OUT = BASE / "结果汇总"
TEXT = "合并文本_建模"
PATTERN = re.compile(r"(?:可疑|弱|强)?(?:阳性|阴性)|(?<![a-z])(?:positive|negative)(?![a-z])", re.I)


def pairs(df):
    keys = df[["KLX", "KH"]].fillna("").astype(str).apply(lambda s: s.str.strip())
    return set(map(tuple, keys.loc[keys.ne("").all(axis=1)].to_numpy()))


def build_functions():
    path = BASE / "01_hospital_training/scripts/09_train_double_fever_models.py"
    tree = ast.parse(path.read_text())
    names = {"prepare_structured_matrix", "build_xy", "fit_algorithm"}
    defs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    env = globals().copy()
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), "exec"), env)
    return env["build_xy"], env["fit_algorithm"]


def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_pickle(H / "08_feature_table.pkl")
    h = pd.read_pickle(H / "05_step2_all_with_rules.pkl")
    tr, va = (d.loc[d.split_time.eq(s)].copy() for s in ("train", "valid"))
    eligible = h.loc[h["就诊日期时间"].gt(tr["就诊日期时间"].max())]
    roster_file = BASE / "数据/version2数据/12361的58家医院名称及代码.xlsx"
    roster = set(pd.read_excel(roster_file, usecols=["yljgdm"], dtype=str)["yljgdm"].str.strip().str.upper())
    assert len(roster) == 58 and set(h["医院代码"]).issubset(roster)
    c = pd.read_parquet(BASE / "07_published_rule_benchmarks/intermediate/community_features.parquet",
                        columns=["label", "candidate"])
    csites = set()
    for p in (SOURCE / "02_社康重训/intermediate/05_all_with_rules").glob("*.parquet"):
        csites.update(pd.read_parquet(p, columns=["YLJGDM"])["YLJGDM"].dropna())
    raw_cases = next(BASE.parent.glob("福田社康数据调整模型/数据/*手动删重.xlsx"))
    ck = pairs(pd.read_excel(raw_cases, usecols=["KLX", "KH"], dtype=str))
    shared = {name: len(pairs(frame) & ck)
              for name, frame in (("hospital_training_cases", tr.loc[tr["双热阳性"].eq(1)]),
                                  ("hospital_export_cases", d.loc[d["双热阳性"].eq(1)]),
                                  ("hospital_export_all", d))}
    saved = pd.read_pickle(H / "09_validation_predictions.pkl")
    algorithm = (H / "09_selected_algorithm.txt").read_text().strip()
    comparison = saved.loc[saved["验证类型"].eq("split_time") & saved["模型"].eq(algorithm)].set_index("访问唯一ID")
    comparison = comparison.loc[va["访问唯一ID"]]
    th, = comparison["threshold"].unique()
    cols = json.loads((H / "08_feature_metadata.json").read_text())["structured_feature_cols"]
    build, fit = build_functions()
    x, v, vectorizer, _ = build(tr, va, cols)
    model = fit(algorithm, x, tr["双热阳性"].to_numpy(int))
    before = model.predict_proba(v)[:, 1]
    assert np.allclose(before, comparison["score"].to_numpy(), rtol=1e-7, atol=1e-9)
    without = va[TEXT].fillna("").str.replace(PATTERN, "", regex=True)
    masked = sparse.hstack([vectorizer.transform(without), v[:, len(vectorizer.vocabulary_):]]).tocsr()
    after = model.predict_proba(masked)[:, 1]
    y = va["双热阳性"].to_numpy(bool)
    hard = va["硬规则保护"].to_numpy(bool)

    def describe(scores):
        alert = hard | (scores >= th)
        return {"captured": int((alert & y).sum()), "alerts": int(alert.sum()),
                "auroc": roc_auc_score(y, scores), "average_precision": average_precision_score(y, scores)}

    report = {
        "roster_codes": len(roster), "retained_hospital_codes": int(h["医院代码"].nunique()),
        "exact_shared_institution_codes": len(set(h["医院代码"]) & csites),
        "retained_hospital_visits": len(h), "retained_hospital_cases": int(h["双热阳性"].sum()),
        "scoring_candidates": len(d), "scoring_candidate_cases": int(d["双热阳性"].sum()),
        "temporal_research_visits": len(eligible), "temporal_research_cases": int(eligible["双热阳性"].sum()),
        "community_visits_and_cases": [len(c), int(c.label.sum())],
        "raw_community_card_pairs": len(ck), "exact_card_pair_overlap_unvalidated": shared,
        "result_words": {"before": describe(before), "after": describe(after),
                         "case_notes": int(va.loc[y, TEXT].fillna("").str.contains(PATTERN).sum()),
                         "comparison_notes": int(va.loc[~y, TEXT].fillna("").str.contains(PATTERN).sum())},
        "predictor_availability_at_order_time_verified": False,
    }
    (OUT / "新医院队列与泄漏核验.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
