"""复用留出预测作配对描述比较，不训练模型，不搜索文献规则阈值。"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from benchmark_rules import FIELDS, rules

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT.parent
RESULTS = ROOT / "results"
INTERMEDIATE = ROOT / "intermediate"
RAW_N = 4580466


def wilson(k, n):
    if not n:
        return (np.nan, np.nan)
    z = 1.959963984540054
    p = k / n
    mid = (p + z*z/(2*n)) / (1 + z*z/n)
    width = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return mid - width, mid + width


def metrics(df, pred, setting, frame, mapping, strategy, burden_n=None, outcome="Either"):
    label = df.label.to_numpy(bool)
    keep = np.ones(len(df), bool)
    if outcome != "Either":
        # 评价单病种规则时不把另一病种病例当成真阴性。
        keep = ~label | df.disease.eq(outcome).to_numpy()
    y = label[keep]
    p = np.asarray(pred, bool)[keep]
    tp = int(np.sum(y & p)); fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p)); tn = int(np.sum(~y & ~p))
    alerts = tp + fp; positives = tp + fn
    sens_lo, sens_hi = wilson(tp, positives)
    ppv_lo, ppv_hi = wilson(tp, alerts)
    result = dict(setting=setting, frame=frame, mapping=mapping, strategy=strategy, outcome=outcome,
                  n=int(keep.sum()), cases=positives, captured=tp, missed=fn, alerts=alerts,
                  false_alerts=fp, true_negatives=tn, sensitivity=tp/positives if positives else np.nan,
                  sensitivity_low=sens_lo, sensitivity_high=sens_hi,
                  specificity=tn/(tn+fp) if tn+fp else np.nan, ppv=tp/alerts if alerts else np.nan,
                  ppv_low=ppv_lo, ppv_high=ppv_hi, alerts_per_case=alerts/tp if tp else np.nan,
                  alerts_per_1000_evaluated=1000*alerts/len(y) if len(y) else np.nan,
                  alerts_per_1000_raw=(1000*alerts/burden_n if burden_n and outcome == "Either" else np.nan))
    assert tp+fn+fp+tn == len(y)
    return result


def main():
    rows = []; overlaps = []; folds = []; score_distributions = []
    hospital = pd.read_parquet(INTERMEDIATE / "hospital_temporal_features.parquet")
    saved = pd.read_pickle(STUDY / "01_hospital_training/intermediate/09_validation_predictions.pkl")
    algorithm = (STUDY / "01_hospital_training/intermediate/09_selected_algorithm.txt").read_text().strip()
    saved = saved.loc[saved["验证类型"].eq("split_time") & saved["模型"].eq(algorithm)]
    assert saved["访问唯一ID"].is_unique
    pred = hospital.visit_key.map(saved.set_index("访问唯一ID")["最终策略提醒"]).fillna(False).to_numpy(bool)
    assert not np.any(pred & ~hospital.candidate.to_numpy(bool))
    assert pred.any() and len(saved) == int(hospital.candidate.sum())
    own_h = {"Our_hospital_" + algorithm + "_rule_or_score": pred}
    thresholds = sorted(saved.threshold.unique().tolist())
    assert len(thresholds) == 1

    community = pd.read_parquet(INTERMEDIATE / "community_features.parquet")
    joint = STUDY / "05_joint_and_domain_augmentation/02_加权联合训练"
    own_c = {
        "Our_joint_LR_year_round_score": np.load(joint / "合并留出提醒_0_0.npy"),
        "Our_joint_LR_targeted_score": np.load(joint / "合并留出提醒_1_0.npy"),
    }
    for name, p in own_c.items():
        assert p.shape == (len(community),)
        scope = community.targeted if "targeted" in name else community.candidate
        assert not np.any(p & ~scope.to_numpy(bool))

    def evaluate(data, setting, frame, own, evaluated=None, restrict_alerts=None):
        selected = np.ones(len(data), bool) if evaluated is None else np.asarray(evaluated, bool)
        part = data.loc[selected].reset_index(drop=True)
        for broad in [False, True]:
            mapping = "broad_sensitivity" if broad else "primary_documented"
            predictions, score = rules(part, broad=broad)
            for name, arr in own.items():
                predictions[name] = np.asarray(arr, bool)[selected]
            if restrict_alerts is not None:
                restricted = np.asarray(restrict_alerts, bool)[selected]
                predictions = {k: v & restricted for k, v in predictions.items()}
            raw = RAW_N if setting == "Community" and evaluated is None else None
            for name, p in predictions.items():
                for disease in ["Either", "登革热", "基孔肯雅热"]:
                    rows.append(metrics(part, p, setting, frame, mapping, name, raw, disease))
                for other, ours in predictions.items():
                    if not other.startswith("Our_") or name.startswith("Our_"):
                        continue
                    y = part.label.to_numpy(bool)
                    overlaps.append(dict(setting=setting, frame=frame, mapping=mapping, baseline=name, ours=other,
                        cases_both=int((p & ours & y).sum()), cases_baseline_only=int((p & ~ours & y).sum()),
                        cases_ours_only=int((~p & ours & y).sum()), cases_neither=int((~p & ~ours & y).sum()),
                        alerts_both=int((p & ours).sum()), alerts_baseline_only=int((p & ~ours).sum()),
                        alerts_ours_only=int((~p & ours).sum())))
                if setting == "Community" and evaluated is None:
                    for fold in range(5):
                        mask = part.outer.eq(fold).to_numpy()
                        folds.append({"fold": fold, **metrics(part.loc[mask], p[mask], setting, frame, mapping, name, outcome="Either")})
            if not broad:
                for group, mask in [("All", np.ones(len(part), bool)), ("Cases", part.label.eq(1).to_numpy()), ("Controls", part.label.eq(0).to_numpy())]:
                    values, counts = np.unique(score[mask], return_counts=True)
                    score_distributions.extend(dict(setting=setting, frame=frame, group=group, rio_score=int(v), n=int(c)) for v, c in zip(values, counts))

    evaluate(hospital, "Hospital", "Full_temporal_research_cohort", own_h)
    evaluate(hospital, "Hospital", "Same_scoring_candidates", own_h, evaluated=hospital.candidate)
    # 仅为可识别的病程代理亚组；不能核实无感染灶，不称原研究完整纳入人群。
    early_h = hospital.age.ge(12) & hospital.fever.eq(1) & hospital.fever_days.between(0, 3)
    evaluate(hospital, "Hospital", "Documented_early_fever_age12_proxy", own_h, evaluated=early_h)
    evaluate(community, "Community", "Full_retained_cohort", own_c)
    # 候选范围内用相同记录/分母比较；候选外的病例仍在完整系统表中计作漏诊。
    evaluate(community, "Community", "Same_scoring_candidates", {"Our_joint_LR_year_round_score": own_c["Our_joint_LR_year_round_score"]}, evaluated=community.candidate)
    evaluate(community, "Community", "Same_targeted_scope_all_case_denominator", {"Our_joint_LR_targeted_score": own_c["Our_joint_LR_targeted_score"]}, restrict_alerts=community.targeted)
    early_c = community.age.ge(12) & community.fever.eq(1) & community.fever_days.between(0, 3)
    evaluate(community, "Community", "Documented_early_fever_age12_proxy", own_c, evaluated=early_c)
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "全部策略比较.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(overlaps).to_csv(RESULTS / "配对捕获与提醒重叠.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(folds).to_csv(RESULTS / "社康逐折描述结果.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(score_distributions).to_csv(RESULTS / "Rio积分分布.csv", index=False, encoding="utf-8-sig")
    primary = result.loc[result.mapping.eq("primary_documented") & result.outcome.eq("Either")]
    for setting, frame, stem in [("Hospital", "Full_temporal_research_cohort", "医院完整时间评价"), ("Hospital", "Same_scoring_candidates", "医院相同候选评价"), ("Community", "Full_retained_cohort", "社康完整评价"), ("Community", "Same_targeted_scope_all_case_denominator", "社康相同定向范围评价")]:
        subset = primary.loc[primary.setting.eq(setting) & primary.frame.eq(frame)].sort_values("alerts", ascending=False)
        subset.to_csv(RESULTS / (stem + ".csv"), index=False, encoding="utf-8-sig")
        print(stem, flush=True)
        print(subset[["strategy", "n", "cases", "captured", "alerts", "sensitivity", "ppv", "alerts_per_1000_evaluated"]].to_string(index=False), flush=True)
    manifest = json.loads((RESULTS / "运行前固定规则与来源.json").read_text())
    model = STUDY / "01_hospital_training/models/double_fever_screening_model.joblib"
    assert hashlib.sha256(model.read_bytes()).hexdigest() == manifest["hospital_model_sha256"]
    manifest.update({"comparison_rows": len(result), "hospital_temporal_threshold": thresholds[0],
                     "hospital_total_n": len(hospital), "hospital_total_cases": int(hospital.label.sum()),
                     "hospital_candidates": int(hospital.candidate.sum()), "hospital_candidate_cases": int(hospital.loc[hospital.candidate, "label"].sum()),
                     "community_total_n": len(community), "community_cases": int(community.label.sum()),
                     "original_predictions_reproduced": True, "original_hospital_model_unchanged": True,
                     "formal_significance_testing": False, "human_extraction_validation": False})
    (RESULTS / "最终核验.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    # 给后续Word与Excel导出一个不含病历的结构化输入。
    bundles = {"全部比较": result, "医院完整时间评价": pd.read_csv(RESULTS / "医院完整时间评价.csv"),
               "医院相同候选评价": pd.read_csv(RESULTS / "医院相同候选评价.csv"),
               "社康完整评价": pd.read_csv(RESULTS / "社康完整评价.csv"),
               "社康相同定向范围评价": pd.read_csv(RESULTS / "社康相同定向范围评价.csv"),
               "症状提及质控": pd.read_csv(RESULTS / "症状提及覆盖质控.csv"),
               "合成句测试": pd.read_csv(RESULTS / "合成句单元测试.csv"),
               "配对捕获提醒": pd.DataFrame(overlaps), "社康逐折结果": pd.DataFrame(folds),
               "Rio积分分布": pd.DataFrame(score_distributions)}
    clean = {k: json.loads(v.to_json(orient="records", force_ascii=False)) for k, v in bundles.items()}
    (RESULTS / "汇总表数据.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
