"""复核规则边界、病例分母、Excel导出前聚合数据与旧结果不变。"""
from pathlib import Path
import ast
import hashlib
import json
import numpy as np
import pandas as pd
from benchmark_rules import extract, FIELDS, rules, synthetic_tests, is_negated

ROOT = Path(__file__).resolve().parents[1]


def main():
    result = pd.read_csv(ROOT / "results/全部策略比较.csv")
    for _, r in result.iterrows():
        assert r.captured + r.missed == r.cases
        assert r.captured + r.false_alerts == r.alerts
        assert r.captured + r.missed + r.false_alerts + r.true_negatives == r.n
        if r.cases:
            assert np.isclose(r.sensitivity, r.captured / r.cases)
        if r.alerts:
            assert np.isclose(r.ppv, r.captured / r.alerts)
    score_tests = [("发热伴皮疹", 2, False), ("肌肉关节酸痛", 4, True),
                   ("发热、皮疹、肌肉痛", 4, True), ("发热、皮疹、肌肉痛、关节痛、关节肿胀", 8, True),
                   ("无发热、皮疹、肌肉痛、关节痛", 0, False), ("无发热但有肌肉关节酸痛", 4, True)]
    for text, expected, alert in score_tests:
        d = pd.DataFrame([extract(text)], columns=FIELDS)
        predictions, scores = rules(d)
        assert int(scores[0]) == expected, (text, scores)
        assert bool(predictions["Rio"][0]) == alert
    # 对照当前医院源码中的否定函数，保证基准没有另设一种逗号口径。
    tree = ast.parse((ROOT.parent / "01_hospital_training/scripts/04_step1_symptom_gate.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "is_negated")
    import re
    env = {"re": re, "NEG_PREFIX": re.compile(r"(未出现|无明显|未见|否认|无伴|不伴|未诉|没有|无|未)")}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<original negation>", "exec"), env)
    for row in synthetic_tests():
        text = row["合成测试句"]
        for start in range(len(text)):
            assert is_negated(text, start) == env["is_negated"](text, start)
    audit = json.loads((ROOT / "results/最终核验.json").read_text())
    model = ROOT.parent / "01_hospital_training/models/double_fever_screening_model.joblib"
    assert hashlib.sha256(model.read_bytes()).hexdigest() == audit["hospital_model_sha256"]
    audit.update({"all_metric_identities_pass": True, "rio_score_boundary_tests": len(score_tests),
                  "synthetic_extraction_tests": len(synthetic_tests()), "same_negation_as_original_hospital": True})
    (ROOT / "results/最终核验.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    print("全部计数恒等式、40条合成句、6条积分边界、原否定函数一致性与模型指纹均通过")


if __name__ == "__main__":
    main()
