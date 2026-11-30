"""运行前固定的文献规则映射；不读取标签，不拟合阈值。

状态1=有肯定提及，-1=仅明确否定，0=未提及。计分只使用状态1。
这里的状态0不是临床阴性，输出只能解释为归档文本规则重建。
"""
import re
from functools import lru_cache

PATTERNS = {
    "fever": [r"发热", r"发烧", r"高热", r"低热", r"体温升高"],
    "rash": [r"皮疹", r"红疹", r"斑疹", r"丘疹", r"出疹", r"疹子", r"红斑"],
    "conjunctival_redness": [r"(?:结膜|眼结膜|睑结膜)(?:充血|发红|红)", r"眼红", r"红眼"],
    "myalgia": [r"肌肉(?:疼痛|酸痛|痛)", r"肌痛", r"肌肉(?:及|和|与)?关节(?:酸痛|疼痛|痛)", r"关节(?:及|和|与)?肌肉(?:酸痛|疼痛|痛)"],
    "arthralgia_or_arthritis": [r"关节(?:疼痛|酸痛|肿痛|痛|疼|炎)", r"(?:手腕|腕|脚踝|踝|膝)(?:疼痛|酸痛|痛)", r"关节(?:及|和|与)?肌肉(?:酸痛|疼痛|痛)"],
    "joint_edema": [r"关节(?:红肿|肿胀|肿痛|肿|水肿)", r"(?:腕|踝|膝)部?(?:肿胀|水肿)", r"(?:腕|踝|膝)关节(?:红肿|肿胀|水肿|肿痛|肿)"],
}
# 较宽症状映射仅用于固定的敏感性分析，不替换主结果。
BROAD_EXTRA = {
    "fever": [r"畏寒", r"寒战"],
    "rash": [r"皮肤红", r"皮肤发红", r"风团"],
    "myalgia": [r"全身酸痛", r"周身酸痛", r"四肢酸痛", r"全身肌酸"],
}
NEG_PREFIX = re.compile(r"(未出现|无明显|未见|否认|无伴|不伴|未诉|没有|无|未)")
HARD_STOPS = "。；;，,.!！?？\n\r"
POSITIVE_RESTART = re.compile(r"(但|但是|但有|伴|伴有|有|出现|可见|诉|自觉)")
COMPILED = {k: re.compile("|".join(v), re.I) for k, v in PATTERNS.items()}
EXTRAS = {k: re.compile("|".join(v), re.I) for k, v in BROAD_EXTRA.items()}
FIELDS = list(PATTERNS) + ["fever_broad", "rash_broad", "myalgia_broad", "fever_days"]
DAY = re.compile(r"(?:发热|发烧|高热|低热)(?:反复|持续|约|近|已有)?([0-9一二两三四五六七八九十]+)(?:余|多)?(?:天|日)")
NUMBERS = dict(zip("一二两三四五六七八九十", [1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10]))


def is_negated(text, start):
    """与当前研究管线同口径：普通逗号断句，顿号不截断并列否定。"""
    prefix = text[:start]
    last_stop = max(prefix.rfind(ch) for ch in HARD_STOPS)
    phrase = prefix[last_stop + 1:]
    matches = list(NEG_PREFIX.finditer(phrase))
    if not matches:
        return False
    tail = phrase[matches[-1].end():]
    return not bool(POSITIVE_RESTART.search(tail))


def mention_state(text, pattern):
    found = False
    for match in pattern.finditer(text):
        found = True
        if not is_negated(text, match.start()):
            return 1
    return -1 if found else 0


@lru_cache(maxsize=100000)
def extract(text):
    text = str(text or "")
    states = {k: mention_state(text, p) for k, p in COMPILED.items()}
    values = [states[k] for k in PATTERNS]
    for key in ["fever", "rash", "myalgia"]:
        extra = mention_state(text, EXTRAS[key])
        values.append(1 if states[key] == 1 or extra == 1 else (-1 if states[key] == -1 or extra == -1 else 0))
    durations = []
    for m in DAY.finditer(text):
        if not is_negated(text, m.start()):
            token = m.group(1)
            day = int(token) if token.isdigit() else NUMBERS.get(token)
            if day is not None:
                durations.append(min(day, 120))
    values.append(max(durations) if durations else -1)
    return tuple(values)


def rules(df, broad=False):
    """文献原阈值；不把原适用人群的条件暗中当成全人群筛查门控。"""
    suffix = "_broad" if broad else ""
    fever = df["fever" + suffix].eq(1).to_numpy()
    rash = df["rash" + suffix].eq(1).to_numpy()
    muscle = df["myalgia" + suffix].eq(1).to_numpy()
    joint = df["arthralgia_or_arthritis"].eq(1).to_numpy()
    edema = df["joint_edema"].eq(1).to_numpy()
    score = fever.astype("int8") + rash.astype("int8") + 2 * muscle + 2 * joint + 2 * edema
    return {"Fever": fever, "Daumas": df["conjunctival_redness"].eq(1).to_numpy() | rash,
            "Rio": score >= 4}, score


def synthetic_tests():
    tests = [
        ("发热伴皮疹", {"fever": 1, "rash": 1}),
        ("无发热、皮疹", {"fever": -1, "rash": -1}),
        ("无发热但有皮疹", {"fever": -1, "rash": 1}),
        ("无发热，皮疹", {"fever": -1, "rash": 1}),
        ("无发热伴皮疹", {"fever": -1, "rash": 1}),
        ("畏寒、寒战", {"fever": 0, "fever_broad": 1}),
        ("肌肉关节酸痛", {"myalgia": 1, "arthralgia_or_arthritis": 1}),
        ("全身酸痛", {"myalgia": 0, "myalgia_broad": 1}),
        ("关节肌肉痛", {"myalgia": 1, "arthralgia_or_arthritis": 1}),
        ("关节肿痛", {"joint_edema": 1, "arthralgia_or_arthritis": 1}),
        ("下肢水肿", {"joint_edema": 0}),
        ("结膜充血", {"conjunctival_redness": 1}),
        ("结膜无充血", {"conjunctival_redness": 0}),
        ("无结膜充血", {"conjunctival_redness": -1}),
        ("结膜炎", {"conjunctival_redness": 0}),
        ("风团", {"rash": 0, "rash_broad": 1}),
        ("发热3天", {"fever_days": 3}),
        ("发热三天", {"fever_days": 3}),
        ("无发热3天", {"fever_days": -1}),
        ("无明显诱因出现发热", {"fever": 1}),
    ]
    for key, term in [("fever", "发热"), ("rash", "皮疹"), ("myalgia", "肌肉痛"),
                      ("arthralgia_or_arthritis", "关节痛"), ("joint_edema", "关节肿胀")]:
        for prefix, value in [("", 1), ("无", -1), ("否认", -1), ("不伴", -1)]:
            tests.append((prefix + term, {key: value}))
    rows = []
    for text, expected in tests:
        actual = dict(zip(FIELDS, extract(text)))
        passed = all(actual[k] == v for k, v in expected.items())
        rows.append({"合成测试句": text, "期望": str(expected), "实际": str({k: actual[k] for k in expected}), "通过": passed})
    if not all(r["通过"] for r in rows):
        raise AssertionError([r for r in rows if not r["通过"]])
    return rows
