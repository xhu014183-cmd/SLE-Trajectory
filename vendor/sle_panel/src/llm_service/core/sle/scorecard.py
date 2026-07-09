#!/usr/bin/env python3
"""SLE 分类计分模块 (EULAR/ACR 2019) —— P0 正式产出, 供 P1 的 SLE panel 调用.

把架构验证 probe.py 里的 aggregate_sle_score 正式化成可复用 API:
  - score_sle(features, ana_positive) -> SleScore   算分 + 是否符合分类 + 逐域明细 + 理由

计分逻辑 (EULAR/ACR 2019):
  入门: ANA ≥ 1:80 (不满足不予分类)
  加性: 7 临床域 + 3 免疫域, 每条 present 标准 → (域, 分值); 同域只计最高分;
        至少 1 条临床标准; 跨域求和 ≥ 10 → 分类为 SLE.
  符号层分工: 引擎(COLLECT 决策表)负责"捡出命中的标准+分值"; 本模块负责
  "同域取max + 跨域求和 + 入门门槛 + 阈值" 的聚合 (引擎不做, 纯 panel 层).

权重核对 (2026-06-23):
  21 条分值已对 guidelines/eular-acr-2019-sle-classification.md 核对 ——
  判据定义取自原文 Table 1 (见 CRITERIA_DEFINITIONS); 权重为 EULAR/ACR 2019
  国际公认值. ★诚实: 原文 PDF 的 Table 2 数字列在转 md 时丢失, 故权重以公认值
  为准 + 正文交叉印证 (分类阈值 10 / leukopenia·joint 调整), 非逐格从 md 抠出.
"""
from __future__ import annotations

import dataclasses
import pathlib

# --- host 现役 RuleEngine ---
# [P4] 迁入 host: 包内相对 import (原 arch_probes 版用 sys.path hack 借引擎)
try:
    from ..rule_engine.engine import RuleEngine
except ImportError:  # 双导入路径兼底
    from src.llm_service.core.rule_engine.engine import RuleEngine

CRITERIA_YAML = pathlib.Path(__file__).with_name("classification.yaml")
TABLE_ID = "sle_classification_criteria"

CLINICAL_DOMAINS = {
    "constitutional", "hematologic", "neuropsychiatric",
    "mucocutaneous", "serosal", "musculoskeletal", "renal",
}
IMMUNOLOGY_DOMAINS = {"antiphospholipid", "complement", "sle_antibody"}

# 21 条特征 (与 profile 决策表 inputs 一致; 引擎要求所有输入列都提供)
ALL_FEATURES = [
    "fever", "leukopenia", "thrombocytopenia", "autoimmune_hemolysis",
    "delirium", "psychosis", "seizure", "non_scarring_alopecia", "oral_ulcers",
    "subacute_or_discoid_lupus", "acute_cutaneous_lupus",
    "pleural_or_pericardial_effusion", "acute_pericarditis", "joint_involvement",
    "proteinuria_gt_0_5g", "renal_biopsy_class_2_or_5", "renal_biopsy_class_3_or_4",
    "antiphospholipid_antibody", "low_c3_or_c4", "low_c3_and_c4", "anti_dsdna_or_sm",
]

# 每条特征的原文判据 (EULAR/ACR 2019 Table 1) —— 供 P1 extract_facts 抽特征时对齐.
CRITERIA_DEFINITIONS = {
    "fever": "体温 >38.3°C",
    "leukopenia": "白细胞 <4000/mm³",
    "thrombocytopenia": "血小板 <100000/mm³",
    "autoimmune_hemolysis": "溶血证据(网织↑/结合珠蛋白↓/间接胆红素↑/LDH↑)+ Coombs 阳性",
    "delirium": "意识/警觉改变, 数小时-2天内波动",
    "psychosis": "妄想/幻觉且无自知力, 排除谵妄",
    "seizure": "原发全面性或部分/局灶性癫痫发作",
    "non_scarring_alopecia": "临床观察到非瘢痕性脱发",
    "oral_ulcers": "临床观察到口腔溃疡",
    "subacute_or_discoid_lupus": "亚急性皮肤狼疮或盘状狼疮(临床观察/活检)",
    "acute_cutaneous_lupus": "颊部红斑或泛发性斑丘疹(急性皮肤狼疮)",
    "pleural_or_pericardial_effusion": "影像(超声/X线/CT/MRI)证实胸腔或心包积液",
    "acute_pericarditis": "≥2项: 心包性胸痛/心包摩擦音/广泛ST抬高或PR压低/新发或加重积液",
    "joint_involvement": "≥2关节滑膜炎(肿胀/积液) 或 ≥2关节压痛 + 晨僵≥30分钟",
    "proteinuria_gt_0_5g": "24h尿蛋白 >0.5g 或等效尿蛋白/肌酐比",
    "renal_biopsy_class_2_or_5": "肾活检 ISN/RPS II型(系膜增生性)或 V型(膜性)狼疮肾炎",
    "renal_biopsy_class_3_or_4": "肾活检 ISN/RPS III型(局灶)或 IV型(弥漫)狼疮肾炎",
    "antiphospholipid_antibody": "抗心磷脂(中高滴度>40或>99百分位)/抗β2GP1/狼疮抗凝物 阳性",
    "low_c3_or_c4": "C3 或 C4 低于正常下限",
    "low_c3_and_c4": "C3 和 C4 均低于正常下限",
    "anti_dsdna_or_sm": "抗dsDNA(≥90%特异性免疫法)或 抗Sm 抗体阳性",
}

ENTRY_DEFINITION = "ANA ≥ 1:80 (HEp-2 细胞免疫荧光或等效法), 至少一次"


@dataclasses.dataclass
class SleScore:
    total: int                       # 跨域求和 (同域取max后)
    classified: bool                 # 是否符合 2019 EULAR/ACR 分类标准
    ana_positive: bool               # 入门门槛
    domain_breakdown: dict           # {域: 该域最高分}
    matched: list                    # [(域, 分值), ...] 所有命中标准
    reason: str                      # 人类可读判定理由


_engine: RuleEngine | None = None


def _get_engine() -> RuleEngine:
    global _engine
    if _engine is None:
        _engine = RuleEngine.from_yaml(str(CRITERIA_YAML))
    return _engine


def make_inputs(present) -> dict:
    """把"命中特征名列表"→ 全特征布尔字典 (引擎要求所有 inputs 列都在)."""
    d = {f: False for f in ALL_FEATURES}
    for f in present:
        if f not in d:
            raise KeyError(f"未知 SLE 特征: {f!r} (合法见 ALL_FEATURES)")
        d[f] = True
    return d


def score_sle(features, ana_positive: bool) -> SleScore:
    """算 SLE 分类分.

    features: dict[特征名->bool] 或 命中特征名的 list/set/tuple.
    ana_positive: 入门 ANA≥1:80 是否满足.
    """
    if isinstance(features, (list, set, tuple)):
        features = make_inputs(features)
    res = _get_engine().eval_decision_table(TABLE_ID, features)

    domains = res.outputs["domain"]
    scores = res.outputs["score"]
    domain_max: dict[str, int] = {}
    matched: list = []
    for dom, sc in zip(domains, scores):
        if dom == "none":
            continue
        domain_max[dom] = max(domain_max.get(dom, 0), sc)  # 同域取最高分
        matched.append((dom, sc))
    total = sum(domain_max.values())                       # 跨域求和
    has_clinical = any(d in CLINICAL_DOMAINS for d in domain_max)
    classified = ana_positive and has_clinical and total >= 10

    if not ana_positive:
        reason = "入门标准未满足(ANA<1:80) → 不予分类"
    elif not has_clinical:
        reason = f"总分{total}但无临床域标准(需≥1条临床) → 不予分类"
    elif total < 10:
        reason = f"总分{total}<10 → 未达分类阈值"
    else:
        reason = f"ANA阳性 + 含临床域 + 总分{total}≥10 → 符合 2019 EULAR/ACR 分类标准"
    return SleScore(total, classified, ana_positive, domain_max, matched, reason)


# ===========================================================================
# P0 验证: 每个域覆盖 + 两条棘手规则(同域取max / 至少1条临床域)
# ===========================================================================
def _verify() -> int:
    # (名称, ANA+, present特征, 期望总分, 期望分类)
    cases = [
        ("经典SLE",            True,  ["acute_cutaneous_lupus", "joint_involvement",
                                       "anti_dsdna_or_sm", "low_c3_and_c4"], 22, True),
        ("刚好10分",            True,  ["joint_involvement", "low_c3_and_c4"], 10, True),
        ("同域取max·血液",      True,  ["leukopenia", "thrombocytopenia",
                                       "autoimmune_hemolysis"], 4, False),   # 3,4,4→域max=4
        ("同域取max·皮肤",      True,  ["oral_ulcers", "acute_cutaneous_lupus"], 6, False),  # 2,6→max=6, <10
        ("不够线(同域两条)",    True,  ["oral_ulcers", "non_scarring_alopecia"], 2, False),
        ("入门ANA阴性",         False, ["acute_cutaneous_lupus", "joint_involvement",
                                       "anti_dsdna_or_sm", "low_c3_and_c4"], 22, False),
        ("全10域各一条",        True,  ["fever", "thrombocytopenia", "seizure",
                                       "acute_cutaneous_lupus", "acute_pericarditis",
                                       "joint_involvement", "renal_biopsy_class_3_or_4",
                                       "antiphospholipid_antibody", "low_c3_and_c4",
                                       "anti_dsdna_or_sm"], 51, True),
        ("仅免疫域(无临床)",    True,  ["antiphospholipid_antibody", "low_c3_and_c4",
                                       "anti_dsdna_or_sm"], 12, False),       # 12≥10但无临床→不分类
    ]
    print("=" * 72)
    print("SLE 计分模块 P0 验证 (期望分数 = 手算 EULAR/ACR 2019 标准答案)")
    print("=" * 72)
    allok = True
    for name, ana, present, exp_total, exp_cls in cases:
        r = score_sle(present, ana)
        ok = (r.total == exp_total and r.classified == exp_cls)
        allok &= ok
        print(f"  {'✅' if ok else '❌'} {name:18s} 总分={r.total:2d}(期望{exp_total:2d}) "
              f"分类={'SLE ' if r.classified else '非SLE'}(期望{'SLE ' if exp_cls else '非SLE'}) "
              f"域={r.domain_breakdown}")
    print("-" * 72)
    print(f"  {'✅ 全部命中标准答案' if allok else '❌ 有偏差'} "
          f"| 覆盖: 10 域 + 同域取max + 至少1条临床域规则")
    print("=" * 72)
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(_verify())
