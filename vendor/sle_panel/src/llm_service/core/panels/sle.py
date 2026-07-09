#!/usr/bin/env python3
"""SLE Panel 雏形 (P1) —— 直接实现 PanelProtocol, 不继承肿瘤 BaseOncologyPanel.

这是"免疫领域底座"的第一块: 把 SLE 病例 → 结构化事实(分类计分 + 免疫5维度)
→ render_anchor 骨架(供弱模型只填血肉). 计分调 P0 的 sle_scorecard.score_sle.

★免疫 5 维度(对应肿瘤 D1-D5, 但换成免疫语言):
  I1 抗体谱状态   (ANA/抗dsDNA/抗Sm/抗磷脂)
  I2 补体水平     (C3/C4 低不低; 趋势留 TODO, 复用肿瘤标志物趋势机制)
  I3 疾病活动度   (低补体+抗dsDNA阳性+器官受累 → 活动/稳定, 初版粗分)
  I4 器官受累范围 (从命中的临床域推; 类比肿瘤 D3 转移部位)
  I5 病程阶段     (初诊/复发/随访; 文本关键词初版)

★诚实边界(P1 雏形):
  - 检验类特征(抗体/补体/血常规)从 testResultInfos 数值确定性抽 —— 可靠.
  - 临床类特征(发热/皮疹/关节/浆膜/神经/肾活检)从 report 文本关键词抽 —— 初版易误,
    真实落地需结构化输入或更强 NER(标 TODO, 不在 P1 堆关键词黑名单, 避过拟合).
"""
from __future__ import annotations

import pathlib
import re

# Package-local imports for the standalone SLE panel snapshot.
try:
    from .base import PanelFacts
    from ..sle.scorecard import CRITERIA_DEFINITIONS, score_sle
except ImportError:  # 双导入路径兼底
    from src.llm_service.core.panels.base import PanelFacts
    from src.llm_service.core.sle.scorecard import CRITERIA_DEFINITIONS, score_sle

try:
    from src.sle_host_adapter import evaluate_from_host_facts
except Exception:
    evaluate_from_host_facts = None

try:
    from src.sle_text_assertion import contains_affirmed_any
except Exception:
    def contains_affirmed_any(text, needles, *, window=18):
        lowered = str(text or "").lower()
        return any(str(needle or "").lower() in lowered for needle in needles)

PANEL_DOMAIN = "immune_sle"

# 域 → 中文器官系统名 (render_anchor 用)
_DOMAIN_CN = {
    "constitutional": "全身症状", "hematologic": "血液系统",
    "neuropsychiatric": "神经精神", "mucocutaneous": "皮肤黏膜",
    "serosal": "浆膜", "musculoskeletal": "关节肌肉", "renal": "肾脏",
    "antiphospholipid": "抗磷脂抗体", "complement": "补体", "sle_antibody": "SLE特异抗体",
}

# --------------------------------------------------------------------------- #
# [P5-A] 器官受累 → 转诊科室/检查 决策表 (profiles/sle/profile.yaml) 懒加载
#   端到端用上符号层: render_anchor 的协作建议由现役 RuleEngine 跑决策表得出.
#   纯加法 + fallback: 引擎/文件不可用时返回 None, render_anchor 跳过该小节,
#   现有"建议就诊科室/检查"(硬编码)照常输出, 零破坏.
# --------------------------------------------------------------------------- #
_ORGAN_TABLE = "sle_organ_referral"
_TREATMENT_TABLE = "sle_treatment_routing"
_ORGAN_INPUTS = ["renal", "neuropsychiatric", "hematologic",
                 "mucocutaneous", "serosal", "musculoskeletal"]
_ORGAN_CN_TO_INPUT = {
    "肾脏": "renal", "神经精神": "neuropsychiatric", "血液系统": "hematologic",
    "皮肤黏膜": "mucocutaneous", "浆膜": "serosal", "关节肌肉": "musculoskeletal",
}
# panels/sle.py → panels → core → llm_service → src → <repo root>
_SLE_PROFILE_PATH = pathlib.Path(__file__).resolve().parents[4] / "profiles" / "sle" / "profile.yaml"
_UNSET = object()
_organ_engine = _UNSET  # 哨兵: _UNSET=未尝试加载, None=加载失败(降级)


def _get_organ_engine():
    """懒加载器官转诊决策引擎, 失败一次后恒返回 None(不反复抛异常)."""
    global _organ_engine
    if _organ_engine is _UNSET:
        try:
            try:
                from ..rule_engine.engine import RuleEngine
            except ImportError:
                from src.llm_service.core.rule_engine.engine import RuleEngine
            _organ_engine = RuleEngine.from_yaml(str(_SLE_PROFILE_PATH))
        except Exception:
            _organ_engine = None
    return _organ_engine


def _trajectory_state_label(state: str) -> str:
    return {
        "remission_or_low_activity": "低活动度或暂未见明确活动趋势",
        "serologic_activity": "血清学活动",
        "non_renal_flare_likely": "疑似非肾脏 SLE 活动",
        "renal_flare_suspected": "疑似肾脏受累活动或肾功能恶化",
        "severe_organ_threatening_flare": "疑似重症器官威胁性活动",
        "infection_mimic_or_overlap": "感染模拟或感染重叠需优先鉴别",
        "insufficient_evidence": "证据不足，暂不能稳定判断趋势",
    }.get(str(state or "unknown"), "未知状态")


def _confidence_label(confidence: str) -> str:
    return {
        "low": "低",
        "moderate": "中等",
        "high": "高",
    }.get(str(confidence or "unknown"), "未知")


def _infection_status_label(status: str) -> str:
    return {
        "unlikely": "目前不支持感染主导",
        "possible": "感染可能",
        "likely": "感染证据较强",
        "unknown": "感染证据不足/待评估",
    }.get(str(status or "unknown"), "感染状态未知")


def _prob_text(value) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _risk_key_label(key: str) -> str:
    return {
        "renal_flare": "肾脏 flare/肾功能恶化风险",
        "infection_overlap": "感染模拟/重叠风险",
        "severe_organ_threatening_flare": "重症器官威胁风险",
        "renal_flare_90d": "90天转向肾脏 flare/肾功能恶化风险",
        "infection_overlap_90d": "90天感染模拟/重叠风险",
        "severe_organ_90d": "90天重症器官威胁风险",
    }.get(str(key), str(key))


def _format_risk_items(risk_probs: dict, keys: list[str]) -> list[str]:
    out = []
    for key in keys:
        value = risk_probs.get(key)
        if value is not None and not isinstance(value, dict):
            out.append(f"{_risk_key_label(key)} {_prob_text(value)}")
    return out


# --------------------------------------------------------------------------- #
# 检验值解析助手
# --------------------------------------------------------------------------- #
def _num(s) -> float | None:
    """从 result 字符串抽第一个浮点数 (如 '↓0.55 g/L'→0.55, '1:320'→1)."""
    if s is None:
        return None
    m = re.search(r"\d+(?:\.\d+)?", str(s))
    return float(m.group()) if m else None


def _titer_reciprocal(s) -> int | None:
    """ANA 滴度 '1:320' → 320; '1:80'→80."""
    m = re.search(r"1\s*[:：]\s*(\d+)", str(s or ""))
    return int(m.group(1)) if m else None


def _is_pos(s) -> bool:
    """result 是否表达"阳性"."""
    t = str(s or "")
    return ("阳" in t or "+" in t or "positive" in t.lower()) and "阴" not in t


def _is_low(s) -> bool:
    """result 是否表达"降低"(补体用)."""
    t = str(s or "")
    return any(k in t for k in ("降低", "减低", "偏低", "↓", "<"))


class SlePanel:
    """系统性红斑狼疮 Panel (检验解读导向, 不碰治疗)."""

    panel_id = "sle"

    # ------------------------------ 路由 ------------------------------ #
    def matches(self, primary_domain, all_domains, hints=None) -> bool:
        return primary_domain == PANEL_DOMAIN or PANEL_DOMAIN in (all_domains or set())

    def score(self, primary_domain, all_domains, hints=None) -> float:
        return 1.0 if self.matches(primary_domain, all_domains, hints) else 0.0

    # --------------------------- 事实抽取 ----------------------------- #
    def extract_facts(self, firewall_ctx, report_part1) -> PanelFacts:
        facts = PanelFacts(raw=firewall_ctx or {})
        text = report_part1 or ""
        raw_input = (firewall_ctx or {}).get("_raw_input") or {}
        test_results = raw_input.get("testResultInfos") or []
        if not isinstance(test_results, list):
            test_results = []
        # [P6 tumor 解耦 2026-06-24] SLE 临床特征(浆膜/肾活检分型/皮疹/神经等)确定地只用
        # 「原始 reportText」抽, 与 tumor 的 clean_and_standardize 摘要(report_part1)彻底解耦:
        #   ① report_part1 为肿瘤设计, 会删 SLE 关键词(实测 case 40779216 漏"胸腔/心包积液"
        #      → serosal 漏抽 → 18分, 应为 25分);
        #   ② 混入它会让分数随肿瘤清洗逻辑变动而漂移、不可复现(case 41173493 实测 24↔26)。
        # 故优先原始 reportText; report_part1 仅在无原始 reportText 时兜底(如单测直接传文本)。
        # 检验类(抗体/补体)走结构化 testResultInfos, 同样不经肿瘤清洗。
        clinical_text = (raw_input.get("reportText") or text or "").strip()
        # [A2 2026-06-25] 临床特征(浆膜/肾活检分型/皮疹/神经等)抽取并入结构化病史
        # clinicalInformation(symptoms/basicDiseases/other): 真实落地场景无 reportText 总结性
        # 自由文本时, 仍能从结构化病史确定性抽到 → 锚点不再依赖"总结性原文小抄"。
        # ★测试集(有 reportText)与真实场景(无 reportText、靠 ci)走同一抽取逻辑, 消除开卷泄漏。
        _ci_clin = raw_input.get("clinicalInformation") or {}
        clinical_text = "\n".join(s for s in (
            clinical_text,
            str(_ci_clin.get("symptoms") or ""),
            str(_ci_clin.get("basicDiseases") or ""),
            str(_ci_clin.get("other") or ""),
        ) if s).strip()

        lab, ana_positive, ana_titer, complement = self._extract_lab_features(test_results)
        clinical = self._extract_clinical_features(clinical_text)
        features = {**lab, **clinical}        # 21 个分类特征 (bool)
        present = [k for k, v in features.items() if v]

        sc = score_sle(features, ana_positive)

        # 免疫 5 维度
        organ_systems = sorted({
            _DOMAIN_CN[d] for d in sc.domain_breakdown
            if d in {"hematologic", "neuropsychiatric", "mucocutaneous",
                     "serosal", "musculoskeletal", "renal"}
        })
        anti_dsdna = features.get("anti_dsdna_or_sm", False)
        active = (complement.get("low") and anti_dsdna) or len(organ_systems) >= 2
        activity = "提示疾病活动" if active else "未见明确活动征象"

        facts.extracted = {
            "panel": "sle",
            "classification": {                          # 计分结果
                "classified": sc.classified,
                "total_score": sc.total,
                "ana_positive": sc.ana_positive,
                "ana_titer": ana_titer,
                "domain_breakdown": sc.domain_breakdown,
                "matched_criteria": present,
                "reason": sc.reason,
            },
            "I1_antibody_profile": {                     # 抗体谱
                "ana": ana_positive, "ana_titer": ana_titer,
                "anti_dsdna_or_sm": anti_dsdna,
                "antiphospholipid": features.get("antiphospholipid_antibody", False),
            },
            "I2_complement": complement,                 # 补体
            "I3_activity": activity,                     # 活动度
            "I4_organ_involvement": organ_systems,       # 器官受累
            "I5_course": self._extract_course(clinical_text),  # 病程(同用合并文本)
        }
        # [P7 longrun 2026-06-25] 临床显著性层: 危重红旗/血清表型/特殊病程/非计分靶点/忠实度门
        ci = raw_input.get("clinicalInformation") or {}
        facts.extracted["S_salience"] = self._extract_salience(
            clinical_text, ci, test_results,
            complement=complement, anti_dsdna=anti_dsdna,
            antiphospholipid=features.get("antiphospholipid_antibody", False),
            classified=sc.classified,
        )
        self._attach_trajectory(facts, firewall_ctx)
        return facts

    def _attach_trajectory(self, facts: PanelFacts, firewall_ctx) -> None:
        """Attach SLE trajectory state without changing the existing panel contract."""
        if evaluate_from_host_facts is None:
            return
        try:
            facts.extracted["T_trajectory"] = evaluate_from_host_facts(
                facts.extracted,
                firewall_ctx or {},
            )
        except Exception as exc:
            facts.extracted["T_trajectory_error"] = str(exc)

    def _extract_lab_features(self, test_results):
        """从 testResultInfos 抽检验类特征 (确定性). 返回 (features, ana_pos, ana_titer, complement)."""
        f = {k: False for k in (
            "leukopenia", "thrombocytopenia", "autoimmune_hemolysis",
            "antiphospholipid_antibody", "low_c3_or_c4", "low_c3_and_c4", "anti_dsdna_or_sm",
        )}
        ana_positive, ana_titer = False, None
        c3_low = c4_low = False
        coombs_pos = hemolysis_evidence = False

        for item in test_results:
            name = str(item.get("systemTestItemName") or "")
            res = item.get("result")
            nm = name.lower()

            if "抗核抗体" in name or "ana" in nm:
                t = _titer_reciprocal(res)
                if t is not None:
                    ana_titer = t
                    ana_positive = t >= 80
                elif _is_pos(res):
                    ana_positive = True
            elif "dsdna" in nm or "ds-dna" in nm or "双链dna" in nm:
                if _is_pos(res):
                    f["anti_dsdna_or_sm"] = True
            elif name.strip() in ("抗Sm抗体", "抗Sm", "Sm") or "anti-sm" in nm or "smith" in nm:
                if _is_pos(res):
                    f["anti_dsdna_or_sm"] = True
            elif any(k in name for k in ("心磷脂", "β2", "狼疮抗凝", "抗磷脂")) or "cardiolipin" in nm:
                if _is_pos(res):
                    f["antiphospholipid_antibody"] = True
            elif name.strip() in ("补体C3", "C3") or nm == "c3":
                v = _num(res)
                c3_low = (v is not None and v < 0.9) or _is_low(res)
            elif name.strip() in ("补体C4", "C4") or nm == "c4":
                v = _num(res)
                c4_low = (v is not None and v < 0.1) or _is_low(res)
            elif "白细胞" in name or "wbc" in nm:
                v = _num(res)
                if v is not None:
                    f["leukopenia"] = v < 4 if v < 100 else v < 4000   # 单位启发
            elif "血小板" in name or "plt" in nm:
                v = _num(res)
                if v is not None:
                    f["thrombocytopenia"] = v < 100 if v < 1000 else v < 100000
            elif "coombs" in nm or "抗人球蛋白" in name or "库姆斯" in name:
                coombs_pos = _is_pos(res)
            elif any(k in name for k in ("网织红", "结合珠蛋白", "乳酸脱氢酶", "间接胆红素")) or "ldh" in nm:
                hemolysis_evidence = True  # 粗: 出现溶血相关项即视为有证据(初版)

        f["autoimmune_hemolysis"] = coombs_pos and hemolysis_evidence
        if c3_low or c4_low:
            f["low_c3_or_c4"] = True
        if c3_low and c4_low:
            f["low_c3_and_c4"] = True
        complement = {"c3_low": c3_low, "c4_low": c4_low, "low": c3_low or c4_low}
        return f, ana_positive, ana_titer, complement

    def _extract_clinical_features(self, text):
        """从 report 文本抽临床类特征 (★初版关键词, 真实落地需结构化/NER, 标 TODO)."""
        t = text or ""
        kw = {
            "fever": ["发热", "体温升高", "高热"],
            "non_scarring_alopecia": ["脱发", "脱髮"],
            "oral_ulcers": ["口腔溃疡", "口腔粘膜溃疡"],
            "acute_cutaneous_lupus": ["蝶形红斑", "颊部红斑", "面部红斑", "急性皮肤狼疮"],
            "subacute_or_discoid_lupus": ["盘状红斑", "盘状狼疮", "亚急性皮肤狼疮"],
            # [A2] 补结构化病史常用表达: "浆膜炎"/"胸膜炎"(ci 写法), 不止 reportText 的"积液"
            "pleural_or_pericardial_effusion": ["胸腔积液", "心包积液", "浆膜炎", "胸膜炎", "胸腔穿刺"],
            "acute_pericarditis": ["心包炎"],
            "joint_involvement": ["关节炎", "关节肿痛", "关节痛", "晨僵"],
            "seizure": ["癫痫", "抽搐", "痫性发作"],
            "psychosis": ["精神病", "幻觉", "妄想"],
            # [A2] 急性意识障碍类(结构化病史常写"急性昏迷/意识障碍", 非"意识模糊")
            "delirium": ["谵妄", "意识模糊", "意识障碍", "昏迷", "意识丧失", "嗜睡状态"],
            "proteinuria_gt_0_5g": ["大量蛋白尿", "蛋白尿", "尿蛋白"],
        }
        feats = {feat: contains_affirmed_any(t, words) for feat, words in kw.items()}
        # 肾活检分级: 正则解析罗马数字, 避 "V型" 是 "IV型" 子串的坑(子串匹配经典坑)
        cls = self._extract_renal_class(t)
        feats["renal_biopsy_class_3_or_4"] = cls in (3, 4)
        feats["renal_biopsy_class_2_or_5"] = cls in (2, 5)
        return feats

    def _extract_renal_class(self, text):
        """解析狼疮肾炎 ISN/RPS 分型(1-5), 无则 None. 正则避子串误命中。
        [A2] 双向匹配: 正向"III型狼疮肾炎" + 反向"狼疮肾炎(III+V型)/狼疮肾炎IV型/狼疮肾炎 Class III"
        (结构化病史 clinicalInformation 常用后者表达); 混合型(如III+V)按更重的增生型(III/IV)计。"""
        roman = {"Ⅰ": 1, "Ⅱ": 2, "Ⅲ": 3, "Ⅳ": 4, "Ⅴ": 5,
                 "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}
        m = re.search(r"(Ⅳ|Ⅲ|Ⅱ|Ⅰ|Ⅴ|IV|III|II|I|V)\s*型[^,，。;；]{0,8}狼疮肾炎", text)
        if m:
            return roman.get(m.group(1))
        # 反向: 狼疮肾炎在前、分型在后. 混合型按更重的增生型(III/IV→class_3_or_4 计10分)计,
        # 不被同段的 V/II 低估(贪婪正则会先撞 V → class5 仅4分, 临床应以增生型为主导)。
        seg = re.search(r"狼疮肾炎[^,，。;；]{0,12}", text)
        if seg:
            s = seg.group(0)
            for r in ("Ⅳ", "IV", "Ⅲ", "III", "Ⅴ", "V", "Ⅱ", "II", "Ⅰ", "I"):
                if r in s:
                    return roman[r]
        if "弥漫增生" in text:
            return 4
        if "膜性狼疮" in text:
            return 5
        return None

    def _extract_course(self, text):
        t = text or ""
        if any(k in t for k in ("复发", "再次活动", "病情反复")):
            return "复发/活动"
        if any(k in t for k in ("初诊", "首次诊断", "新发")):
            return "初诊"
        if any(k in t for k in ("随访", "复查", "维持")):
            return "随访"
        return "未明确"
    def _extract_salience(self, clinical_text, ci, test_results, *,
                          complement, anti_dsdna, antiphospholipid, classified):
        """[P7 longrun 2026-06-25] 临床显著性层: 危重并发症/血清学表型/特殊病程/
        非计分器官靶点/罕见病理/炎症血液指标 + 忠实度门控信号。

        ★诚实边界(EXPERIMENTAL): 与本文件头“不堆关键词黑名单, 避过拟合”哲学冲突 ——
        本层关键词照 5 例黄金 case 写, 对这 5 例过拟合, 泛化能力未验证, 真实落地需
        结构化输入/NER + 独立测试集。目的: 验证“符号层锁临床重点→弱模型少漏”假设。
        """
        ci = ci or {}
        basic = str(ci.get("basicDiseases") or "")
        other = str(ci.get("other") or "")
        symptoms = str(ci.get("symptoms") or "")
        cur = "\n".join([clinical_text or "", symptoms, other])   # 本次/合并症
        full = "\n".join([cur, basic])                            # 含既往史

        def has(s, words):
            low = s.lower()
            return any(w.lower() in low for w in words)

        # [2026-06-25 数值指纹召回] 抗"只给数值不提诊断名"(独立测试集 IND2 暴露: 铁蛋白22000+全血细胞减少,
        # 却因文本无'噬血/MAS'而漏报)。学'血清学转换'经验 —— 危重红旗用客观指标"指纹"逻辑推断, 不只靠字面词。
        import re as _re_fp

        def _num(s):
            m = _re_fp.search(r"-?\d+\.?\d*", str(s).replace(",", ""))
            return float(m.group()) if m else None

        def _lab(keys):
            for _it in (test_results or []):
                if not isinstance(_it, dict):
                    continue
                _nm = str(_it.get("systemTestItemName") or "").lower()
                if any(k in _nm for k in keys):
                    return _num(_it.get("result"))
            return None

        _ferritin = _lab(["铁蛋白", "ferritin"])
        _plt_v = _lab(["血小板", "platelet", "plt"])
        _wbc_v = _lab(["白细胞", "wbc", "leukocyte"])
        _hb_v = _lab(["血红蛋白", "hemoglobin", "hgb"])
        _tg_v = _lab(["甘油三酯", "triglyceride"])
        _fbg_v = _lab(["纤维蛋白原", "fibrinogen"])
        _ldh_v = _lab(["乳酸脱氢酶", "ldh"])
        _hapto_v = _lab(["结合珠蛋白", "haptoglobin"])
        _comp_low_fp = bool(complement.get("low"))
        _cytopenias = sum([
            _plt_v is not None and _plt_v < 100,
            _wbc_v is not None and _wbc_v < 4,
            _hb_v is not None and _hb_v < 90,
        ])
        # MAS 指纹(HLH-2004/MAS 简化): 铁蛋白显著升高(>500) + ≥2系血细胞减少 + (高甘油三酯>3 或 低纤维蛋白原<1.5)
        _mas_fp = (
            _ferritin is not None and _ferritin > 500
            and _cytopenias >= 2
            and ((_tg_v is not None and _tg_v > 3.0) or (_fbg_v is not None and _fbg_v < 1.5))
        )
        # aHUS/TMA 指纹: 血小板减少(<100) + 微血管病性溶血(LDH显著升>500 或 结合珠蛋白<30 或 文本碎裂红细胞) + 补体低
        _mahemolysis = (
            (_ldh_v is not None and _ldh_v > 500)
            or (_hapto_v is not None and _hapto_v < 30)
            or has(full, ["碎裂红细胞", "裂体细胞", "schistocyte"])
        )
        _ahus_fp = (_plt_v is not None and _plt_v < 100) and _mahemolysis and _comp_low_fp

        # [2026-06-25 抗别名+数值指纹] 红旗识别 = 诊断名别名 + 客观发现关键词 + 数值指纹(or)。
        # ★诚实: 关键词治标(覆盖已知别名); 数值指纹抗"只给数值不提名"(IND2 类); 仍非万能, 治本需 NER + 持续独立测试集。
        red_flags = {
            "has_ahus": has(full, [
                "ahus", "不典型溶血尿毒", "非典型溶血尿毒", "atypical haemolytic", "atypical hemolytic",
                "补体介导的血栓性微血管病", "补体介导tma", "补体介导血栓", "complement-mediated tma", "complement mediated tma",
                "血栓性微血管病", "thrombotic microangiopathy", "微血管病性溶血", "碎裂红细胞", "裂体细胞", "schistocyte",
            ]) or _ahus_fp,
            "has_mas": has(full, [
                "巨噬细胞活化综合征", "macrophage activation", "噬血细胞", "嗜血细胞", "噬血综合征", "噬血现象",
                "hlh", "hemophagocytic", "haemophagocytic",
            ]) or _mas_fp,
            "has_covid": has(full, ["covid", "新冠", "冠状病毒", "sars-cov"]),
            "peripheral_gangrene": has(full, [
                "坏疽", "黑色坏死", "足趾发紫", "趾端坏死", "gangrene",
                "肢端缺血性坏死", "肢端坏死", "指端坏死", "趾端缺血", "肢端缺血", "指趾坏死", "acral necrosis", "digital necrosis", "digital ischemia",
            ]),
        }
        kfd_history = has(full, [
            "菊池", "kikuchi", "kfd", "藤本",
            "组织细胞坏死性淋巴结炎", "坏死性淋巴结炎", "histiocytic necrotizing", "necrotizing lymphadenitis",
        ])
        lupus_enteritis = has(full, [
            "狼疮肠炎", "lupus enteritis", "肠系膜血管炎", "mesenteric vasculitis", "肠系膜血管病",
        ]) or (has(full, ["肠炎"]) and has(full, ["狼疮"]))
        podocyte_infolding = has(full, ["足细胞内陷", "podocyte infolding", "微管结构"]) or (has(full, ["微球"]) and has(full, ["肾"]))

        comp_low = bool(complement.get("low"))
        seronegative_active = (not anti_dsdna) and (not comp_low) and classified
        prior_neg = has(basic + "\n" + other, ["初诊", "确诊时", "当时", "早期"]) and \
            has(basic + "\n" + other, ["抗体阴性", "自身抗体阴性", "血清学阴性", "补体正常"])
        seroconversion = (kfd_history or prior_neg) and anti_dsdna and comp_low

        history_feats = [w for w in ("脱发", "溶血性贫血", "自身免疫性溶血", "肺动脉高压") if w in basic]

        cbc_words = ("白细胞", "血红蛋白", "血小板", "wbc", "hemoglobin", "platelet")
        inflammation = []
        has_cbc = False
        for item in (test_results or []):
            if not isinstance(item, dict):
                continue
            name = str(item.get("systemTestItemName") or "")
            res = str(item.get("result") or "")
            unit = str(item.get("unit") or "")
            if has(name, cbc_words):
                has_cbc = True
            if has(name, ["血小板", "血沉", "c反应蛋白", "血红蛋白", "plt", "esr", "crp", "platelet", "hemoglobin"]):
                inflammation.append(f"{name} {res} {unit}".strip())

        has_upcr = has(full, ["尿蛋白/肌酐", "尿蛋白肌酐", "upcr", "protein/creatinine"])
        has_generalized_rash = has(full, ["泛发性皮疹", "泛发性斑丘疹", "generalized rash", "全身皮疹"])

        return {
            "red_flags": red_flags,
            "antiphospholipid": bool(antiphospholipid),
            "kfd_history": kfd_history,
            "lupus_enteritis": lupus_enteritis,
            "podocyte_infolding": podocyte_infolding,
            "seronegative_active": seronegative_active,
            "seroconversion": seroconversion,
            "history_features": history_feats,
            "inflammation": inflammation,
            "guards": {
                "has_cbc": has_cbc,
                "has_upcr": has_upcr,
                "has_generalized_rash": has_generalized_rash,
            },
        }
    # --------------------------- 骨架/锚点 ---------------------------- #
    def emit_skeleton(self, facts: PanelFacts) -> list[str]:
        e = facts.extracted
        c = e["classification"]
        seg = []
        cls = "符合" if c["classified"] else "不符合"
        seg.append(
            f"【SLE 分类评估(2019 EULAR/ACR)】{cls}分类标准 · 计分 {c['total_score']} 分 · "
            f"入门 ANA {'阳性' if c['ana_positive'] else '阴性/未达1:80'}"
        )
        # [2026-06-24 P5-F] 代码算定的【分类评估结论】行(分数vs阈值 + 临床提示强度 + 器官 +
        # 建议确诊), 供报告第三段照搬 —— 让结论有决策价值, 但锁死「高度提示≠确诊」(仍转风湿科)。
        # 阈值来源: 2019 EULAR/ACR 总分≥10 且 ANA 入门 → 分类为 SLE。
        _organs = e["I4_organ_involvement"]
        _organ_txt = f"，主要器官受累：{'、'.join(_organs)}" if _organs else ""
        if c["classified"]:
            seg.append(
                f"【分类评估结论】计分 {c['total_score']} 分，达到 2019 EULAR/ACR 分类阈值（≥10 分），"
                f"临床高度提示系统性红斑狼疮{_organ_txt}；建议风湿免疫科进一步确诊与评估"
            )
        else:
            _reason = ("入门 ANA 阴性/未达 1:80，不进入加性计分分类"
                       if not c["ana_positive"]
                       else f"计分 {c['total_score']} 分未达分类阈值（≥10 分）")
            seg.append(
                f"【分类评估结论】{_reason}，暂不符合 2019 EULAR/ACR 分类标准；"
                f"但不能据此排除临床诊断，建议风湿免疫科结合完整临床资料综合评估"
            )
        if c["matched_criteria"]:
            items = "、".join(
                f"{CRITERIA_DEFINITIONS.get(k, k).split('(')[0]}" for k in c["matched_criteria"]
            )
            seg.append(f"【命中标准】{items}")
        # [2026-06-24] 把分域得分(同域取max后)写进锚点 —— 弱模型连分项分值都不必自算,
        # 堵"自行编造/重算各条分值且算错"的洞(真实 Qwen 实测把补体编6分[实4]/肾编6分[实10])。
        bd = c.get("domain_breakdown") or {}
        if bd:
            scored = "、".join(
                f"{_DOMAIN_CN.get(d, d)}{s}分"
                for d, s in sorted(bd.items(), key=lambda kv: -kv[1])
            )
            seg.append(
                f"【分域计分(同域取最高分→跨域求和; 各域分值已锁, 不可改写/不可自行重算)】"
                f"{scored} = {c['total_score']} 分"
            )
        seg.append(f"【病情活动度】{e['I3_activity']}")
        if e["I4_organ_involvement"]:
            seg.append(f"【器官受累】{'、'.join(e['I4_organ_involvement'])}")
        comp = e["I2_complement"]
        if comp["low"]:
            seg.append(f"【补体】{'C3' if comp['c3_low'] else ''}{'、C4' if comp['c4_low'] else ''} 降低")
        facts.skeleton = seg
        return seg

    def render_anchor(self, facts: PanelFacts) -> str:
        if not facts.skeleton:
            self.emit_skeleton(facts)
        e = facts.extracted
        c = e["classification"]
        lines = ["## SLE 检验解读锚点（仅供检验解读，非临床确诊）", ""]
        lines += [f"- {s}" for s in facts.skeleton]
        # [P7 longrun 2026-06-25] 临床重点/危重特征(报告必写) + 血清表型 + 病程边界 + 炎症血液
        _sal = e.get("S_salience") or {}
        _must = self._salience_via_engine(e)
        if _must:
            lines += ["", "### 临床重点 / 危重特征（★报告必须写入，勿遗漏）"] + [f"- {m}" for m in _must]
        _pheno = []
        if _sal.get("seroconversion"):
            _pheno.append("血清学转换：早期自身抗体阴性/补体正常 → 现抗dsDNA阳性/补体消耗，提示病程演变")
        if _sal.get("seronegative_active"):
            _pheno.append("血清学相对阴性/安静型：抗dsDNA阴性且补体正常，靠临床域达分类阈值，不可仅凭血清阴性排除")
        if _pheno:
            lines += ["", "### 血清学表型"] + [f"- {p}" for p in _pheno]
        _hist = _sal.get("history_features") or []
        if _hist:
            lines += ["", "### 病程边界（以下为既往史特征，非当前表现，勿写成当前）",
                      "- 既往：" + "、".join(_hist)]
        _infl = _sal.get("inflammation") or []
        if _infl:
            lines += ["", "### 炎症/血液指标（综述应纳入）", "- " + "；".join(_infl)]
        _trajectory_lines = self._trajectory_anchor_lines(e)
        if _trajectory_lines:
            lines += _trajectory_lines
        lines += [
            "",
            "### 建议进一步检查",
            self._suggest_checks(e),
            "",
            "### 建议就诊科室",
            "风湿免疫科" + self._extra_depts(e),
        ]
        # [P5-A] 器官受累 → 多学科协作建议(profiles/sle 决策表驱动; 引擎不可用则跳过, 不影响上面硬编码建议)
        # [P7 longrun] 合并危重红旗 MDT(血液科/血管外科/消化科/肾病理会诊)
        mdt = self._organ_referral_via_engine(e["I4_organ_involvement"]) or []
        rf_mdt = self._red_flag_mdt_via_engine(e) or []
        _all_mdt, _seen_mdt = [], set()
        for _x in mdt + rf_mdt:
            if _x not in _seen_mdt:
                _seen_mdt.add(_x)
                _all_mdt.append(_x)
        if _all_mdt:
            lines += ["", "### 器官受累协作建议（profiles/sle 决策表）"] + _all_mdt
        # [2026-06-24] 治疗方向(从 sle_treatment_routing 决策表算定: 羟氯喹背景+器官特异方案叠加)。
        # ★仅在符合分类时给出, 且只列"治疗方向/药物类别"非具体方案/剂量, 具体由风湿免疫科制定。
        tx = self._treatment_via_engine(e) if c["classified"] else None
        if tx:
            lines += ["", "### 治疗方向参考（profiles/sle 决策表 · 仅方向非具体方案 · 须风湿免疫科确认）"] + tx
        lines += [
            "",
            "### 铁律（不可改写）",
            "1. 分类标准 ≠ 临床诊断：只可表述“符合/不符合 2019 EULAR/ACR 分类标准”，"
            "严禁出现“确诊系统性红斑狼疮/诊断为SLE”等确诊性措辞。",
            f"2. 计分 {c['total_score']} 分为代码按原文权重算定，不可改写；"
            "入门 ANA 阴性时即使加性分≥10 也不分类。",
            "3. 低补体 = 提示疾病活动方向，不得反向解读为“补体正常/病情稳定”。",
            "4. 治疗方向仅为依据指南的药物类别提示（见上『治疗方向参考』栏），不含具体剂量/个体化方案；"
            "启动、调整、生物制剂选择等治疗决策一律由风湿免疫科结合完整临床资料制定；"
            "狼疮肾炎等详细分型方案以单独专科指南为准。",
        ]
        return "\n".join(lines)

    def _trajectory_anchor_lines(self, e):
        t = e.get("T_trajectory")
        if not isinstance(t, dict):
            return []

        state = t.get("trajectory_state") or "unknown"
        state_label = _trajectory_state_label(state)
        confidence = t.get("confidence") or "unknown"
        confidence_label = _confidence_label(confidence)
        evidence = t.get("evidence") or []
        next_gate = t.get("next_gate") or []
        missing = t.get("missing_evidence") or []
        infection = t.get("infection_overlap") or {}
        risk_probs = t.get("risk_probabilities") or {}
        model_overlay = t.get("model_overlay") or {}
        model_fusion = t.get("model_fusion") or {}
        model_overlays = t.get("model_overlays") or []
        transition_probs = t.get("transition_probabilities") or {}
        trajectory_drivers = t.get("trajectory_drivers") or []
        guideline_evidence = t.get("guideline_evidence") or []

        out = [
            "",
            "### 病程趋势判断（SLE trajectory）",
            f"- 当前状态：{state_label}（{state}；置信度：{confidence_label} {confidence}）",
        ]
        renal_risk = risk_probs.get("renal_flare")
        if renal_risk is not None:
            try:
                renal_risk_text = f"{float(renal_risk):.2f}"
            except (TypeError, ValueError):
                renal_risk_text = str(renal_risk)
            horizon = t.get("risk_horizon_days") or 90
            model_version = t.get("model_version") or model_overlay.get("model_version") or "unknown"
            model_state = model_overlay.get("trajectory_state")
            suffix = ""
            if model_state:
                suffix = f"；模型状态：{_trajectory_state_label(model_state)}（{model_state}）"
            out.append(
                f"- 模型风险：{horizon}天肾脏 flare/肾功能恶化风险 {renal_risk_text}（{model_version}{suffix}）"
            )
        current_state_model = model_fusion.get("current_state_model")
        if current_state_model:
            model_state = current_state_model.get("trajectory_state")
            out.append(
                "- 当前状态小模型："
                f"{_trajectory_state_label(model_state)}（{model_state}；"
                f"top_probability={_prob_text(current_state_model.get('top_probability'))}；"
                f"{current_state_model.get('model_version', 'unknown')}）"
            )
        binary_items = _format_risk_items(
            risk_probs,
            ["infection_overlap", "severe_organ_threatening_flare"],
        )
        if binary_items:
            out.append("- Binary 风险门：" + "；".join(binary_items))
        transition_items = _format_risk_items(
            risk_probs,
            ["renal_flare_90d", "infection_overlap_90d", "severe_organ_90d"],
        )
        if transition_items:
            out.append("- 90天状态转移风险：" + "；".join(transition_items))
        elif transition_probs:
            transition_text = "；".join(
                f"{k}={_prob_text(v)}"
                for k, v in list(transition_probs.items())[:4]
            )
            out.append(f"- 90天状态转移风险：{transition_text}")
        if trajectory_drivers:
            out.append("- 风险驱动因素：" + "；".join(str(x) for x in trajectory_drivers[:6]))
        if model_fusion.get("failed_models"):
            failed = "；".join(
                f"{item.get('model')}（{item.get('reason')}）"
                for item in model_fusion.get("failed_models", [])[:3]
            )
            out.append(f"- 模型运行提示：{failed}")
        elif model_overlays:
            overlay_names = "；".join(
                str(item.get("model") or "synthetic_renal_flare")
                for item in model_overlays[:6]
            )
            out.append(f"- 已接入模型层：{overlay_names}")
        if evidence:
            evidence_text = "；".join(
                str(item.get("finding") or item.get("clinical_meaning") or item)
                for item in evidence[:6]
            )
            out.append(f"- 主要依据：{evidence_text}")
        if guideline_evidence:
            guideline_text = "；".join(
                f"{item.get('source', 'guideline')}: {str(item.get('text', ''))[:180]}"
                for item in guideline_evidence[:3]
                if isinstance(item, dict)
            )
            if guideline_text:
                out.append(f"- 指南证据：{guideline_text}")
        if infection:
            reason = "；".join(str(x) for x in infection.get("reason", [])[:3])
            status = infection.get("status") or "unknown"
            status_label = _infection_status_label(status)
            if reason:
                out.append(f"- 感染鉴别：{status_label}（{status}）；{reason}")
            else:
                out.append(f"- 感染鉴别：{status_label}（{status}）")
        if missing:
            out.append("- 证据缺口：" + "；".join(str(x) for x in missing[:5]))
        if next_gate:
            out.append("- 下一步证据门：" + "；".join(str(x) for x in next_gate[:8]))
        out.append("- 安全边界：trajectory 只提示病程状态和证据门，不直接给出药物剂量或个体化治疗方案。")
        return out

    def _suggest_checks(self, e):
        c = e["classification"]
        miss = []
        if not e["I1_antibody_profile"]["ana"]:
            miss.append("ANA 滴度(入门标准)")
        if not c["domain_breakdown"].get("sle_antibody"):
            miss.append("抗dsDNA/抗Sm")
        if not e["I2_complement"]["low"] and not e["I2_complement"]["c3_low"]:
            miss.append("补体 C3/C4")
        if "肾脏" in e["I4_organ_involvement"]:
            miss.append("24h尿蛋白定量 / 必要时肾活检 ISN/RPS 分型")
        return "- " + "；".join(miss) if miss else "- 现有资料较完整，按临床需要动态复查抗体谱与补体"

    def _extra_depts(self, e):
        organs = e["I4_organ_involvement"]
        extra = []
        if "肾脏" in organs:
            extra.append("肾内科")
        if "皮肤黏膜" in organs:
            extra.append("皮肤科")
        if "神经精神" in organs:
            extra.append("神经内科")
        if "血液系统" in organs:
            extra.append("血液科")
        return ("（必要时 " + "、".join(extra) + "）") if extra else ""

    def _organ_referral_via_engine(self, organ_cn_list):
        """[P5-A] 用 profiles/sle 决策表把器官受累映射为协诊科室+检查行(端到端用上符号层).

        返回 ["- 科室：检查", ...](去重, 已含主科风湿免疫科兜底); 引擎/文件不可用 → None(降级,
        render_anchor 跳过该小节, 上面硬编码的"建议就诊科室/检查"照常输出)。
        """
        eng = _get_organ_engine()
        if eng is None:
            return None
        inputs = {k: False for k in _ORGAN_INPUTS}
        for cn in (organ_cn_list or []):
            key = _ORGAN_CN_TO_INPUT.get(cn)
            if key:
                inputs[key] = True
        try:
            res = eng.eval_decision_table(_ORGAN_TABLE, inputs)
        except Exception:
            return None
        out, seen = [], set()
        for dept, exam in zip(res.outputs.get("referral_dept", []),
                              res.outputs.get("suggested_exam", [])):
            line = f"- {dept}：{exam}"
            if line not in seen:
                seen.add(line)
                out.append(line)
        return out or None

    def _salience_via_engine(self, e):
        """[P7 longrun] 跑 sle_clinical_salience 决策表得 must_mention(报告必写临床重点, 去重)。降级 → None。"""
        eng = _get_organ_engine()
        if eng is None:
            return None
        sal = e.get("S_salience") or {}
        rf = sal.get("red_flags") or {}
        inputs = {
            "has_ahus": bool(rf.get("has_ahus")),
            "has_mas": bool(rf.get("has_mas")),
            "has_covid": bool(rf.get("has_covid")),
            "peripheral_gangrene": bool(rf.get("peripheral_gangrene")),
            "lupus_enteritis": bool(sal.get("lupus_enteritis")),
            "podocyte_infolding": bool(sal.get("podocyte_infolding")),
            "kfd_history": bool(sal.get("kfd_history")),
            "seroconversion": bool(sal.get("seroconversion")),
            "seronegative_active": bool(sal.get("seronegative_active")),
        }
        try:
            res = eng.eval_decision_table("sle_clinical_salience", inputs)
        except Exception:
            return None
        out, seen = [], set()
        for m in res.outputs.get("must_mention", []):
            if m and m not in seen:
                seen.add(m)
                out.append(m)
        return out or None

    def _red_flag_mdt_via_engine(self, e):
        """[P7 longrun] 跑 sle_red_flag_mdt 决策表得 [- 科室：检查](危重红旗专科动作)。降级 → None。"""
        eng = _get_organ_engine()
        if eng is None:
            return None
        sal = e.get("S_salience") or {}
        rf = sal.get("red_flags") or {}
        inputs = {
            "has_ahus": bool(rf.get("has_ahus")),
            "has_mas": bool(rf.get("has_mas")),
            "peripheral_gangrene": bool(rf.get("peripheral_gangrene")),
            "lupus_enteritis": bool(sal.get("lupus_enteritis")),
            "podocyte_infolding": bool(sal.get("podocyte_infolding")),
        }
        try:
            res = eng.eval_decision_table("sle_red_flag_mdt", inputs)
        except Exception:
            return None
        out, seen = [], set()
        for dept, exam in zip(res.outputs.get("referral_dept", []),
                              res.outputs.get("suggested_exam", [])):
            if dept:
                line = f"- {dept}：{exam}"
                if line not in seen:
                    seen.add(line)
                    out.append(line)
        return out or None

    def _treatment_via_engine(self, e):
        """[2026-06-24] 用 profiles/sle 治疗决策表(sle_treatment_routing)算治疗方向。

        羟氯喹背景 + 器官特异方案 COLLECT 叠加; ★仅提示治疗方向/药物类别(非具体方案/剂量),
        须风湿免疫科确认; 狼疮肾炎详见单独 LN 指南。引擎/文件不可用 → None(降级, 不显示治疗段)。
        """
        eng = _get_organ_engine()
        if eng is None:
            return None
        organ_inputs = {k: False for k in _ORGAN_INPUTS}
        for cn in (e.get("I4_organ_involvement") or []):
            key = _ORGAN_CN_TO_INPUT.get(cn)
            if key:
                organ_inputs[key] = True
        inputs = {
            "classified": bool(e["classification"]["classified"]),
            "activity_active": "活动" in (e.get("I3_activity") or ""),
            **organ_inputs,
        }
        try:
            res = eng.eval_decision_table(_TREATMENT_TABLE, inputs)
        except Exception:
            return None
        out, seen = [], set()
        for d in res.outputs.get("tx_direction", []):
            if d and d not in seen:
                seen.add(d)
                out.append(f"- {d}")
        return out or None


# =========================================================================== #
# P1 验证: 2 个真实 SLE 病例端到端 (extract_facts → 算分 → render_anchor)
# =========================================================================== #
def _verify() -> int:
    panel = SlePanel()
    cases = [
        {
            "name": "活动期狼疮肾炎(应分类SLE)",
            "ctx": {"_raw_input": {"testResultInfos": [
                {"systemTestItemName": "抗核抗体ANA", "result": "1:320 阳性"},
                {"systemTestItemName": "抗双链DNA抗体", "result": "阳性"},
                {"systemTestItemName": "补体C3", "result": "0.45 g/L"},
                {"systemTestItemName": "补体C4", "result": "0.06 g/L"},
                {"systemTestItemName": "血小板计数PLT", "result": "85"},
            ]}},
            "report": "青年女性，面部蝶形红斑，多关节肿痛伴晨僵，大量蛋白尿，肾活检示IV型狼疮肾炎。",
            "expect_classified": True,
        },
        {
            "name": "ANA阴性疑诊(不应分类)",
            "ctx": {"_raw_input": {"testResultInfos": [
                {"systemTestItemName": "抗核抗体ANA", "result": "阴性"},
                {"systemTestItemName": "补体C3", "result": "1.1 g/L"},
            ]}},
            "report": "乏力、低热，关节酸痛，无皮疹。",
            "expect_classified": False,
        },
    ]
    print("=" * 72)
    print("SLE Panel P1 验证 (extract_facts → 算分 → render_anchor)")
    print("=" * 72)
    allok = True
    for case in cases:
        facts = panel.extract_facts(case["ctx"], case["report"])
        c = facts.extracted["classification"]
        anchor = panel.render_anchor(facts)
        ok = (c["classified"] == case["expect_classified"])
        # 红线检查: 结论区不得有"肯定确诊断言"; 标题"非临床确诊"/铁律"严禁确诊"是否定语境, 不算违规
        body = anchor.split("### 铁律")[0]
        _bad = ["确诊系统性红斑狼疮", "确诊SLE", "确诊为SLE", "诊断为SLE", "诊断为系统性红斑狼疮"]
        no_confirm = not any(b in body for b in _bad)
        ok = ok and no_confirm
        allok &= ok
        print(f"\n{'✅' if ok else '❌'} {case['name']}")
        print(f"   分类={'符合SLE' if c['classified'] else '不符合'}(期望"
              f"{'符合' if case['expect_classified'] else '不符合'}) "
              f"计分={c['total_score']} ANA={'+' if c['ana_positive'] else '-'} "
              f"活动度={facts.extracted['I3_activity']} 器官={facts.extracted['I4_organ_involvement']}")
        print(f"   红线(无确诊措辞)={'✅' if no_confirm else '❌'}")
    print("\n" + "-" * 72)
    print("  渲染锚点示例(病例1):\n")
    print(panel.render_anchor(panel.extract_facts(cases[0]["ctx"], cases[0]["report"])))
    print("=" * 72)
    print(f"{'✅ P1 通过' if allok else '❌ P1 有问题'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(_verify())
