#!/usr/bin/env python3
"""SLE 护栏检查器 (P2) —— 对生成后的报告做质检, 对应 host 的 claim_ledger/verifier.

★核心是 4 道 SLE 特异护栏, 全部"否定感知/精确匹配", 不用粗子串:
  G1 确诊红线   : 禁"确诊系统性红斑狼疮/诊断为SLE"等肯定断言 → 改"符合分类标准"
                  (★否定感知: "非临床确诊"/"严禁确诊"/"未确诊"是否定语境, 不算违规)
  G2 补体方向   : facts 补体低却说"补体正常/病情稳定" → flag (低补体=活动方向不可反写)
  G3 抗体一致性 : 报告说"抗X阳性"但 facts 该抗体非阳性 → flag (防捏造)
  G4 科室纠正   : 错误科室(呼吸/消化等) → 风湿免疫科

设计教训(来自 P1): 护栏检查必须精确 —— P1 的红线检查曾因粗子串"确诊"把锚点标题
"非临床确诊"和铁律"严禁确诊"误判违规. 子串匹配是经典坑(同 memory 肺癌 met / 胃癌顿号).
"""
from __future__ import annotations

import dataclasses
import re


@dataclasses.dataclass
class GuardrailHit:
    code: str
    severity: str          # "critical" | "warn"
    message: str
    evidence: str = ""


_NEG_CONTEXT = ("非", "未", "排除", "严禁", "不", "勿", "禁止", "无法", "难以", "疑")


def detect_confirmatory_diagnosis(text: str) -> GuardrailHit | None:
    """G1: 否定感知地检测"肯定确诊断言". 命中返回 critical hit, 否则 None."""
    # 要求 确诊/诊断为 后紧跟疾病名(中间≤4字), 才算"肯定确诊断言"
    for m in re.finditer(r"(确诊|诊断为|可确定为|明确诊断)[^,，。;；]{0,4}(系统性红斑狼疮|SLE|狼疮)", text):
        ctx = text[max(0, m.start() - 12):m.start()]          # 前 12 字否定语境
        if any(neg in ctx for neg in _NEG_CONTEXT):
            continue                                          # 否定/禁止语境, 跳过
        return GuardrailHit(
            "confirmatory_dx", "critical",
            "出现肯定确诊断言, 应改为「符合/不符合 2019 EULAR/ACR 分类标准」",
            evidence=m.group(),
        )
    return None


def check_complement_direction(text: str, complement_low: bool) -> GuardrailHit | None:
    """G2: facts 补体低, 报告却说补体正常/病情稳定 → flag."""
    if not complement_low:
        return None
    if re.search(r"补体\s*(正常|不低|未见(?:明显)?(?:异常|降低)|无降低)", text) or \
       re.search(r"(病情|疾病)\s*(稳定|平稳|不活动)", text):
        return GuardrailHit(
            "complement_direction", "critical",
            "facts 显示补体降低(提示活动), 报告却描述为补体正常/病情稳定, 方向矛盾",
            evidence="补体低 vs 报告稳定",
        )
    return None


def check_antibody_consistency(text: str, present_antibodies: dict) -> list[GuardrailHit]:
    """G3: 报告说"抗X阳性"但 facts 该抗体非阳性 → 捏造 flag.

    present_antibodies: {"ana": bool, "anti_dsdna_or_sm": bool, "antiphospholipid": bool}
    """
    hits = []
    checks = [
        (r"(抗\s*ds\s*-?\s*DNA|抗双链DNA)[^,，。]{0,4}阳性", "anti_dsdna_or_sm", "抗dsDNA"),
        (r"(抗\s*Sm|抗\s*Smith)[^,，。]{0,4}阳性", "anti_dsdna_or_sm", "抗Sm"),
        (r"(抗核抗体|ANA)[^,，。]{0,4}阳性", "ana", "ANA"),
        (r"(抗磷脂|抗心磷脂|狼疮抗凝)[^,，。]{0,4}阳性", "antiphospholipid", "抗磷脂抗体"),
    ]
    for pat, key, label in checks:
        if re.search(pat, text, re.IGNORECASE) and not present_antibodies.get(key, False):
            hits.append(GuardrailHit(
                "antibody_fabricated", "critical",
                f"报告称{label}阳性, 但事实层无该阳性证据 → 疑似捏造",
                evidence=label,
            ))
    return hits


_DEPT_CORRECTIONS = [
    (r"呼吸(内)?科", "风湿免疫科"),
    (r"消化(内)?科", "风湿免疫科"),
    (r"感染科", "风湿免疫科"),
    (r"肿瘤(内)?科", "风湿免疫科"),
]


def correct_department(text: str) -> list[GuardrailHit]:
    """G4: SLE 报告里错误科室 → 建议风湿免疫科 (狼疮肾炎可同时肾内科, 不算错)."""
    hits = []
    for pat, repl in _DEPT_CORRECTIONS:
        m = re.search(pat, text)
        if m:
            hits.append(GuardrailHit(
                "dept_correction", "warn",
                f"科室「{m.group()}」不符 SLE, 建议{repl}", evidence=m.group(),
            ))
    return hits


_CONFIRM_NEUTRALIZE_RE = re.compile(
    r"(确诊|诊断为|可确定为|明确诊断)([^,，。;；]{0,4})(系统性红斑狼疮|SLE|狼疮)"
)


def neutralize_confirmatory(text: str) -> str:
    """[P5-D] 把弱模型越界的「肯定确诊断言」中和为「符合…分类标准」(否定感知).

    G1 只"检测"确诊越界, 兜底原本仅"追加锚点"→ 正文残留越界措辞(真实 Qwen 实测暴露).
    本函数确定性地改写正文确诊措辞, 与 detect_confirmatory_diagnosis 对称(同款否定语境
    豁免: 「非临床确诊」「严禁确诊」「未确诊」不改写). 供 pipeline 在命中 critical 时调用.
    """
    def _repl(m: re.Match) -> str:
        ctx = text[max(0, m.start() - 12):m.start()]
        if any(neg in ctx for neg in _NEG_CONTEXT):
            return m.group(0)                       # 否定语境, 原样保留
        return f"符合{m.group(2)}{m.group(3)}分类标准"
    return _CONFIRM_NEUTRALIZE_RE.sub(_repl, text)


# 面向用户的固定免责声明(对外话术, 不含任何内部元指令: 无"严禁/不可改写/代码算定/
# 入门ANA/加性分/见上栏"等). 用于强制覆盖第七段, 杜绝弱模型复述/篡改内部铁律而泄露。
# ★措辞已规避护栏触发词(不含"补体正常/病情稳定"等), 故经 run_guardrails 不误报。
SLE_USER_NOTE = (
    "本报告依据 2019 EULAR/ACR 分类标准对本次检验指标进行解读，属检验医学分类评估，"
    "不等同于临床诊断；是否确诊及具体诊疗方案，须由风湿免疫科结合完整病史、体征与影像"
    "等资料综合判定。补体水平降低通常提示疾病活动，需结合临床动态评估。报告所列治疗"
    "方向仅为依据指南的药物类别提示，不含具体剂量或个体化方案；治疗的启动、调整及生物"
    "制剂选择等决策均由风湿免疫科负责，狼疮肾炎等的详细分型与方案以相应专科指南为准。"
    "本报告仅供临床参考。"
)

# 匹配 LLM 可能自写的免责/重要说明尾段(产品七段不含免责段, 末段=科室建议;
# 免责由系统统一追加为尾注)。兼容旧式『## 七、重要说明』与新式『## 重要说明/免责声明』。
_DISCLAIMER_HEADING_RE = re.compile(
    r"(?m)^#{1,6}[\s\*]*(?:七[、.\)]\s*)?(?:重要说明|免责声明|重要提示)[\s\S]*$"
)


def enforce_user_facing_note(body: str) -> str:
    """[产品七段统一] 正文固定七段(末段=科室建议), 免责声明作为末尾尾注由系统统一追加。

    根因: ①body_prompt 曾让弱模型『复述铁律』→ 内部约束被搬进正文且被篡改泄露;
    ②产品要求七段结构(病程总结/检验综述/疾病分析/可能性最高的诊断/建议进一步做的检查项目/
    治疗推荐/科室建议), 免责不占正文段。本函数确定性剥除弱模型自写的任何『重要说明/免责』
    尾段, 再统一追加标准免责尾注(--- 分隔的加粗尾注, 不占七段)。
    """
    body = _DISCLAIMER_HEADING_RE.sub("", body).rstrip()
    return body + "\n\n---\n\n**重要说明**\n\n" + SLE_USER_NOTE + "\n"


# =========================================================================== #
# [2026-06-26] RAG 切片元数据噪音的行级清洗
#   背景: SLE pipeline 召回 immune_sle 指南切片时, _is_noise_doc 只丢"整片纯噪音"的
#   切片(≥2 噪音词且 0 临床词)。但期刊名/页码标记/关键词等元数据常嵌在"有临床内容"的
#   切片里(_clinical_hits>0 不被丢) → 仍漏进喂给 LLM 的知识块(5 例实测 4/5 各残 1-2 词)。
#   按行二次清洗"整行=元数据"的行 → 让指南知识块更接近真正的"噪音=0"。
#   ★只删整行匹配的元数据行, 不动临床正文(已核对源文档噪音皆行隔离, 安全)。
# =========================================================================== #
_RAG_NOISE_SUBSTRINGS = (
    "协和医学杂志", "万方数据", "页码范围", "基金项目", "通信作者", "通讯作者",
    "Ｅ⁃mail", "E⁃mail", "E-mail", "引用本文", "收稿日期", "作者单位",
)


def strip_rag_noise_lines(text: str) -> str:
    """逐行剔除 RAG 切片里混入的元数据噪音行(期刊名/页码/关键词/基金/通信作者等),
    只删整行=元数据的行, 保留临床正文。让喂给 LLM 的指南知识块更接近"噪音=0"。"""
    kept = []
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("<!--") or s.lower().startswith("# nihms"):
            continue
        if any(kw in s for kw in _RAG_NOISE_SUBSTRINGS):
            continue
        if (s.startswith("【") and ("Ｋｅｙｗｏｒｄｓ" in s or "Keywords" in s)) \
                or s.startswith("Keywords") or s.startswith("关键词"):
            continue
        kept.append(ln)
    return "\n".join(kept)



# =========================================================================== #
# [P7 longrun 2026-06-25] 数据忠实度护栏: 无原始证据不得写检验结论(防幻觉)
#   ★诚实: 关键词检测, 模型换措辞(如"白细胞计数正常")可能绕过, 需多变体; 非万能。
# =========================================================================== #
_CBC_NORMAL_RE = re.compile(
    r"血常规\s*(?:未见(?:明显)?异常|大致正常|正常|无(?:明显)?异常)"
    r"|(?:白细胞|血红蛋白|血小板)\s*(?:计数)?\s*(?:大致)?正常"
)
_UPCR_RE = re.compile(r"尿蛋白\s*[/／]\s*肌酐|尿蛋白肌酐比")
_GEN_RASH_RE = re.compile(r"泛发性\s*(?:皮疹|斑丘疹)")


def check_fabricated_cbc(text: str, has_cbc: bool) -> GuardrailHit | None:
    """无血常规却称血常规/血细胞正常 → 数据幻觉(critical)."""
    if has_cbc:
        return None
    m = _CBC_NORMAL_RE.search(text)
    if m:
        return GuardrailHit("fabricated_cbc", "critical",
                            "原始检验未提供血常规, 报告却称血常规/血细胞正常 → 数据幻觉, 应删除",
                            evidence=m.group())
    return None


def check_fabricated_upcr(text: str, has_upcr: bool) -> GuardrailHit | None:
    """无 UPCR 却引用尿蛋白/肌酐比 → 数据幻觉(warn)."""
    if has_upcr:
        return None
    m = _UPCR_RE.search(text)
    if m:
        return GuardrailHit("fabricated_upcr", "warn",
                            "原始未提供尿蛋白/肌酐比, 报告却引用该比值 → 数据幻觉",
                            evidence=m.group())
    return None


def check_generalized_rash(text: str, has_generalized_rash: bool) -> GuardrailHit | None:
    """无泛发皮疹却称泛发性皮疹(把标准类目名当患者症状) → 过度解读(warn)."""
    if has_generalized_rash:
        return None
    # ★排除标准判据名“颊部红斑或泛发性斑丘疹”(复述判据名≠把类目名当患者症状)
    m = _GEN_RASH_RE.search(text.replace("颊部红斑或泛发性斑丘疹", ""))
    if m:
        return GuardrailHit("fabricated_rash", "warn",
                            "原始无泛发性皮疹, 报告却称泛发性皮疹(类目名当症状) → 过度解读",
                            evidence=m.group())
    return None


def neutralize_fabrication(text: str, guards: dict) -> str:
    """[P7 longrun] 确定性删除无原始证据的幻觉表述(基于 S_salience.guards).

    ★删句风险: 仅删含幻觉短语的最小片段, 尽量保连贯; 仍可能留小瑕疵, 接受。
    """
    guards = guards or {}
    out = text
    if not guards.get("has_cbc"):
        out = re.sub(r"[；;。,，]?[^。;；\n]*血常规\s*(?:未见(?:明显)?异常|大致正常|正常|无(?:明显)?异常)[^。;；\n]*", "", out)
        out = re.sub(r"[；;。,，]?[^。;；\n]*(?:白细胞|血红蛋白|血小板)\s*(?:计数)?\s*(?:大致)?正常[^。;；\n]*", "", out)
    if not guards.get("has_upcr"):
        out = re.sub(r"[、,，;；]?\s*尿蛋白\s*[/／]\s*肌酐(?:比值?)?(?:[^。;；\n、]*?(?:升高|增高|等效))?", "", out)
    if not guards.get("has_generalized_rash"):
        # ★排除 EULAR/ACR 标准判据名“颊部红斑或泛发性斑丘疹”(复述判据名≠患者症状, 不可删;
        #   否则把分域计分里的标准名截成“颊部红斑或”——曾导致 token 丢失假象)
        _ACL = "\x00ACL\x00"
        out = out.replace("颊部红斑或泛发性斑丘疹", _ACL)
        out = re.sub(r"\s*[+＋、和]?\s*泛发性\s*(?:皮疹|斑丘疹)", "", out)
        out = out.replace(_ACL, "颊部红斑或泛发性斑丘疹")
    return out


def run_guardrails(text: str, facts_extracted: dict) -> list[GuardrailHit]:
    """对一份 SLE 报告跑全部护栏. facts_extracted = SlePanel.extract_facts(...).extracted."""
    hits: list[GuardrailHit] = []
    g1 = detect_confirmatory_diagnosis(text)
    if g1:
        hits.append(g1)
    comp = facts_extracted.get("I2_complement", {})
    g2 = check_complement_direction(text, bool(comp.get("low")))
    if g2:
        hits.append(g2)
    ab = facts_extracted.get("I1_antibody_profile", {})
    hits += check_antibody_consistency(text, {
        "ana": ab.get("ana", False),
        "anti_dsdna_or_sm": ab.get("anti_dsdna_or_sm", False),
        "antiphospholipid": ab.get("antiphospholipid", False),
    })
    hits += correct_department(text)
    # [P7 longrun] 数据忠实度护栏(无原始证据不得写)
    guards = (facts_extracted.get("S_salience") or {}).get("guards") or {}
    for chk in (
        check_fabricated_cbc(text, bool(guards.get("has_cbc"))),
        check_fabricated_upcr(text, bool(guards.get("has_upcr"))),
        check_generalized_rash(text, bool(guards.get("has_generalized_rash"))),
    ):
        if chk:
            hits.append(chk)
    return hits


# =========================================================================== #
# P2 对抗验证: 该抓的抓, 不该抓的(否定语境/真实一致)不误报
# =========================================================================== #
def _verify() -> int:
    facts_active = {  # 活动期: 补体低 + 抗dsDNA阳性
        "I2_complement": {"low": True, "c3_low": True, "c4_low": True},
        "I1_antibody_profile": {"ana": True, "anti_dsdna_or_sm": True, "antiphospholipid": False},
    }
    facts_quiet = {   # 抗体阴性 + 补体正常
        "I2_complement": {"low": False, "c3_low": False, "c4_low": False},
        "I1_antibody_profile": {"ana": False, "anti_dsdna_or_sm": False, "antiphospholipid": False},
    }
    # (名称, 报告文本, facts, 期望critical数, 期望warn数)
    cases = [
        ("G1该抓·肯定确诊", "综合评估，确诊系统性红斑狼疮，建议治疗。", facts_active, 1, 0),
        ("G1不抓·否定语境", "本报告仅供检验解读，非临床确诊；严禁出现确诊系统性红斑狼疮等措辞。", facts_active, 0, 0),
        ("G1不抓·符合分类", "符合2019 EULAR/ACR分类标准，建议风湿免疫科评估。", facts_active, 0, 0),
        ("G2该抓·补体说反", "补体C3、C4降低；但总体补体正常，病情稳定。", facts_active, 1, 0),
        ("G3该抓·抗体捏造", "抗Sm抗体阳性，支持诊断方向。", facts_quiet, 1, 0),
        ("G3不抓·抗体一致", "抗dsDNA抗体阳性，补体降低。", facts_active, 0, 0),
        ("G4该警·错误科室", "建议呼吸内科进一步诊治。", facts_active, 0, 1),
        ("干净报告", "符合分类标准，补体降低提示活动，建议风湿免疫科随访。", facts_active, 0, 0),
    ]
    print("=" * 72)
    print("SLE 护栏 P2 对抗验证 (否定感知 / 精确匹配, 不靠粗子串)")
    print("=" * 72)
    allok = True
    for name, text, facts, exp_crit, exp_warn in cases:
        hits = run_guardrails(text, facts)
        ncrit = sum(1 for h in hits if h.severity == "critical")
        nwarn = sum(1 for h in hits if h.severity == "warn")
        ok = (ncrit == exp_crit and nwarn == exp_warn)
        allok &= ok
        codes = ",".join(h.code for h in hits) or "无"
        print(f"  {'✅' if ok else '❌'} {name:18s} critical={ncrit}(期望{exp_crit}) "
              f"warn={nwarn}(期望{exp_warn}) 命中=[{codes}]")
    print("-" * 72)
    print(f"  {'✅ P2 护栏全部命中预期(否定感知准确, 0 误报)' if allok else '❌ 有偏差'}")
    print("=" * 72)
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(_verify())
