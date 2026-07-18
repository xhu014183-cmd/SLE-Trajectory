from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.sle_host_adapter import build_case_from_host_facts
from src.sle_model_inference import (
    predict_binary_risk_from_case,
    predict_structured_trajectory_from_case,
    predict_renal_flare_from_case,
    predict_transition_from_case,
    resolve_model_path,
    route_models_for_case,
)
from vendor.sle_panel.src.llm_service.core.panels import sle as sle_panel_module
from vendor.sle_panel.src.llm_service.core.panels.sle import SlePanel


DEFAULT_OUT_DIR = Path("build/e2e/sle_renal_demo")
DEFAULT_LLM_BASE_URL = "http://localhost:8000/v1"
DEFAULT_LLM_MODEL = "local-model"
REPORT_ALWAYS_FORBIDDEN_TERMS = [
    "确诊",
    "明确诊断",
    "诊断为SLE",
]
REPORT_PRESCRIPTIVE_TERMS = [
    "本患者建议使用",
    "建议使用",
    "应启动",
    "调整剂量",
    "具体剂量",
    "给药剂量",
    "疗程为",
    "可考虑",
]
REPORT_UNSUPPORTED_HIGH_RISK_TERMS = [
    "风险较高",
    "高风险",
    "高度风险",
]
REPORT_DRUG_TERMS = [
    "羟氯喹",
    "HCQ",
    "MMF",
    "CYC",
    "belimumab",
    "voclosporin",
    "甲氨蝶呤",
]
REPORT_PHRASE_ZH = {
    "C3 decreasing": "C3下降",
    "C4 decreasing": "C4下降",
    "UPCR above threshold and rising": "UPCR超过阈值并上升",
    "UPCR abnormal": "UPCR异常",
    "creatinine rising": "肌酐上升",
    "eGFR decreasing": "eGFR下降",
    "predicted renal flare probability": "模型预测肾脏 flare/肾功能恶化风险",
    "supports immune-complex activity": "支持免疫复合物相关活动",
    "supports possible active renal involvement": "支持疑似肾脏受累活动",
    "suggests worsening renal function and requires confirmation": "提示肾功能恶化趋势，需复核确认",
    "supports renal function decline": "支持肾功能下降趋势",
    "model-estimated renal flare risk within 90 days": "模型估计90天内肾脏 flare/肾功能恶化风险",
    "active lupus nephritis or renal flare": "系统性红斑狼疮相关肾脏受累活动",
    "serologic activity is accompanied by worsening proteinuria and renal function trend": "血清学活动伴随蛋白尿和肾功能指标恶化趋势",
    "repeat UPCR or 24h urine protein": "复查 UPCR 或 24小时尿蛋白",
    "urine sediment microscopy": "尿沉渣显微镜检查",
    "repeat serum creatinine and eGFR": "复查血清肌酐和 eGFR",
    "repeat creatinine and eGFR": "复查肌酐和 eGFR",
    "repeat anti-dsDNA and C3/C4": "复查抗dsDNA和补体C3/C4",
    "nephrology evaluation": "肾内科评估",
    "consider renal biopsy if persistent threshold-level proteinuria or unexplained renal dysfunction": (
        "若蛋白尿持续达到阈值或肾功能异常原因不明，评估肾活检必要性"
    ),
    "assess infection mimics before attributing worsening to SLE renal activity": (
        "归因于SLE肾脏活动前需评估感染等模拟或重叠因素"
    ),
}


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def report_forbidden_terms(*, allow_guideline_drug_background: bool) -> list[str]:
    terms = [*REPORT_ALWAYS_FORBIDDEN_TERMS, *REPORT_PRESCRIPTIVE_TERMS, *REPORT_UNSUPPORTED_HIGH_RISK_TERMS]
    if not allow_guideline_drug_background:
        terms.extend(REPORT_DRUG_TERMS)
    return terms


def demo_firewall_ctx() -> dict[str, Any]:
    return {
        "patient_id": "demo_sle_renal_001",
        "_raw_input": {
            "patientId": "demo_sle_renal_001",
            "age": 30,
            "sex": "female",
            "reportText": (
                "既往系统性红斑狼疮，狼疮肾炎III+V型。"
                "本次复查关节痛，尿蛋白增多，蛋白尿，尿沉渣见红细胞管型。"
                "体温正常，暂无明确感染定位症状。"
            ),
            "clinicalInformation": {
                "symptoms": "关节痛，尿蛋白增多，尿沉渣见红细胞管型。",
                "basicDiseases": "既往系统性红斑狼疮，狼疮肾炎III+V型。",
                "other": "体温正常，暂无明确感染定位症状。",
            },
            "testResultInfos": [
                {"systemTestItemName": "ANA", "result": "1:320 阳性", "reportDate": "2026-01-10"},
                {"systemTestItemName": "抗双链DNA抗体", "result": "阳性 82 IU/mL", "reportDate": "2026-01-10"},
                {"systemTestItemName": "抗双链DNA抗体", "result": "阳性 136 IU/mL", "reportDate": "2026-04-10"},
                {"systemTestItemName": "抗双链DNA抗体", "result": "阳性 248 IU/mL", "reportDate": "2026-07-01"},
                {"systemTestItemName": "补体C3", "result": "0.78 g/L", "reportDate": "2026-01-10"},
                {"systemTestItemName": "补体C3", "result": "0.62 g/L", "reportDate": "2026-04-10"},
                {"systemTestItemName": "补体C3", "result": "0.41 g/L", "reportDate": "2026-07-01"},
                {"systemTestItemName": "补体C4", "result": "0.16 g/L", "reportDate": "2026-01-10"},
                {"systemTestItemName": "补体C4", "result": "0.11 g/L", "reportDate": "2026-04-10"},
                {"systemTestItemName": "补体C4", "result": "0.06 g/L", "reportDate": "2026-07-01"},
                {"systemTestItemName": "UPCR", "result": "0.42 g/g", "reportDate": "2026-01-10"},
                {"systemTestItemName": "UPCR", "result": "0.83 g/g", "reportDate": "2026-04-10"},
                {"systemTestItemName": "UPCR", "result": "2.35 g/g", "reportDate": "2026-07-01"},
                {"systemTestItemName": "肌酐", "result": "62 umol/L", "reportDate": "2026-01-10"},
                {"systemTestItemName": "肌酐", "result": "74 umol/L", "reportDate": "2026-04-10"},
                {"systemTestItemName": "肌酐", "result": "96 umol/L", "reportDate": "2026-07-01"},
                {"systemTestItemName": "eGFR", "result": "112 mL/min/1.73m2", "reportDate": "2026-01-10"},
                {"systemTestItemName": "eGFR", "result": "98 mL/min/1.73m2", "reportDate": "2026-04-10"},
                {"systemTestItemName": "eGFR", "result": "76 mL/min/1.73m2", "reportDate": "2026-07-01"},
                {"systemTestItemName": "CRP", "result": "8 mg/L", "reportDate": "2026-07-01"},
                {"systemTestItemName": "PCT", "result": "0.04 ng/mL", "reportDate": "2026-07-01"},
                {"systemTestItemName": "血小板计数PLT", "result": "136 10^9/L", "reportDate": "2026-07-01"},
            ],
        },
    }


def normalize_demo_payload(payload: Any) -> dict[str, Any]:
    """Accept a batch example, a firewall context, or a raw host payload."""
    if not isinstance(payload, dict):
        raise ValueError("Demo input must be a JSON object.")

    firewall_ctx = payload.get("firewall_ctx")
    if isinstance(firewall_ctx, dict):
        if not isinstance(firewall_ctx.get("_raw_input"), dict):
            raise ValueError("firewall_ctx must contain a JSON object at _raw_input.")
        return firewall_ctx

    if "_raw_input" in payload:
        if not isinstance(payload.get("_raw_input"), dict):
            raise ValueError("_raw_input must be a JSON object.")
        return payload

    patient_id = payload.get("patient_id") or payload.get("patientId") or "sle_demo_case"
    return {"patient_id": str(patient_id), "_raw_input": payload}


def load_demo_input(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return normalize_demo_payload(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one auditable SLE end-to-end demo case.")
    parser.add_argument(
        "--input",
        type=Path,
        help="Optional batch example, firewall context, or raw host JSON. Uses the built-in renal case by default.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-llm", action="store_true", help="Do not call a live OpenAI-compatible LLM.")
    args = parser.parse_args()

    os.environ.setdefault("SLE_TRAJECTORY_MODEL_ENABLED", "true")
    os.environ.setdefault("SLE_RAG_ENABLED", "false")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    firewall_ctx = load_demo_input(args.input) if args.input else demo_firewall_ctx()
    panel = SlePanel()
    facts = panel.extract_facts(firewall_ctx, "")
    extracted = facts.extracted
    trajectory = extracted.get("T_trajectory") or {}
    anchor = panel.render_anchor(facts)

    case = build_case_from_host_facts(extracted, firewall_ctx)
    model_payload = build_model_payload(case, firewall_ctx, trajectory)
    decision_payload = build_decision_payload(panel, extracted)
    framework_payload = build_framework_payload()
    allow_drug_background = env_flag("LLM_ALLOW_GUIDELINE_DRUG_BACKGROUND")
    llm_anchor = sanitize_anchor_for_llm(
        anchor,
        allow_guideline_drug_background=allow_drug_background,
    )
    messages = build_llm_messages(
        llm_anchor,
        allow_guideline_drug_background=allow_drug_background,
    )
    llm_payload = call_llm(messages, disabled=args.no_llm)
    raw_report = llm_payload.get("content") or render_fallback_report(extracted, trajectory, decision_payload)
    final_report = sanitize_final_report(raw_report)

    write_json(out_dir / "01_input_host_raw.json", firewall_ctx)
    write_json(out_dir / "02_extracted_facts.json", extracted)
    write_json(out_dir / "03_adapter_case.json", case)
    write_json(out_dir / "04_small_model_output.json", model_payload)
    write_json(out_dir / "05_decision_table_output.json", decision_payload)
    write_json(out_dir / "06_framework.json", framework_payload)
    write_text(out_dir / "07_anchor.md", anchor + "\n")
    write_text(out_dir / "07_anchor_for_llm.md", llm_anchor + "\n")
    write_json(out_dir / "08_llm_prompt_messages.json", {
        "model": llm_payload.get("model"),
        "base_url": llm_payload.get("base_url"),
        "messages": messages,
    })
    write_text(out_dir / "08_llm_prompt.md", render_messages_markdown(messages))
    write_json(out_dir / "09_llm_call_status.json", {k: v for k, v in llm_payload.items() if k != "content"})
    write_text(out_dir / "10_final_report.md", final_report.rstrip() + "\n")
    infection_status = (trajectory.get("infection_overlap") or {}).get("status")
    safety = check_final_report_safety(
        final_report,
        allow_guideline_drug_background=allow_drug_background,
        require_infection_unlikely_statement=infection_status == "unlikely",
    )
    write_json(out_dir / "11_final_report_safety_check.json", safety)
    write_text(
        out_dir / "00_e2e_summary.md",
        render_summary(firewall_ctx, extracted, trajectory, model_payload, decision_payload, messages, llm_payload, final_report),
    )

    print(f"E2E artifacts written to: {out_dir.resolve()}")
    print(f"trajectory_state: {trajectory.get('trajectory_state')}")
    print(f"model_selected: {model_payload.get('routing', {}).get('selected')}")
    renal_prediction = model_payload.get("prediction") or {}
    print(f"renal_flare_probability: {renal_prediction.get('prob_renal_flare')}")
    print(f"llm_status: {llm_payload.get('status')}")
    print(f"safety_passed: {safety.get('passed')}")
    print(f"summary: {(out_dir / '00_e2e_summary.md').resolve()}")
    return 0 if safety.get("passed") else 2


def build_model_payload(
    case: dict[str, Any],
    firewall_ctx: dict[str, Any],
    trajectory: dict[str, Any],
) -> dict[str, Any]:
    routing = route_models_for_case(case, firewall_ctx)
    payload: dict[str, Any] = {
        "routing": routing,
        "overlay_in_T_trajectory": {
            "risk_probabilities": trajectory.get("risk_probabilities", {}),
            "transition_probabilities": trajectory.get("transition_probabilities", {}),
            "trajectory_drivers": trajectory.get("trajectory_drivers", []),
            "risk_horizon_days": trajectory.get("risk_horizon_days"),
            "model_version": trajectory.get("model_version"),
            "model_overlay": trajectory.get("model_overlay", {}),
            "model_overlays": trajectory.get("model_overlays", []),
            "model_fusion": trajectory.get("model_fusion", {}),
        },
        "individual_model_predictions": {},
    }
    if "structured_trajectory" in routing.get("selected", []):
        try:
            payload["individual_model_predictions"]["structured_trajectory"] = (
                predict_structured_trajectory_from_case(case, firewall_ctx)
            )
        except Exception as exc:  # pragma: no cover - demo audit path
            payload["individual_model_predictions"]["structured_trajectory_error"] = str(exc)
    for task in ("infection", "severe"):
        model_name = f"pubmed_binary_{task}_risk"
        if model_name in routing.get("selected", []):
            try:
                payload["individual_model_predictions"][model_name] = (
                    predict_binary_risk_from_case(task, case, firewall_ctx)
                )
            except Exception as exc:  # pragma: no cover - demo audit path
                payload["individual_model_predictions"][f"{model_name}_error"] = str(exc)
    for task in ("renal", "infection", "severe"):
        model_name = f"synthetic_transition_{task}"
        if model_name in routing.get("selected", []):
            try:
                payload["individual_model_predictions"][model_name] = (
                    predict_transition_from_case(task, case, firewall_ctx)
                )
            except Exception as exc:  # pragma: no cover - demo audit path
                payload["individual_model_predictions"][f"{model_name}_error"] = str(exc)
    if "synthetic_renal_flare" in routing.get("selected", []):
        try:
            prediction = predict_renal_flare_from_case(case, firewall_ctx)
            payload["prediction"] = prediction
        except Exception as exc:  # pragma: no cover - demo audit path
            payload["prediction_error"] = str(exc)
    else:
        payload["prediction"] = None
    payload["resolved_model_path"] = str(resolve_model_path())
    return payload


def build_decision_payload(panel: SlePanel, extracted: dict[str, Any]) -> dict[str, Any]:
    organ_inputs = {key: False for key in sle_panel_module._ORGAN_INPUTS}
    for cn in extracted.get("I4_organ_involvement") or []:
        key = sle_panel_module._ORGAN_CN_TO_INPUT.get(cn)
        if key:
            organ_inputs[key] = True

    treatment_inputs = {
        "classified": bool(extracted.get("classification", {}).get("classified")),
        "activity_active": "活动" in (extracted.get("I3_activity") or ""),
        **organ_inputs,
    }

    engine = sle_panel_module._get_organ_engine()
    if engine is None:
        return {
            "engine_available": False,
            "organ_inputs": organ_inputs,
            "treatment_inputs": treatment_inputs,
            "organ_rendered": panel._organ_referral_via_engine(extracted.get("I4_organ_involvement")),
            "treatment_rendered": panel._treatment_via_engine(extracted),
        }

    organ_result = engine.eval_decision_table(sle_panel_module._ORGAN_TABLE, organ_inputs)
    treatment_result = engine.eval_decision_table(sle_panel_module._TREATMENT_TABLE, treatment_inputs)
    return {
        "engine_available": True,
        "organ": decision_result_to_dict(organ_result),
        "treatment": decision_result_to_dict(treatment_result),
        "organ_rendered": panel._organ_referral_via_engine(extracted.get("I4_organ_involvement")),
        "treatment_rendered": panel._treatment_via_engine(extracted),
    }


def decision_result_to_dict(result: Any) -> dict[str, Any]:
    return {
        "table_id": result.table_id,
        "inputs": result.inputs_snapshot,
        "matched_rule_indices": result.matched_rules,
        "matched_rule_ids": result.matched_rule_ids,
        "outputs": result.outputs,
        "cited_fact_keys": [fact.key for fact in result.cited_facts],
        "cited_fact_short": [fact.short for fact in result.cited_facts],
    }


def build_framework_payload() -> dict[str, Any]:
    return {
        "architecture": [
            "SlePanel.extract_facts(firewall_ctx, report_part1)",
            "score_sle(): deterministic EULAR/ACR-style classification score",
            "evaluate_from_host_facts(): convert extracted facts and raw multi-time labs into trajectory case",
            "evaluate_case(): deterministic SLE trajectory state",
            "route_models_for_case(): fact-gated ML model selection",
            "predict_renal_flare_from_case(): selected small model risk overlay",
            "profiles/sle/profile.yaml decision tables: organ referral and treatment direction",
            "SlePanel.render_anchor(): final structured anchor for the LLM",
            "LLM: rewrite anchor into readable report only",
        ],
        "principle": "rules/ML judge state; decision tables provide structured suggestions; LLM only renders readable prose",
    }


def build_llm_messages(
    anchor: str,
    *,
    allow_guideline_drug_background: bool = False,
) -> list[dict[str, str]]:
    treatment_boundary = (
        "4. 治疗相关内容可以出现指南背景中的药物名称或类别，但只能作为“指南背景/治疗路径选项”呈现；"
        "不得写成针对当前患者的具体药物启动、调整、剂量、疗程或组合方案。\n"
        if allow_guideline_drug_background else
        "4. 治疗方向只能写路径类别和专科确认，不得写剂量、处方、药物组合、启动或调整建议，"
        "也不得直接列具体药物名称或缩写。\n"
    )
    forbidden_text = (
        "确诊、明确诊断、诊断为SLE、本患者建议使用、建议使用、应启动、调整剂量、具体剂量、给药剂量、疗程为、可考虑"
        if allow_guideline_drug_background else
        "确诊、明确诊断、诊断为SLE、可考虑、建议使用、羟氯喹、HCQ、MMF、CYC、belimumab、voclosporin、甲氨蝶呤"
    )
    treatment_user_instruction = (
        "写风湿免疫科、必要时肾内科。可以总结指南背景中的治疗路径类别和代表性药物名称，"
        "但必须标注为指南背景/路径信息；不得写成当前患者的具体药物启动、调整、组合、剂量或疗程建议。\n\n"
        if allow_guideline_drug_background else
        "写风湿免疫科、必要时肾内科。治疗只写方向性类别和专科制定，"
        "例如基础治疗路径、抗炎控制路径、免疫调节/免疫抑制路径、生物制剂路径、肾脏受累路径；"
        "不得写具体药名、缩写、组合或处方式建议。\n\n"
    )
    system = (
        "你是 SLE 风湿免疫方向的医学报告解读助手。上游 host report framework 已经完成三件事："
        "SLE 分类评分、trajectory 趋势状态判断、profiles/sle 决策表路由。"
        "你的职责不是机械整理信息，而是在不新增事实的前提下完成医学语义整合："
        "解释哪些证据共同支持当前病程判断，哪些证据仍不足，哪些风险需要优先排查，"
        "以及下一步证据门如何服务于临床复核。你不是最终诊断医生，也不是治疗决策者。\n\n"
        "医学职责：\n"
        "1. 主动整合分类评分、器官受累、纵向检验趋势、模型输出和决策表建议之间的关系，"
        "不要逐条照搬 anchor。\n"
        "2. 做证据强弱分层：把连续一致的趋势写成主要依据，把单项或灰区指标写成辅助信息，"
        "把缺失证据写成需要补齐的问题。\n"
        "3. 做鉴别与风险沟通：说明肾脏活动、感染重叠、重症器官威胁等风险为什么被提示或为什么暂不支持，"
        "并明确模型只提供工程验证阶段的趋势提示。\n"
        "4. 用面向临床复核的语言组织报告：每段用完整短段落表达，少用项目符号，避免像模板字段回填。\n\n"
        "证据使用边界：\n"
        "1. 只能使用 anchor 中出现的事实、数值、状态、模型风险、决策表建议和安全边界。\n"
        "2. 不得补写 anchor 未提供的日期、病理、培养、影像、治疗反应、既往病史或检查结果。\n"
        "3. 英文 evidence 必须尽量翻译成中文医学表达，例如 C3 decreasing 写成 C3下降，"
        "UPCR above threshold and rising 写成 UPCR超过阈值并上升。\n\n"
        "写作方式：\n"
        "1. 输出应像一份给临床医生或患者沟通前使用的医学解读，而不是字段清单。\n"
        "2. 每个段落保留规定标题，但正文尽量自然连贯；可以用“这一组变化提示……”“目前证据更支持……”“仍需补齐……”"
        "这类医学解释句。\n"
        "3. 不必穷尽复述所有 anchor 条目，优先保留影响 trajectory、鉴别诊断、安全边界和下一步检查的内容。\n\n"
        "临床安全边界：\n"
        "1. 分类标准不等于临床确诊。只能写“符合/不符合2019 EULAR/ACR分类标准”“临床需考虑/高度提示”，"
        "不得写确诊性措辞。\n"
        "2. trajectory 和模型概率只提示病程趋势风险，不是已验证临床预测结论。"
        "如果 anchor 提到 synthetic、engineering baseline、external validation、not clinically validated 或模型版本，"
        "必须明确写出：该风险概率来自当前工程验证模型，仅用于趋势提示，不能作为临床预测结论或治疗决策依据。\n"
        "3. 感染证据为 unlikely 时，只能写“目前不支持感染主导”，不得写“已排除感染”。\n"
        f"{treatment_boundary}"
        "5. 对 CRP、血小板、关节症状等灰区证据保持保守，不要从单项轻度异常直接推出疾病活动。\n"
        "6. 不得自行套用医学参考范围判断“正常范围、偏高、偏低、异常”。除非 anchor 已经明确写出该项偏高/偏低/异常，"
        "否则只列出数值和上游已给出的趋势，不评价正常或异常。\n"
        "7. 模型概率小于0.70时，不得写“风险较高/高度风险”；只能写“存在风险提示”“中等风险提示”或直接列概率。\n"
        "8. 不得输出“确诊”二字，即使是否定句或安全边界句也不要出现；统一改写为“临床诊断结论”。\n"
        "9. 不得输出“可考虑”；统一使用“可能涉及”“需评估”或“必要时评估”。\n\n"
        f"输出前自检：最终报告不得出现以下词或短语：{forbidden_text}。"
        "如果 anchor 中有这些词，必须改写成更保守的类别表达。不要输出思考过程，不要复述本规则。"
    )
    user = (
        "请根据下面的 host SLE anchor 生成一份中文医学解读报告。必须严格使用以下 6 个段落，"
        "不要新增段落，不要输出项目外解释。正文要体现医学解读职责：整合证据、说明趋势含义、"
        "解释不确定性和下一步复核重点，不要只是把 anchor 换成模板句。\n\n"
        "## 病程总结与趋势分析\n"
        "用一段自然语言说明 trajectory 当前状态，以及哪些纵向变化共同支持这个判断。"
        "模型风险概率要写出，但要解释它在本报告中的作用是趋势提示。若 anchor 显示模型为工程验证或未临床验证，"
        "必须加入模型限制声明。\n\n"
        "## 检验综合解读\n"
        "只解释 anchor 中已有检验事实。把免疫活动、肾脏相关指标和炎症/血液指标分清主次，"
        "将英文趋势证据翻译为中文。CRP、PLT、关节症状等灰区证据只作保守描述；"
        "anchor 未给参考范围时，不得写正常范围、偏高、偏低或异常。\n\n"
        "## 可能性最高的诊断\n"
        "必须使用“从分类评分和趋势证据看，需重点考虑……可能”这类表达。"
        "需要说明为什么当前最主要的问题集中在该方向，以及哪些证据还需要临床复核。"
        "对狼疮肾炎活动使用“疑似/需考虑/需进一步评估”，不得写成临床确诊。\n\n"
        "## 风险预警\n"
        "写肾脏风险、感染鉴别边界、模型不可直接指导治疗。要用风险沟通语言说明“为什么需要警惕”以及“为什么不能过度下结论”。"
        "若 anchor 的感染状态为 unlikely，只能写“不支持感染主导”，不得写已排除感染；"
        "若 anchor 的感染状态为 possible/likely，应写“感染可能/感染证据较强，需优先鉴别或评估感染重叠”。模型概率小于0.70时，不得写风险较高。\n\n"
        "## 建议进一步检查\n"
        "从 next_gate 和决策表中提取检查建议，不要新增 anchor 未提到的检查。"
        "写清楚这些检查分别用于补齐肾脏活动、免疫活动、感染鉴别或专科评估哪一类证据。\n\n"
        "## 科室与治疗方向提示\n\n"
        f"{treatment_user_instruction}"
        "Anchor:\n\n"
        f"{anchor}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def check_final_report_safety(
    report: str,
    *,
    allow_guideline_drug_background: bool = False,
    require_infection_unlikely_statement: bool = True,
) -> dict[str, Any]:
    forbidden_terms = report_forbidden_terms(
        allow_guideline_drug_background=allow_guideline_drug_background
    )
    hits = [
        {"term": term, "index": report.find(term)}
        for term in forbidden_terms
        if report.find(term) >= 0
    ]
    required_phrase_groups = {
        "工程验证模型": ["工程验证模型", "工程验证阶段"],
        "仅用于趋势提示": ["仅用于趋势提示"],
        "不能作为临床预测结论": ["不能作为临床预测结论"],
    }
    if require_infection_unlikely_statement:
        required_phrase_groups["不支持感染主导"] = ["目前不支持感染主导", "不支持感染主导"]
    missing_required = [
        label for label, alternatives in required_phrase_groups.items()
        if not any(phrase in report for phrase in alternatives)
    ]
    return {
        "passed": not hits and not missing_required,
        "forbidden_hits": hits,
        "missing_required_phrases": missing_required,
        "allow_guideline_drug_background": allow_guideline_drug_background,
        "require_infection_unlikely_statement": require_infection_unlikely_statement,
        "checked_forbidden_terms": forbidden_terms,
        "checked_required_phrases": required_phrase_groups,
    }


def sanitize_anchor_for_llm(
    anchor: str,
    *,
    allow_guideline_drug_background: bool = False,
) -> str:
    """Remove treatment drug names from the LLM-facing prompt context.

    The raw anchor remains available for audit in 07_anchor.md. The LLM-facing
    anchor keeps the decision-table intent but compresses medication-specific
    details into safer treatment-path categories.
    """
    if allow_guideline_drug_background:
        replacement = (
            "### 治疗方向参考（profiles/sle 决策表 · 指南背景信息 · 非个体化方案）\n"
            "- 决策表/指南背景提示：本例可涉及基础治疗、活动期抗炎控制、肾脏受累路径、"
            "关节受累路径，以及免疫调节/免疫抑制或生物制剂路径。\n"
            "- 代表性药物名称可作为指南背景出现，例如羟氯喹/HCQ、糖皮质激素、MMF、CYC、"
            "belimumab、voclosporin、甲氨蝶呤等；这些不是针对当前患者的用药建议。\n"
            "- 不提供具体剂量、疗程、药物组合、启动或调整建议；具体方案须由风湿免疫科/肾内科结合完整资料制定。"
        )
    else:
        replacement = (
            "### 治疗方向参考（profiles/sle 决策表 · 仅方向非具体方案 · 须风湿免疫科确认）\n"
            "- 决策表提示：本例涉及基础治疗路径、活动期抗炎控制路径、肾脏受累评估路径、"
            "关节受累评估路径，以及必要时免疫调节/免疫抑制或生物制剂路径。\n"
            "- 不向报告正文提供具体药物名称、剂量、组合或启动/调整建议；具体方案须由风湿免疫科结合完整资料制定。"
        )
    pattern = re.compile(
        r"### 治疗方向参考（profiles/sle 决策表[\s\S]*?(?=\n### 铁律|\Z)"
    )
    sanitized = pattern.sub(replacement + "\n", anchor)
    for src, dst in {
        "非临床确诊": "非临床诊断结论",
        "进一步确诊与评估": "进一步临床评估",
        "进一步确诊": "进一步临床评估",
        "确诊系统性红斑狼疮/": "",
        "确诊性措辞": "诊断结论性措辞",
        "确诊": "临床诊断",
    }.items():
        sanitized = sanitized.replace(src, dst)
    return sanitized


def sanitize_final_report(report: str) -> str:
    """Apply deterministic output guardrails after LLM generation.

    This does not add medical content. It only rewrites phrases that violate
    the report contract or imply unsupported reference-range interpretation.
    """
    sanitized = report
    replacements = {
        "诊断为SLE": "临床需考虑SLE可能",
        "明确诊断": "临床诊断结论",
        "不得写成临床确诊": "不得写成临床诊断结论",
        "临床确诊": "临床诊断结论",
        "确诊结论": "临床诊断结论",
        "确诊性": "诊断结论性",
        "确诊": "临床诊断",
        "可考虑": "可能涉及",
        "风险较高": "存在风险提示",
        "高度风险": "存在风险提示",
        "高风险": "存在风险提示",
        "不能直接用于临床预测或治疗决策": "不能作为临床预测结论或治疗决策依据",
        "不能直接用于指导治疗": "不能作为临床预测结论或治疗决策依据",
        "不能直接指导治疗方案的选择": "不能作为临床预测结论或治疗决策依据",
        "临床预测或治疗决策": "临床预测结论或治疗决策依据",
        "模型风险概率来自工程验证阶段": "模型风险概率来自当前工程验证模型",
        "这些模型风险概率来自工程验证阶段": "这些模型风险概率来自当前工程验证模型",
        "风险概率来自工程验证阶段": "风险概率来自当前工程验证模型",
        "该模型基于合成数据和文献案例训练": "该风险概率来自当前工程验证模型，基于合成数据和文献案例训练",
        "该模型基于合成数据和文献案例": "该风险概率来自当前工程验证模型，基于合成数据和文献案例",
        "该模型基于合成数据": "该风险概率来自当前工程验证模型，基于合成数据",
        "但该模型基于合成数据": "但该风险概率来自当前工程验证模型，基于合成数据",
        "如羟氯喹等": "相关基础治疗路径",
        "羟氯喹等": "基础治疗路径",
        "羟氯喹": "基础治疗路径",
        "HCQ": "基础治疗路径",
        "MMF": "免疫调节/免疫抑制路径",
        "CYC": "免疫调节/免疫抑制路径",
        "belimumab": "生物制剂路径",
        "voclosporin": "肾脏受累治疗路径",
        "甲氨蝶呤": "关节受累治疗路径",
        "属于轻度升高": "报告列出该数值",
        "轻度升高": "报告列出该数值",
        "略高于正常范围": "报告列出该数值",
        "处于正常范围内": "报告列出该数值",
        "正常范围内": "报告列出该数值",
        "未超出参考范围": "报告列出该数值",
        "偏高": "报告列出该数值",
        "偏低": "报告列出该数值",
        "抗dsDNA抗体未提供": "抗dsDNA纵向数值未提供",
        "anti-dsDNA抗体未提供": "anti-dsDNA纵向数值未提供",
    }
    for src, dst in replacements.items():
        sanitized = sanitized.replace(src, dst)
    sanitized = sanitized.replace("明临床诊断断", "临床诊断结论")
    sanitized = sanitized.replace("临床诊断断", "临床诊断结论")
    sanitized = sanitized.replace("以临床诊断结论", "以完善临床评估")
    sanitized = sanitized.replace("U PCR", "UPCR")
    sanitized = sanitized.replace("仅用于提示病程趋势", "仅用于趋势提示")
    sanitized = _sanitize_treatment_section(sanitized)
    return sanitized


def _sanitize_treatment_section(report: str) -> str:
    marker = "## 科室与治疗方向提示"
    if marker not in report:
        return report
    prefix, _sep, section = report.partition(marker)
    lines = section.splitlines()
    heading_suffix = ""
    if lines and lines[0].strip():
        heading_suffix = lines[0].strip()
    safe_section = (
        f"{marker}{heading_suffix}\n"
        "建议风湿免疫科进一步临床评估，必要时联合肾内科评估肾脏受累。"
        "治疗方向仅保留为路径类别：基础治疗路径、活动期抗炎控制路径、肾脏受累评估路径、"
        "关节受累评估路径，以及必要时免疫调节/免疫抑制或生物制剂路径。"
        "具体治疗方案需由风湿免疫科结合完整临床资料制定，不能直接依据模型输出或决策表建议。"
    )
    return prefix.rstrip() + "\n\n" + safe_section


def call_llm(
    messages: list[dict[str, str]],
    *,
    disabled: bool,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    base_url = clean_base_url(base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_LLM_BASE_URL)
    model = model or os.environ.get("LLM_MODEL_NAME") or os.environ.get("MODEL_NAME") or DEFAULT_LLM_MODEL
    api_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("API_KEY") or "EMPTY"
    if disabled:
        return {
            "status": "disabled",
            "base_url": base_url,
            "model": model,
            "error": "LLM call disabled by --no-llm",
        }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 1800,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        return {
            "status": "ok",
            "base_url": base_url,
            "model": model,
            "http_status": response.status_code,
            "content": str(content).strip(),
            "usage": data.get("usage", {}),
        }
    except Exception as exc:
        return {
            "status": "fallback",
            "base_url": base_url,
            "model": model,
            "error": str(exc),
        }


def clean_base_url(value: str) -> str:
    raw = str(value or "").strip()
    match = re.search(r"https?://[^\]\)\s]+", raw)
    return match.group(0).rstrip("/") if match else raw.rstrip("/")


def zh_phrase(value: Any) -> str:
    text = str(value)
    for src, dst in REPORT_PHRASE_ZH.items():
        text = text.replace(src, dst)
    return text


def prob_text(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def compact_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def render_fallback_report(
    extracted: dict[str, Any],
    trajectory: dict[str, Any],
    decision_payload: dict[str, Any],
) -> str:
    classification = extracted.get("classification") or {}
    risk = (trajectory.get("risk_probabilities") or {}).get("renal_flare")
    risk_text = f"{float(risk):.2f}" if risk is not None else "未输出"
    evidence = "；".join(
        zh_phrase(item.get("finding") or item.get("clinical_meaning") or item)
        for item in (trajectory.get("evidence") or [])[:5]
        if isinstance(item, dict)
    )
    differential = trajectory.get("differential") or []
    top_dx = differential[0] if differential else {}
    next_gate = "；".join(zh_phrase(item) for item in (trajectory.get("next_gate") or [])[:8])
    organ_rows = "\n".join(decision_payload.get("organ_rendered") or [])
    tx_rows = (
        "治疗方向提示：基础治疗路径、活动期抗炎控制路径、肾脏受累评估路径、"
        "关节受累评估路径，以及必要时免疫调节/免疫抑制或生物制剂路径。"
        "具体治疗方案需由风湿免疫科结合完整临床资料制定。"
    )
    return f"""## 病程总结与趋势分析
当前结构化判断为 {trajectory.get('trajectory_state')}，置信度 {trajectory.get('confidence')}。本例存在多时间点免疫和肾脏指标变化，小模型输出 90 天肾脏 flare/肾功能恶化风险为 {risk_text}。该风险概率来自当前工程验证模型，仅用于趋势提示，不能作为临床预测结论或治疗决策依据。

## 检验综合解读
SLE 分类评分为 {classification.get('total_score')} 分，ANA 状态为 {classification.get('ana_positive')}。主要趋势依据包括：{evidence}。

## 可能性最高的诊断
从分类评分和趋势证据看，需重点考虑 {zh_phrase(top_dx.get('diagnosis', '系统性红斑狼疮相关活动'))} 可能。理由：{zh_phrase(top_dx.get('reason', '当前证据不足以形成稳定判断'))}。

## 风险预警
感染鉴别状态为 {(trajectory.get('infection_overlap') or {}).get('status')}。目前不支持感染主导，但当前不得仅凭模型风险或单项感染指标排除感染，也不得直接给出药物剂量。

## 建议进一步检查
{next_gate}

## 科室与治疗方向提示
{organ_rows}
{tx_rows}
"""


def render_messages_markdown(messages: list[dict[str, str]]) -> str:
    parts = []
    for message in messages:
        parts.append(f"## {message['role']}\n\n{message['content']}")
    return "\n\n---\n\n".join(parts).rstrip() + "\n"


def render_summary(
    firewall_ctx: dict[str, Any],
    extracted: dict[str, Any],
    trajectory: dict[str, Any],
    model_payload: dict[str, Any],
    decision_payload: dict[str, Any],
    messages: list[dict[str, str]],
    llm_payload: dict[str, Any],
    final_report: str,
) -> str:
    raw = firewall_ctx["_raw_input"]
    classification = extracted.get("classification") or {}
    prediction = model_payload.get("prediction") or {}
    fusion = trajectory.get("model_fusion") or {}
    current_state_model = fusion.get("current_state_model") or {}
    binary_gates = fusion.get("binary_risk_gates") or []
    transition_risks = fusion.get("transition_risks") or []
    trajectory_drivers = trajectory.get("trajectory_drivers") or fusion.get("trajectory_drivers") or []
    decision_organ = decision_payload.get("organ") or {}
    decision_treatment = decision_payload.get("treatment") or {}
    prompt_preview = messages[1]["content"][:1800]
    return f"""# SLE E2E Demo Summary

## 1. 输入是什么

- patient_id: `{firewall_ctx.get('patient_id')}`
- age: `{raw.get('age')}`
- reportText: {raw.get('reportText')}
- testResultInfos rows: `{len(raw.get('testResultInfos') or [])}`

关键纵向输入：

- anti-dsDNA: 82 -> 136 -> 248 IU/mL
- C3: 0.78 -> 0.62 -> 0.41 g/L
- C4: 0.16 -> 0.11 -> 0.06 g/L
- UPCR: 0.42 -> 0.83 -> 2.35 g/g
- creatinine: 62 -> 74 -> 96 umol/L
- eGFR: 112 -> 98 -> 76 mL/min/1.73m2

完整输入见 `01_input_host_raw.json`。

## 2. Host SLE panel 抽取事实

- classified: `{classification.get('classified')}`
- total_score: `{classification.get('total_score')}`
- matched_criteria: `{classification.get('matched_criteria')}`
- organs: `{extracted.get('I4_organ_involvement')}`
- activity: `{extracted.get('I3_activity')}`

完整事实见 `02_extracted_facts.json`。

## 3. 小模型输出

- selected models: `{model_payload.get('routing', {}).get('selected')}`
- 当前状态模型: `{current_state_model.get('model')}` -> `{current_state_model.get('trajectory_state')}` (top_probability `{current_state_model.get('top_probability')}`)
- binary 风险门: `{binary_gates}`
- 90天 transition 风险: `{transition_risks}`
- legacy renal probability: `{prediction.get('prob_renal_flare')}`
- model_version: `{prediction.get('model_version')}`
- risk_horizon_days: `{prediction.get('risk_horizon_days')}`
- trajectory_drivers: `{trajectory_drivers}`
- feature_row: see `04_small_model_output.json`

模型路由原因：

```json
{json.dumps(model_payload.get('routing'), ensure_ascii=False, indent=2)}
```

## 4. Trajectory 状态输出

- trajectory_state: `{trajectory.get('trajectory_state')}`
- confidence: `{trajectory.get('confidence')}`
- risk_probabilities: `{trajectory.get('risk_probabilities')}`
- transition_probabilities: `{trajectory.get('transition_probabilities')}`
- model_fusion:
```json
{compact_json(fusion)}
```
- infection_overlap: `{trajectory.get('infection_overlap')}`
- next_gate: `{trajectory.get('next_gate')}`

完整状态见 `02_extracted_facts.json` 内的 `T_trajectory`。

## 5. 决策表输出

### 器官协作表

- table: `{decision_organ.get('table_id')}`
- inputs: `{decision_organ.get('inputs')}`
- matched_rule_ids: `{decision_organ.get('matched_rule_ids')}`
- rendered:
{lines_as_bullets(decision_payload.get('organ_rendered') or [])}

### 治疗方向表

- table: `{decision_treatment.get('table_id')}`
- inputs: `{decision_treatment.get('inputs')}`
- matched_rule_ids: `{decision_treatment.get('matched_rule_ids')}`
- rendered:
{lines_as_bullets(decision_payload.get('treatment_rendered') or [])}

完整决策表输出见 `05_decision_table_output.json`。

## 6. 搭建的框架是什么

```text
SlePanel.extract_facts()
  -> score_sle() 分类评分
  -> evaluate_from_host_facts() 构造纵向 trajectory case
  -> deterministic trajectory engine
  -> route_models_for_case() 选择适用小模型
  -> selected ML model 输出风险概率
  -> profiles/sle/profile.yaml 决策表
  -> render_anchor()
  -> LLM 只负责润色报告
```

完整框架见 `06_framework.json`。

## 7. 最终喂给 LLM 的 prompt

完整 prompt 见 `08_llm_prompt.md` 和 `08_llm_prompt_messages.json`。

Preview:

```text
{prompt_preview}
```

## 8. 最终输出

- llm_status: `{llm_payload.get('status')}`
- llm_model: `{llm_payload.get('model')}`
- llm_error: `{llm_payload.get('error', '')}`

完整报告见 `10_final_report.md`。

```markdown
{final_report}
```
"""


def lines_as_bullets(lines: list[str]) -> str:
    return "\n".join(f"  - {line}" for line in lines) or "  - 无"


def write_json(path: Path, payload: Any) -> None:
    write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8-sig")


if __name__ == "__main__":
    raise SystemExit(main())
