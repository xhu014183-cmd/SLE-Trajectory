from __future__ import annotations

import re
from typing import Any

from .sle_state_engine import evaluate_case
from .sle_text_assertion import contains_affirmed_any

try:
    from .sle_model_inference import apply_renal_model_overlay
except Exception:  # pragma: no cover - keeps deterministic adapter importable without ML deps
    apply_renal_model_overlay = None

try:
    from .sle_rag_adapter import apply_guideline_rag_overlay
except Exception:  # pragma: no cover - keeps adapter usable without RAG deps/models
    apply_guideline_rag_overlay = None


DATE_KEYS = (
    "reportDate",
    "resultDate",
    "testDate",
    "samplingDate",
    "sampleDate",
    "specimenDate",
    "checkDate",
    "date",
    "time",
    "createdAt",
)

VALUE_KEYS = ("result", "resultValue", "value", "testResult", "qualitativeResult")
UNIT_KEYS = ("unit", "resultUnit", "referenceUnit")
NAME_KEYS = ("systemTestItemName", "testItemName", "itemName", "name", "display", "component")


def evaluate_from_host_facts(
    extracted: dict[str, Any] | None,
    firewall_ctx: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build a trajectory state from host SLE facts plus raw longitudinal labs.

    This is the stable integration API for the SLE panel. It never asks the LLM
    to infer state; it converts existing panel facts into the same case JSON
    consumed by the deterministic trajectory engine.
    """
    case = build_case_from_host_facts(extracted or {}, firewall_ctx or {})
    state = evaluate_case(case)
    if apply_renal_model_overlay is not None:
        state = apply_renal_model_overlay(state, case, firewall_ctx or {})
    if apply_guideline_rag_overlay is not None:
        state = apply_guideline_rag_overlay(state, extracted or {}, firewall_ctx or {})
    adapter_missing = case.get("_adapter_missing_evidence") or []
    if adapter_missing:
        existing = state.setdefault("missing_evidence", [])
        for item in adapter_missing:
            if item not in existing:
                existing.append(item)
    return state


def build_case_from_host_facts(
    extracted: dict[str, Any],
    firewall_ctx: dict[str, Any],
) -> dict[str, Any]:
    raw_input = (firewall_ctx or {}).get("_raw_input") or {}
    test_results = raw_input.get("testResultInfos") or []
    if not isinstance(test_results, list):
        test_results = []

    clinical_text = _clinical_text(raw_input, firewall_ctx)
    labs, adapter_missing = _labs_from_test_results(test_results)

    organs = extracted.get("I4_organ_involvement") or []
    criteria = set((extracted.get("classification") or {}).get("matched_criteria") or [])
    complement = extracted.get("I2_complement") or {}
    antibody = extracted.get("I1_antibody_profile") or {}
    salience = extracted.get("S_salience") or {}
    red_flags = salience.get("red_flags") or {}

    known_conditions = ["systemic lupus erythematosus"]
    if _has_renal_context(organs, criteria, clinical_text):
        known_conditions.append("lupus nephritis evidence from host renal involvement")

    symptoms = {
        "fever": _contains_affirmed_any(clinical_text, ("发热", "高热", "fever", "febrile")),
        "rash_active": _has_organ(organs, "皮肤") or "mucocutaneous" in criteria or _contains_affirmed_any(clinical_text, ("皮疹", "蝶形红斑", "面部红斑", "颊部红斑", "急性皮肤狼疮", "rash")),
        "arthritis_active": _has_organ(organs, "关节") or "joint_involvement" in criteria or _contains_affirmed_any(clinical_text, ("关节", "arthritis", "arthralgia")),
        "serositis_active": _has_organ(organs, "浆膜") or "serosal_effusion" in criteria or _contains_affirmed_any(clinical_text, ("胸腔积液", "心包积液", "浆膜", "serositis")),
        "neurologic_signal": _has_organ(organs, "神经") or bool(red_flags.get("neuropsychiatric")) or _contains_affirmed_any(clinical_text, ("癫痫", "精神病", "谵妄", "seizure")),
        "pulmonary_hemorrhage_signal": _contains_affirmed_any(clinical_text, ("肺出血", "弥漫性肺泡出血", "pulmonary hemorrhage")),
    }

    infection_evidence = {
        "culture_positive": _culture_positive(test_results, clinical_text),
        "pyuria": _contains_affirmed_any(clinical_text, ("脓尿", "pyuria")),
        "localizing_infection": _contains_affirmed_any(clinical_text, ("肺炎", "尿路感染", "感染灶", "pneumonia", "urinary tract infection", "localizing infection")),
    }

    urine_sediment = {
        "active": _contains_affirmed_any(clinical_text, ("活动性尿沉渣", "红细胞管型", "细胞管型", "血尿", "active urine sediment", "rbc cast"))
    }

    if complement.get("low") and not labs.get("C3") and not labs.get("C4"):
        adapter_missing.append("complement is low in host facts but no numeric C3/C4 series is available")
    if antibody.get("anti_dsdna_or_sm") and not labs.get("anti_dsDNA"):
        adapter_missing.append("anti-dsDNA/Sm is positive in host facts but no numeric anti-dsDNA series is available")
    if len(test_results) <= 1:
        adapter_missing.append("only one or zero lab rows were available from host raw input")

    return {
        "patient_id": str((firewall_ctx or {}).get("patient_id") or "host_case"),
        "known_conditions": known_conditions,
        "symptoms": symptoms,
        "infection_evidence": infection_evidence,
        "urine_sediment": urine_sediment,
        "labs": labs,
        "_adapter_missing_evidence": _dedupe(adapter_missing),
    }


def _labs_from_test_results(test_results: list[dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    labs: dict[str, list[dict[str, Any]]] = {}
    missing: list[str] = []
    for idx, item in enumerate(test_results):
        if not isinstance(item, dict):
            continue
        marker = _canonical_lab_name(_item_text(item, NAME_KEYS))
        if marker is None:
            continue
        value = _numeric(_item_text(item, VALUE_KEYS))
        if value is None:
            missing.append(f"{marker} has no numeric value")
            continue
        labs.setdefault(marker, []).append({
            "date": _item_date(item, idx),
            "value": value,
            "unit": _item_text(item, UNIT_KEYS) or _unit_from_result(_item_text(item, VALUE_KEYS)),
        })
    return labs, _dedupe(missing)


def _canonical_lab_name(name: str) -> str | None:
    text = name.lower().replace(" ", "").replace("_", "").replace("-", "")
    raw = name.lower()
    if "dsdna" in text or "双链dna" in name or "抗双链dna" in name:
        return "anti_dsDNA"
    if text in {"c3", "补体c3"} or "补体c3" in name:
        return "C3"
    if text in {"c4", "补体c4"} or "补体c4" in name:
        return "C4"
    if "upcr" in text or "尿蛋白肌酐" in name or "尿蛋白/肌酐" in name or "proteincreatinineratio" in text:
        return "UPCR"
    if "egfr" in text or "估算肾小球滤过" in name or "肾小球滤过率" in name:
        return "eGFR"
    if "creatinine" in text or "scr" == text or "肌酐" in name:
        return "creatinine"
    if text == "crp" or "c反应蛋白" in name or "c-reactive" in raw:
        return "CRP"
    if text == "pct" or "降钙素原" in name or "procalcitonin" in raw:
        return "PCT"
    if "platelet" in raw or text == "plt" or "血小板" in name:
        return "platelet"
    return None


def _clinical_text(raw_input: dict[str, Any], firewall_ctx: dict[str, Any]) -> str:
    clinical = raw_input.get("clinicalInformation") or {}
    parts = [
        raw_input.get("reportText"),
        clinical.get("symptoms"),
        clinical.get("basicDiseases"),
        clinical.get("other"),
        firewall_ctx.get("reportText"),
    ]
    return "\n".join(str(part) for part in parts if part)


def _item_text(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = item.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def _item_date(item: dict[str, Any], idx: int) -> str:
    for key in DATE_KEYS:
        value = item.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return f"sequence_{idx:04d}"


def _numeric(value: Any) -> float | None:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(value or ""))
    return float(match.group()) if match else None


def _unit_from_result(value: str) -> str:
    match = re.search(r"[-+]?\d+(?:\.\d+)?\s*([A-Za-z/%^0-9.]+(?:/[A-Za-z0-9.^]+)?)", value or "")
    return match.group(1) if match else ""


def _culture_positive(test_results: list[dict[str, Any]], clinical_text: str) -> bool:
    if _contains_any(clinical_text, ("培养阳性", "culture positive")):
        return True
    for item in test_results:
        name = _item_text(item, NAME_KEYS).lower()
        result = _item_text(item, VALUE_KEYS).lower()
        if ("culture" in name or "培养" in name) and ("positive" in result or "阳性" in result or "+" in result):
            return True
    return False


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(needle.lower() in lowered for needle in needles)


def _contains_affirmed_any(text: str, needles: tuple[str, ...]) -> bool:
    return contains_affirmed_any(text, needles)


def _has_organ(organs: list[Any], needle: str) -> bool:
    return any(needle in str(organ) for organ in organs)


def _has_renal_context(organs: list[Any], criteria: set[str], clinical_text: str) -> bool:
    return (
        _has_organ(organs, "肾")
        or "proteinuria" in criteria
        or "renal_biopsy_class_ii_v" in criteria
        or _contains_affirmed_any(clinical_text, ("狼疮肾炎", "蛋白尿", "lupus nephritis", "proteinuria"))
    )


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out
