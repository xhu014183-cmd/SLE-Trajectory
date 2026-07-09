from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.sle_state_engine import THRESHOLDS, evaluate_case as evaluate_case_v1


STATE_LABELS = (
    "insufficient_evidence",
    "treatment_response_or_remission",
    "remission_or_low_activity",
    "serologic_activity",
    "non_renal_flare_likely",
    "renal_flare_suspected",
    "severe_organ_threatening_flare",
    "infection_mimic_or_overlap",
)


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    base = evaluate_case_v1(_v1_case(case))
    scores = _state_scores(case)
    trajectory_state = _choose_state(scores)
    confidence = _confidence(scores[trajectory_state], case)

    evidence = list(base.get("evidence", []))
    evidence.extend(_qualitative_evidence_items(case))
    evidence.extend(_pubmed_assist_evidence_items(case))

    infection_overlap = _infection_overlap(case, scores, base)
    differential = _build_differential(trajectory_state, scores, infection_overlap)
    next_gate = _build_next_gate(trajectory_state, infection_overlap)
    contradicting = list(base.get("contradicting_evidence", []))
    missing = _missing_evidence(case, base)

    if trajectory_state == "insufficient_evidence":
        contradicting.append("available PubMed text did not contain enough case-level clinical evidence for a flare/remission label")
    if trajectory_state == "treatment_response_or_remission" and _active_signal_score(scores) >= 0.50:
        contradicting.append("remission or response language coexists with active disease signals; manual review is recommended")

    return {
        "disease": "SLE",
        "trajectory_state": trajectory_state,
        "confidence": confidence,
        "state_engine": "sle_state_engine_v2",
        "state_scores": {key: round(scores[key], 3) for key in STATE_LABELS},
        "review_priority": _review_priority(trajectory_state, confidence, scores, case),
        "evidence": evidence[:18],
        "contradicting_evidence": contradicting,
        "missing_evidence": missing,
        "infection_overlap": infection_overlap,
        "differential": differential,
        "next_gate": next_gate,
        "render_targets": base.get("render_targets", []),
        "do_not_say": base.get("do_not_say", []) + [
            "do not treat PubMed topic flags as patient-level facts unless supported by case text",
            "do not convert qualitative response/remission language into current disease inactivity without timeline review",
        ],
        "model_version": "sle_state_engine_v2.0",
    }


def _v1_case(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "patient_id": case.get("patient_id", ""),
        "known_conditions": case.get("known_conditions", []),
        "symptoms": {k: bool(v) for k, v in case.get("symptoms", {}).items()},
        "infection_evidence": {k: bool(v) for k, v in case.get("infection_evidence", {}).items()},
        "urine_sediment": {"active": bool(case.get("urine_sediment", {}).get("active"))},
        "labs": case.get("labs", {}),
        "age": case.get("age"),
    }


def _state_scores(case: dict[str, Any]) -> dict[str, float]:
    q = case.get("qualitative_evidence", {})
    topics = case.get("pubmed_assist", {}).get("pubmed_topic_flags", {})
    symptoms = case.get("symptoms", {})
    infection = case.get("infection_evidence", {})
    urine = case.get("urine_sediment", {})
    renal_context = case.get("renal_context", {})
    labs = case.get("labs", {})
    outcomes = case.get("outcomes", {})

    serology = 0.0
    if q.get("anti_dsDNA_positive"):
        serology += 0.18
    if q.get("anti_dsDNA_rising"):
        serology += 0.22
    if q.get("hypocomplementemia"):
        serology += 0.20
    if q.get("complement_decreasing"):
        serology += 0.20
    if _has_numeric(labs, "anti_dsDNA"):
        serology += 0.10
    if _has_numeric(labs, "C3") or _has_numeric(labs, "C4"):
        serology += 0.10
    if _known_sle(case):
        serology += 0.10

    renal = 0.0
    if renal_context.get("known_lupus_nephritis") or topics.get("lupus_nephritis"):
        renal += 0.16
    if renal_context.get("biopsy_performed"):
        renal += 0.08
    if q.get("renal_biopsy_active_ln"):
        renal += 0.22
    if q.get("proteinuria_present"):
        renal += 0.16
    if q.get("proteinuria_worsening"):
        renal += 0.20
    if q.get("hematuria_present") or urine.get("active"):
        renal += 0.12
    if q.get("renal_function_worsening"):
        renal += 0.18
    if _proteinuria_numeric_abnormal(labs):
        renal += 0.16
    if _renal_function_numeric_abnormal(labs):
        renal += 0.14
    renal += min(0.12, serology * 0.18)

    infection_score = 0.0
    if q.get("infection_described"):
        infection_score += 0.26
    if infection.get("culture_positive"):
        infection_score += 0.28
    if infection.get("pyuria"):
        infection_score += 0.14
    if infection.get("localizing_infection"):
        infection_score += 0.18
    if topics.get("infection"):
        infection_score += 0.08
    if symptoms.get("fever"):
        infection_score += 0.08
    if _pct_elevated(labs):
        infection_score += 0.20
    if _crp_high(labs) and symptoms.get("fever"):
        infection_score += 0.12

    severe = 0.0
    if symptoms.get("neurologic_signal") or q.get("neuropsychiatric"):
        severe += 0.28
    if topics.get("neuropsychiatric"):
        severe += 0.06
    if symptoms.get("pulmonary_hemorrhage_signal"):
        severe += 0.30
    if q.get("thrombosis_aps"):
        severe += 0.18
    if topics.get("thrombosis_aps"):
        severe += 0.06
    if outcomes.get("severe_organ_involvement"):
        severe += 0.20
    if _platelet_severely_low(labs):
        severe += 0.20
    if q.get("renal_function_worsening") and (q.get("renal_transplant_or_esrd") or outcomes.get("dialysis")):
        severe += 0.16

    non_renal = 0.0
    if symptoms.get("rash_active"):
        non_renal += 0.16
    if symptoms.get("arthritis_active"):
        non_renal += 0.16
    if symptoms.get("serositis_active"):
        non_renal += 0.18
    non_renal += min(0.22, serology * 0.35)

    response = 0.0
    if q.get("treatment_response"):
        response += 0.30
    if q.get("remission_described"):
        response += 0.34
    if topics.get("treatment_response"):
        response += 0.10
    if "remission" in str(outcomes.get("followup_summary", "")).lower():
        response += 0.14

    evidence_count = _evidence_count(case)
    active = max(renal, infection_score, severe, non_renal, serology)
    insufficient = 0.0
    if evidence_count <= 1:
        insufficient += 0.42
    if not _has_any_lab(labs):
        insufficient += 0.18
    if case.get("_source", {}).get("full_text_tier") == "abstract":
        insufficient += 0.10
    if not any(q.values()):
        insufficient += 0.20
    if topics.get("case_report") is False:
        insufficient += 0.06
    insufficient = max(0.0, insufficient - min(0.34, active * 0.30) - min(0.16, response * 0.20))

    remission = 0.24
    if response >= 0.36:
        remission += 0.14
    if active < 0.30:
        remission += 0.18
    if insufficient >= 0.50:
        remission -= 0.20

    return {
        "insufficient_evidence": _clamp(insufficient),
        "treatment_response_or_remission": _clamp(response),
        "remission_or_low_activity": _clamp(remission),
        "serologic_activity": _clamp(serology),
        "non_renal_flare_likely": _clamp(non_renal),
        "renal_flare_suspected": _clamp(renal),
        "severe_organ_threatening_flare": _clamp(severe),
        "infection_mimic_or_overlap": _clamp(infection_score),
    }


def _choose_state(scores: dict[str, float]) -> str:
    infection = scores["infection_mimic_or_overlap"]
    severe = scores["severe_organ_threatening_flare"]
    renal = scores["renal_flare_suspected"]
    non_renal = scores["non_renal_flare_likely"]
    serology = scores["serologic_activity"]
    max_active = max(infection, severe, renal, non_renal, serology)

    if infection >= 0.65 and infection >= max(severe, renal, non_renal, serology) - 0.10:
        return "infection_mimic_or_overlap"
    if severe >= 0.44:
        return "severe_organ_threatening_flare"
    if renal >= 0.46:
        return "renal_flare_suspected"
    if infection >= 0.46:
        return "infection_mimic_or_overlap"
    if non_renal >= 0.42:
        return "non_renal_flare_likely"
    if scores["treatment_response_or_remission"] >= 0.46 and max_active < 0.46:
        return "treatment_response_or_remission"
    if serology >= 0.34:
        return "serologic_activity"
    if scores["insufficient_evidence"] >= 0.50:
        return "insufficient_evidence"
    return "remission_or_low_activity"


def _confidence(score: float, case: dict[str, Any]) -> str:
    evidence_count = _evidence_count(case)
    if score >= 0.74 and evidence_count >= 4:
        return "high"
    if score >= 0.44 and evidence_count >= 2:
        return "moderate"
    return "low"


def _infection_overlap(case: dict[str, Any], scores: dict[str, float], base: dict[str, Any]) -> dict[str, Any]:
    q = case.get("qualitative_evidence", {})
    infection = case.get("infection_evidence", {})
    reasons: list[str] = []
    if q.get("infection_described"):
        reasons.append("case text describes an infection or infectious diagnosis")
    if infection.get("culture_positive"):
        reasons.append("culture-positive infection evidence is present")
    if infection.get("localizing_infection") or infection.get("pyuria"):
        reasons.append("localizing infection or pyuria signal is present")
    if _pct_elevated(case.get("labs", {})):
        reasons.append("PCT is elevated")
    if scores["infection_mimic_or_overlap"] >= 0.46:
        return {"status": "likely", "reason": reasons or ["infection score is elevated"]}
    if scores["infection_mimic_or_overlap"] >= 0.28:
        return {"status": "possible", "reason": reasons or ["weak infection signal is present"]}
    if base.get("infection_overlap", {}).get("status") == "unlikely":
        return base["infection_overlap"]
    return {"status": "unknown", "reason": ["infection evidence is incomplete"]}


def _qualitative_evidence_items(case: dict[str, Any]) -> list[dict[str, str]]:
    q = case.get("qualitative_evidence", {})
    mapping = {
        "anti_dsDNA_positive": ("serology", "anti-dsDNA positive/elevated in text", "supports SLE immune activity"),
        "anti_dsDNA_rising": ("serology", "anti-dsDNA rising in text", "supports increasing SLE activity"),
        "hypocomplementemia": ("complement", "low complement in text", "supports immune-complex activity"),
        "complement_decreasing": ("complement", "complement decreasing in text", "supports increasing immune-complex activity"),
        "proteinuria_present": ("renal", "proteinuria described", "supports renal involvement"),
        "proteinuria_worsening": ("renal", "proteinuria worsening described", "supports active renal trajectory"),
        "hematuria_present": ("renal", "hematuria or RBC casts described", "supports active urine sediment"),
        "renal_biopsy_active_ln": ("renal", "renal biopsy supports active lupus nephritis", "supports renal flare classification"),
        "renal_function_worsening": ("renal", "renal function worsening described", "supports organ-threatening renal involvement"),
        "infection_described": ("infection", "infection described in case text", "supports infection mimic or overlap"),
        "treatment_response": ("outcome", "treatment response described", "supports response/remission trajectory when active signals are low"),
        "remission_described": ("outcome", "remission described", "supports response/remission trajectory when active signals are low"),
        "thrombosis_aps": ("organ", "thrombosis or APS described", "supports severe organ involvement assessment"),
        "neuropsychiatric": ("organ", "neuropsychiatric signal described", "supports severe organ involvement assessment"),
        "renal_transplant_or_esrd": ("renal", "dialysis, ESRD, or renal transplant described", "changes renal context and review priority"),
    }
    return [
        {
            "type": kind,
            "finding": finding,
            "clinical_meaning": meaning,
            "value_summary": "qualitative PubMed text flag",
        }
        for key, (kind, finding, meaning) in mapping.items()
        if q.get(key) is True
    ]


def _pubmed_assist_evidence_items(case: dict[str, Any]) -> list[dict[str, str]]:
    assist = case.get("pubmed_assist", {})
    flags = assist.get("pubmed_topic_flags", {})
    out: list[dict[str, str]] = []
    if flags.get("case_report"):
        out.append(_ev("source", "PubMed publication appears case-report-like", "supports individual-case extraction", "PubMed/local metadata"))
    if flags.get("lupus_nephritis"):
        out.append(_ev("source", "PubMed topic flags include lupus nephritis", "supports renal SLE context", "PubMed/local metadata"))
    if flags.get("treatment_response"):
        out.append(_ev("source", "PubMed topic flags include treatment response/remission language", "supports response/remission review", "PubMed/local metadata"))
    return out


def _ev(kind: str, finding: str, meaning: str, summary: str) -> dict[str, str]:
    return {
        "type": kind,
        "finding": finding,
        "clinical_meaning": meaning,
        "value_summary": summary,
    }


def _build_differential(trajectory_state: str, scores: dict[str, float], infection_overlap: dict[str, Any]) -> list[dict[str, str]]:
    ordered = sorted(
        ((label, score) for label, score in scores.items() if label != trajectory_state),
        key=lambda item: item[1],
        reverse=True,
    )
    labels = {
        "renal_flare_suspected": "active lupus nephritis or renal flare",
        "infection_mimic_or_overlap": "infection mimic or infection overlap",
        "severe_organ_threatening_flare": "severe organ-threatening SLE flare",
        "non_renal_flare_likely": "non-renal SLE flare",
        "serologic_activity": "serologically active SLE",
        "treatment_response_or_remission": "treatment response or remission phase",
        "remission_or_low_activity": "low activity or remission",
        "insufficient_evidence": "insufficient case-level evidence",
    }
    primary_reason = f"v2 score {scores[trajectory_state]:.2f}; infection overlap is {infection_overlap.get('status', 'unknown')}"
    out = [{
        "diagnosis": labels.get(trajectory_state, trajectory_state),
        "likelihood": _likelihood(scores[trajectory_state]),
        "reason": primary_reason,
    }]
    for label, score in ordered[:2]:
        if score < 0.24:
            continue
        out.append({
            "diagnosis": labels.get(label, label),
            "likelihood": _likelihood(score),
            "reason": f"secondary v2 score {score:.2f}",
        })
    return out


def _build_next_gate(trajectory_state: str, infection_overlap: dict[str, Any]) -> list[str]:
    gates: list[str] = []
    if trajectory_state == "renal_flare_suspected":
        gates.extend([
            "verify timeline of proteinuria, urine sediment, creatinine/eGFR, anti-dsDNA, and C3/C4",
            "review renal biopsy class/activity/chronicity if available",
            "separate flare onset from treatment-response follow-up text",
        ])
    elif trajectory_state == "severe_organ_threatening_flare":
        gates.extend([
            "manually review neuropsychiatric, pulmonary hemorrhage, thrombosis/APS, cytopenia, and renal failure evidence",
            "check whether severe organ signal is current presentation or historical/follow-up context",
        ])
    elif trajectory_state == "infection_mimic_or_overlap":
        gates.extend([
            "review culture, imaging, pathogen, PCT/CRP, pyuria, and antibiotic evidence",
            "avoid labeling fever or inflammatory markers as flare until infection timeline is clarified",
        ])
    elif trajectory_state == "treatment_response_or_remission":
        gates.extend([
            "confirm that remission/response occurs after treatment and is not merely literature-review language",
            "check whether active renal or severe-organ signs remain at last follow-up",
        ])
    elif trajectory_state == "insufficient_evidence":
        gates.extend([
            "prioritize full-text retrieval or manual review",
            "do not use this case for model fine-tuning without human labeling",
        ])
    else:
        gates.extend([
            "review source sentences and add missing numeric labs if present in tables",
            "confirm case-level timeline before using as supervised label",
        ])
    if infection_overlap.get("status") in {"likely", "possible", "unknown"}:
        gates.append("keep infection-overlap review as a required adjudication gate")
    return gates


def _missing_evidence(case: dict[str, Any], base: dict[str, Any]) -> list[str]:
    missing = list(base.get("missing_evidence", []))
    q = case.get("qualitative_evidence", {})
    if not q:
        missing.append("qualitative evidence flags were not provided")
    if not case.get("pubmed_assist"):
        missing.append("PubMed assist metadata was not provided")
    if case.get("_source", {}).get("full_text_tier") == "abstract":
        missing.append("abstract-only source; tables/full case timeline may be unavailable")
    return _dedupe(missing)


def _review_priority(trajectory_state: str, confidence: str, scores: dict[str, float], case: dict[str, Any]) -> str:
    if trajectory_state in {"insufficient_evidence", "severe_organ_threatening_flare", "infection_mimic_or_overlap"}:
        return "high"
    if confidence == "low":
        return "high"
    if case.get("_source", {}).get("full_text_tier") == "abstract":
        return "moderate"
    top = sorted(scores.values(), reverse=True)
    if len(top) >= 2 and top[0] - top[1] < 0.12:
        return "moderate"
    return "standard"


def _active_signal_score(scores: dict[str, float]) -> float:
    return max(
        scores["infection_mimic_or_overlap"],
        scores["severe_organ_threatening_flare"],
        scores["renal_flare_suspected"],
        scores["non_renal_flare_likely"],
        scores["serologic_activity"],
    )


def _known_sle(case: dict[str, Any]) -> bool:
    return any("lupus" in str(item).lower() for item in case.get("known_conditions", []))


def _has_any_lab(labs: dict[str, list[dict[str, Any]]]) -> bool:
    return any(bool(series) for series in labs.values())


def _has_numeric(labs: dict[str, list[dict[str, Any]]], name: str) -> bool:
    return bool(labs.get(name))


def _last_value(labs: dict[str, list[dict[str, Any]]], name: str) -> float | None:
    values = labs.get(name, [])
    if not values:
        return None
    try:
        return float(values[-1].get("value"))
    except (TypeError, ValueError):
        return None


def _proteinuria_numeric_abnormal(labs: dict[str, list[dict[str, Any]]]) -> bool:
    upcr = _last_value(labs, "UPCR")
    if upcr is not None and upcr >= THRESHOLDS["upcr_renal_threshold_g_g"]:
        return True
    protein = _last_value(labs, "urine_protein_24h")
    if protein is None:
        return False
    unit = str(labs.get("urine_protein_24h", [{}])[-1].get("unit", "")).lower()
    if "mg" in unit:
        return protein >= 500
    return protein >= 0.5


def _renal_function_numeric_abnormal(labs: dict[str, list[dict[str, Any]]]) -> bool:
    creatinine = _last_value(labs, "creatinine")
    egfr = _last_value(labs, "eGFR")
    return bool((creatinine is not None and creatinine >= 1.2) or (egfr is not None and egfr < 60))


def _pct_elevated(labs: dict[str, list[dict[str, Any]]]) -> bool:
    pct = _last_value(labs, "PCT")
    return pct is not None and pct >= THRESHOLDS["pct_infection_threshold_ng_ml"]


def _crp_high(labs: dict[str, list[dict[str, Any]]]) -> bool:
    crp = _last_value(labs, "CRP")
    return crp is not None and crp >= THRESHOLDS["crp_high_mg_l"]


def _platelet_severely_low(labs: dict[str, list[dict[str, Any]]]) -> bool:
    platelet = _last_value(labs, "platelet")
    return platelet is not None and platelet < THRESHOLDS["platelet_severe_low_10e9_l"]


def _evidence_count(case: dict[str, Any]) -> int:
    labs = case.get("labs", {})
    q = case.get("qualitative_evidence", {})
    symptoms = case.get("symptoms", {})
    infection = case.get("infection_evidence", {})
    urine = case.get("urine_sediment", {})
    renal_context = case.get("renal_context", {})
    return (
        sum(1 for series in labs.values() if series)
        + sum(1 for value in q.values() if value is True)
        + sum(1 for value in symptoms.values() if value is True)
        + sum(1 for value in infection.values() if value is True)
        + sum(1 for value in urine.values() if value is True)
        + sum(1 for value in renal_context.values() if value is True)
    )


def _likelihood(score: float) -> str:
    if score >= 0.72:
        return "high"
    if score >= 0.52:
        return "moderate_to_high"
    if score >= 0.34:
        return "moderate"
    if score >= 0.20:
        return "low_to_moderate"
    return "low"


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SLE trajectory state with PubMed/qualitative assist.")
    parser.add_argument("input", type=Path, help="Input case JSON")
    parser.add_argument("--out", type=Path, help="Optional output state JSON")
    args = parser.parse_args()

    case = json.loads(args.input.read_text(encoding="utf-8-sig"))
    state = evaluate_case(case)
    text = json.dumps(state, ensure_ascii=False, indent=2)

    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
