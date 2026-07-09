from __future__ import annotations

from typing import Any


GSE65391_PEDIATRIC_POPULATION = {
    "age_group": "pediatric",
    "cohort": "GSE65391 pediatric SLE gene-expression cohort",
    "source": "gse65391",
    "transfer_warning": "Do not assume this pediatric flare-risk signal applies to adult SLE without external validation.",
}

UNKNOWN_POPULATION = {
    "age_group": "unknown",
    "cohort": "not documented",
    "source": "not documented",
    "transfer_warning": "Do not make pediatric-vs-adult claims from this source unless age provenance is available.",
}


def trajectory_from_flare_probability(
    probability: float,
    *,
    horizon_days: int = 90,
    model_version: str = "gse65391_flare_adapter_v0",
    evidence: list[dict[str, str]] | None = None,
    source_population: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Convert a general SLE flare probability into the shared T_trajectory schema."""
    p = _clip_probability(probability)
    population = dict(source_population or GSE65391_PEDIATRIC_POPULATION)
    if p >= 0.60:
        state = "non_renal_flare_likely"
        confidence = "high"
        differential_likelihood = "high"
    elif p >= 0.35:
        state = "serologic_activity"
        confidence = "moderate"
        differential_likelihood = "moderate"
    else:
        state = "remission_or_low_activity"
        confidence = "low"
        differential_likelihood = "low"

    return {
        "disease": "SLE",
        "trajectory_state": state,
        "confidence": confidence,
        "source_population": population,
        "evidence": evidence or [{
            "type": "model",
            "finding": f"predicted flare probability {p:.3f}",
            "clinical_meaning": f"model-estimated risk within {horizon_days} days",
            "value_summary": f"{p:.3f}",
        }],
        "contradicting_evidence": [],
        "missing_evidence": [
            "GSE65391 flare output is general SLE flare risk and does not directly identify renal flare",
            "GSE65391 is treated here as a pediatric SLE source; adult SLE validation is missing",
            "clinical EHR laboratory trajectories should be added before using this as a renal trajectory model",
        ],
        "infection_overlap": {
            "status": "unknown",
            "reason": ["infection evidence is not modeled by this flare-probability adapter"],
        },
        "differential": [{
            "diagnosis": "near-term SLE flare risk",
            "likelihood": differential_likelihood,
            "reason": f"flare probability is {p:.3f} within {horizon_days} days",
        }],
        "next_gate": [
            "review recent SLEDAI or physician flare assessment",
            "add longitudinal anti-dsDNA, C3/C4, UPCR, creatinine, and eGFR when available",
            "assess infection mimics before attributing worsening to SLE flare",
            "validate separately in adult SLE cohorts before adult use",
        ],
        "render_targets": [
            "病程总结与趋势分析",
            "可能性最高的诊断",
            "风险预警",
            "建议进一步检查",
        ],
        "do_not_say": [
            "do not describe GSE65391 gene-expression flare risk as validated renal flare prediction",
            "do not present pediatric GSE65391 performance as adult SLE performance",
            "do not exclude infection from this model output alone",
            "do not recommend medication dose changes directly",
        ],
        "risk_horizon_days": horizon_days,
        "risk_probabilities": {"flare": p},
        "model_version": model_version,
    }


def trajectory_from_renal_flare_probability(
    probability: float,
    *,
    horizon_days: int = 90,
    model_version: str = "renal_flare_probability_adapter_v0",
    source_population: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Convert renal-flare risk into the shared T_trajectory schema."""
    p = _clip_probability(probability)
    population = dict(source_population or UNKNOWN_POPULATION)
    if p >= 0.60:
        state = "renal_flare_suspected"
        confidence = "high"
        likelihood = "high"
    elif p >= 0.35:
        state = "serologic_activity"
        confidence = "moderate"
        likelihood = "moderate"
    else:
        state = "remission_or_low_activity"
        confidence = "low"
        likelihood = "low"

    return {
        "disease": "SLE",
        "trajectory_state": state,
        "confidence": confidence,
        "source_population": population,
        "evidence": [{
            "type": "model",
            "finding": f"predicted renal flare probability {p:.3f}",
            "clinical_meaning": f"model-estimated renal flare risk within {horizon_days} days",
            "value_summary": f"{p:.3f}",
        }],
        "contradicting_evidence": [],
        "missing_evidence": [
            "model output requires external validation before clinical use",
            "infection mimic evidence must be assessed outside this renal-risk score",
        ],
        "infection_overlap": {
            "status": "unknown",
            "reason": ["infection evidence is not fully modeled by this renal flare adapter"],
        },
        "differential": [{
            "diagnosis": "near-term renal flare or renal deterioration risk",
            "likelihood": likelihood,
            "reason": f"renal flare probability is {p:.3f} within {horizon_days} days",
        }],
        "next_gate": [
            "repeat UPCR or 24h urine protein",
            "urine sediment microscopy",
            "repeat creatinine and eGFR",
            "repeat anti-dsDNA and C3/C4",
            "assess infection mimics before attributing worsening to SLE renal activity",
        ],
        "do_not_say": [
            "do not call this a confirmed lupus nephritis flare without clinical adjudication",
            "do not exclude infection from renal flare probability alone",
            "do not recommend medication dose changes directly",
            "do not merge pediatric and adult performance claims without subgroup validation",
        ],
        "risk_horizon_days": horizon_days,
        "risk_probabilities": {"renal_flare": p},
        "model_version": model_version,
    }


def trajectory_from_static_severity(
    severity: int | float | str,
    *,
    model_version: str = "kaggle_sle_severity_static_adapter_v0",
    source_population: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Map a single-visit SLE severity label into the trajectory schema."""
    value = _parse_severity(severity)
    population = dict(source_population or UNKNOWN_POPULATION)
    if value >= 2:
        state = "severe_organ_threatening_flare"
        confidence = "moderate"
        likelihood = "moderate_to_high"
    elif value == 1:
        state = "serologic_activity"
        confidence = "moderate"
        likelihood = "moderate"
    else:
        state = "remission_or_low_activity"
        confidence = "low"
        likelihood = "low"

    return {
        "disease": "SLE",
        "trajectory_state": state,
        "confidence": confidence,
        "source_population": population,
        "evidence": [{
            "type": "static_severity",
            "finding": f"single-visit severity label {value}",
            "clinical_meaning": "static severity can support state interpretation but is not a longitudinal trend",
            "value_summary": str(value),
        }],
        "contradicting_evidence": [],
        "missing_evidence": [
            "no patient-level dates were provided",
            "no longitudinal lab trajectory was provided",
            "source age group is not documented, so pediatric and adult conclusions must not be mixed",
            "static Kaggle severity data should not be treated as real-world flare prediction",
        ],
        "infection_overlap": {
            "status": "unknown",
            "reason": ["infection evidence is incomplete in the static severity dataset"],
        },
        "differential": [{
            "diagnosis": "single-visit SLE severity category",
            "likelihood": likelihood,
            "reason": f"source severity label maps to category {value}",
        }],
        "next_gate": [
            "add patient_id and visit dates for trajectory modeling",
            "validate severity labels against SLEDAI/BILAG or clinician flare assessment",
            "recover or document age group before pediatric/adult subgroup claims",
        ],
        "render_targets": [
            "病程总结与趋势分析",
            "可能性最高的诊断",
            "风险预警",
            "建议进一步检查",
        ],
        "do_not_say": [
            "do not describe static severity labels as longitudinal trajectory prediction",
            "do not claim clinical validation from this adapter alone",
            "do not merge pediatric and adult interpretations when the source age group is unknown",
        ],
        "risk_probabilities": {},
        "model_version": model_version,
    }


def _clip_probability(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _parse_severity(value: int | float | str) -> int:
    text = str(value).strip().lower()
    if text in {"mild", "low", "inactive", "0"}:
        return 0
    if text in {"moderate", "medium", "1"}:
        return 1
    if text in {"severe", "high", "2", "3"}:
        return 2
    try:
        return int(float(text))
    except ValueError:
        return 0
