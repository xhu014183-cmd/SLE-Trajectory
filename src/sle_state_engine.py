from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


THRESHOLDS = {
    "anti_dsDNA_relative_rise": 0.30,
    "complement_relative_drop": 0.20,
    "upcr_renal_threshold_g_g": 0.50,
    "upcr_relative_rise": 0.50,
    "creatinine_relative_rise": 0.25,
    "egfr_relative_drop": 0.20,
    "pct_infection_threshold_ng_ml": 0.50,
    "crp_high_mg_l": 50.0,
    "platelet_severe_low_10e9_l": 50.0,
}

TREND_MARKERS = ("anti_dsDNA", "C3", "C4", "UPCR", "creatinine", "eGFR")


def _series(case: dict[str, Any], name: str) -> list[dict[str, Any]]:
    values = case.get("labs", {}).get(name, [])
    return sorted(values, key=lambda x: x.get("date", ""))


def _last(case: dict[str, Any], name: str) -> dict[str, Any] | None:
    values = _series(case, name)
    return values[-1] if values else None


def _prev_last(case: dict[str, Any], name: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    values = _series(case, name)
    if len(values) < 2:
        return None, values[-1] if values else None
    return values[-2], values[-1]


def _relative_change(prev: float | None, cur: float | None) -> float | None:
    if prev is None or cur is None or prev == 0:
        return None
    return (cur - prev) / abs(prev)


def _value(item: dict[str, Any] | None) -> float | None:
    if not item:
        return None
    raw = item.get("value")
    return float(raw) if raw is not None else None


def _unit(item: dict[str, Any] | None) -> str:
    return str(item.get("unit", "")) if item else ""


def _summary(prev: dict[str, Any] | None, cur: dict[str, Any] | None) -> str:
    if prev and cur:
        return f"{prev.get('value')} -> {cur.get('value')} {_unit(cur)}".strip()
    if cur:
        return f"{cur.get('value')} {_unit(cur)}".strip()
    return "not provided"


def _evidence(kind: str, finding: str, meaning: str, value_summary: str) -> dict[str, str]:
    return {
        "type": kind,
        "finding": finding,
        "clinical_meaning": meaning,
        "value_summary": value_summary,
    }


def _has_longitudinal_signal(case: dict[str, Any]) -> bool:
    return any(len(_series(case, marker)) >= 2 for marker in TREND_MARKERS)


def _missing_evidence(case: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    if not _has_longitudinal_signal(case):
        missing.append("no longitudinal lab trend was provided")
    for marker in TREND_MARKERS:
        if len(_series(case, marker)) == 0:
            missing.append(f"{marker} not provided")
    if "urine_sediment" not in case:
        missing.append("urine sediment not provided")
    infection = case.get("infection_evidence", {})
    if not infection and not _series(case, "PCT") and not _series(case, "CRP"):
        missing.append("infection evidence incomplete")
    return missing


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    evidence: list[dict[str, str]] = []
    contradicting: list[str] = []
    missing = _missing_evidence(case)

    known_conditions = {x.lower() for x in case.get("known_conditions", [])}
    known_ln = any("lupus nephritis" in x for x in known_conditions)

    symptoms = case.get("symptoms", {})
    infection = case.get("infection_evidence", {})

    flags: dict[str, bool] = {
        "anti_dsDNA_rising": False,
        "complement_decreasing": False,
        "proteinuria_increasing": False,
        "upcr_above_threshold": False,
        "creatinine_rising": False,
        "egfr_decreasing": False,
        "active_urine_sediment": bool(case.get("urine_sediment", {}).get("active")),
        "severe_organ_signal": False,
        "infection_signal": False,
    }

    prev, cur = _prev_last(case, "anti_dsDNA")
    change = _relative_change(_value(prev), _value(cur))
    if change is not None and change >= THRESHOLDS["anti_dsDNA_relative_rise"]:
        flags["anti_dsDNA_rising"] = True
        evidence.append(_evidence(
            "serology",
            "anti-dsDNA rising",
            "supports increased SLE activity",
            _summary(prev, cur),
        ))

    for marker in ("C3", "C4"):
        prev, cur = _prev_last(case, marker)
        change = _relative_change(_value(prev), _value(cur))
        if change is not None and change <= -THRESHOLDS["complement_relative_drop"]:
            flags["complement_decreasing"] = True
            evidence.append(_evidence(
                "complement",
                f"{marker} decreasing",
                "supports immune-complex activity",
                _summary(prev, cur),
            ))

    prev, cur = _prev_last(case, "UPCR")
    upcr_change = _relative_change(_value(prev), _value(cur))
    upcr_cur = _value(cur)
    if upcr_cur is not None and upcr_cur >= THRESHOLDS["upcr_renal_threshold_g_g"]:
        flags["upcr_above_threshold"] = True
    if upcr_change is not None and upcr_change >= THRESHOLDS["upcr_relative_rise"]:
        flags["proteinuria_increasing"] = True
    if flags["upcr_above_threshold"] or flags["proteinuria_increasing"]:
        finding = "UPCR above threshold and rising"
        if not (flags["upcr_above_threshold"] and flags["proteinuria_increasing"]):
            finding = "UPCR abnormal"
        evidence.append(_evidence(
            "renal",
            finding,
            "supports possible active renal involvement",
            _summary(prev, cur),
        ))

    prev, cur = _prev_last(case, "creatinine")
    change = _relative_change(_value(prev), _value(cur))
    if change is not None and change >= THRESHOLDS["creatinine_relative_rise"]:
        flags["creatinine_rising"] = True
        evidence.append(_evidence(
            "renal",
            "creatinine rising",
            "suggests worsening renal function and requires confirmation",
            _summary(prev, cur),
        ))

    prev, cur = _prev_last(case, "eGFR")
    change = _relative_change(_value(prev), _value(cur))
    if change is not None and change <= -THRESHOLDS["egfr_relative_drop"]:
        flags["egfr_decreasing"] = True
        evidence.append(_evidence(
            "renal",
            "eGFR decreasing",
            "supports renal function decline",
            _summary(prev, cur),
        ))

    platelet = _value(_last(case, "platelet"))
    if platelet is not None and platelet < THRESHOLDS["platelet_severe_low_10e9_l"]:
        flags["severe_organ_signal"] = True
        evidence.append(_evidence(
            "hematologic",
            "platelet severely low",
            "may indicate organ-threatening hematologic involvement",
            f"{platelet} {_unit(_last(case, 'platelet'))}".strip(),
        ))

    if symptoms.get("neurologic_signal") or symptoms.get("pulmonary_hemorrhage_signal"):
        flags["severe_organ_signal"] = True
        evidence.append(_evidence(
            "organ",
            "organ-threatening clinical signal present",
            "requires urgent specialist assessment",
            "provided in symptoms",
        ))

    pct = _value(_last(case, "PCT"))
    crp = _value(_last(case, "CRP"))
    infection_reasons: list[str] = []
    if pct is not None and pct >= THRESHOLDS["pct_infection_threshold_ng_ml"]:
        flags["infection_signal"] = True
        infection_reasons.append("PCT is elevated")
    if infection.get("culture_positive"):
        flags["infection_signal"] = True
        infection_reasons.append("culture is positive")
    if symptoms.get("fever") and crp is not None and crp >= THRESHOLDS["crp_high_mg_l"]:
        flags["infection_signal"] = True
        infection_reasons.append("fever with high CRP")
    if infection.get("pyuria") or infection.get("localizing_infection"):
        flags["infection_signal"] = True
        infection_reasons.append("pyuria or localizing infection signal")

    renal_signal = any([
        flags["proteinuria_increasing"],
        flags["upcr_above_threshold"],
        flags["creatinine_rising"],
        flags["egfr_decreasing"],
        flags["active_urine_sediment"],
    ])
    lupus_activity_signal = flags["anti_dsDNA_rising"] or flags["complement_decreasing"] or known_ln
    non_renal_signal = any([
        symptoms.get("rash_active"),
        symptoms.get("arthritis_active"),
        symptoms.get("serositis_active"),
    ])

    if flags["infection_signal"]:
        trajectory_state = "infection_mimic_or_overlap"
        confidence = "high" if len(infection_reasons) >= 2 else "moderate"
    elif flags["severe_organ_signal"]:
        trajectory_state = "severe_organ_threatening_flare"
        confidence = "high"
    elif renal_signal and lupus_activity_signal:
        trajectory_state = "renal_flare_suspected"
        confidence = "high" if len(evidence) >= 4 else "moderate"
    elif non_renal_signal and lupus_activity_signal:
        trajectory_state = "non_renal_flare_likely"
        confidence = "moderate"
    elif lupus_activity_signal:
        trajectory_state = "serologic_activity"
        confidence = "moderate"
    else:
        trajectory_state = "remission_or_low_activity"
        confidence = "low"
        contradicting.append("no clear longitudinal serologic, renal, severe-organ, or infection signal was detected")

    if trajectory_state != "infection_mimic_or_overlap" and not _has_longitudinal_signal(case):
        if confidence == "high":
            confidence = "moderate"
        elif confidence == "moderate":
            confidence = "low"

    if flags["infection_signal"]:
        infection_overlap = {"status": "likely", "reason": infection_reasons}
    elif pct is not None and pct < THRESHOLDS["pct_infection_threshold_ng_ml"] and not any(infection.values()) and not symptoms.get("fever"):
        infection_overlap = {
            "status": "unlikely",
            "reason": [
                "PCT is not elevated",
                "no fever, positive culture, pyuria, or localizing infection signal was provided",
            ],
        }
    else:
        infection_overlap = {
            "status": "unknown",
            "reason": ["infection evidence is incomplete"],
        }

    differential = _build_differential(trajectory_state, flags, infection_overlap)
    next_gate = _build_next_gate(trajectory_state, infection_overlap)

    return {
        "disease": "SLE",
        "trajectory_state": trajectory_state,
        "confidence": confidence,
        "evidence": evidence,
        "contradicting_evidence": contradicting,
        "missing_evidence": missing,
        "infection_overlap": infection_overlap,
        "differential": differential,
        "next_gate": next_gate,
        "render_targets": [
            "病程总结与趋势分析",
            "可能性最高的诊断",
            "风险预警",
            "建议进一步检查",
        ],
        "do_not_say": [
            "do not confirm lupus nephritis flare solely from labs",
            "do not exclude infection solely from low PCT if clinical suspicion exists",
            "do not recommend medication dose changes directly",
            "do not invent biopsy, culture, imaging, or treatment-response facts",
        ],
    }


def _build_differential(
    trajectory_state: str,
    flags: dict[str, bool],
    infection_overlap: dict[str, Any],
) -> list[dict[str, str]]:
    if trajectory_state == "renal_flare_suspected":
        return [
            {
                "diagnosis": "active lupus nephritis or renal flare",
                "likelihood": "high",
                "reason": "serologic activity is accompanied by worsening proteinuria and renal function trend",
            },
            {
                "diagnosis": "non-renal SLE flare",
                "likelihood": "moderate",
                "reason": "non-renal symptoms may coexist, but renal signals dominate the current trajectory",
            },
            {
                "diagnosis": "infection mimic or infection overlap",
                "likelihood": "low" if infection_overlap["status"] == "unlikely" else "moderate",
                "reason": "infection should be reassessed if fever, cultures, PCT, pyuria, or localizing signs become positive",
            },
        ]
    if trajectory_state == "infection_mimic_or_overlap":
        return [
            {
                "diagnosis": "infection mimic or infection-overlap",
                "likelihood": "high",
                "reason": "infection signal is present and may mimic or coexist with SLE activity",
            },
            {
                "diagnosis": "SLE flare",
                "likelihood": "moderate",
                "reason": "SLE activity should be judged after infection evidence is assessed",
            },
        ]
    if trajectory_state == "severe_organ_threatening_flare":
        return [
            {
                "diagnosis": "severe organ-threatening SLE flare",
                "likelihood": "moderate_to_high",
                "reason": "organ-threatening signal is present and requires specialist assessment",
            }
        ]
    if trajectory_state == "non_renal_flare_likely":
        return [
            {
                "diagnosis": "non-renal SLE flare",
                "likelihood": "moderate_to_high",
                "reason": "clinical activity is accompanied by serologic activity",
            }
        ]
    if trajectory_state == "serologic_activity":
        return [
            {
                "diagnosis": "serologically active clinically quiescent SLE",
                "likelihood": "moderate",
                "reason": "serologic activity is present without enough organ-specific flare evidence",
            }
        ]
    return [
        {
            "diagnosis": "low activity or remission",
            "likelihood": "moderate",
            "reason": "no clear active flare trajectory signal was detected from provided evidence",
        }
    ]


def _build_next_gate(trajectory_state: str, infection_overlap: dict[str, Any]) -> list[str]:
    gates: list[str] = []
    if trajectory_state in {"renal_flare_suspected", "severe_organ_threatening_flare"}:
        gates.extend([
            "repeat UPCR or 24h urine protein",
            "urine sediment microscopy",
            "repeat serum creatinine and eGFR",
            "repeat anti-dsDNA and C3/C4",
            "nephrology evaluation",
            "consider renal biopsy if persistent threshold-level proteinuria or unexplained renal dysfunction",
        ])
    elif trajectory_state == "serologic_activity":
        gates.extend([
            "repeat anti-dsDNA and C3/C4",
            "screen urine protein and urine sediment",
            "monitor symptoms and organ involvement",
        ])
    elif trajectory_state == "non_renal_flare_likely":
        gates.extend([
            "document involved organ systems",
            "repeat CBC, ESR/CRP, anti-dsDNA, and C3/C4",
            "screen renal involvement with UPCR and urine sediment",
        ])
    else:
        gates.extend([
            "continue longitudinal monitoring",
            "repeat key labs if symptoms change",
        ])

    if infection_overlap["status"] in {"likely", "possible", "unknown"}:
        gates.extend([
            "evaluate infection with cultures and focused imaging when clinically indicated",
            "avoid attributing fever to flare until infection is assessed",
        ])
    return gates


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SLE trajectory state from longitudinal evidence JSON.")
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
