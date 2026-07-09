from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .sle_state_engine import evaluate_case
from .sle_trajectory_outputs import UNKNOWN_POPULATION, trajectory_from_static_severity


SEVERITY_LAB_MAP = {
    "Anti_dsDNA": ("anti_dsDNA", "IU/mL"),
    "Complement_C3": ("C3", "mg/dL"),
    "Complement_C4": ("C4", "mg/dL"),
    "CRP": ("CRP", "mg/L"),
    "Platelets": ("platelet", "10^9/L"),
    "UrineProtein": ("UPCR", "mg/day_or_proxy"),
    "Creatinine": ("creatinine", "mg/dL"),
    "eGFR": ("eGFR", "mL/min/1.73m2"),
}

AUTOIMMUNE_LAB_MAP = {
    "Anti-dsDNA": ("anti_dsDNA", "proxy"),
    "C3": ("C3", "proxy"),
    "C4": ("C4", "proxy"),
    "CRP": ("CRP", "proxy"),
    "PLT_Count": ("platelet", "proxy"),
    "Esbach": ("UPCR", "proteinuria_proxy"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def severity_row_to_case(row: dict[str, str], row_id: int) -> dict[str, Any]:
    return {
        "patient_id": f"kaggle_sle_severity_{row_id}",
        "known_conditions": ["systemic lupus erythematosus"],
        "symptoms": {},
        "infection_evidence": {},
        "urine_sediment": {},
        "labs": _labs_from_row(row, SEVERITY_LAB_MAP),
    }


def autoimmune_row_to_case(row: dict[str, str]) -> dict[str, Any]:
    diagnosis = row.get("Diagnosis", "")
    known_conditions = [diagnosis] if diagnosis else []
    if "lupus" in diagnosis.lower() or diagnosis.upper() == "SLE":
        known_conditions.append("systemic lupus erythematosus")
    return {
        "patient_id": row.get("Patient_ID") or "autoimmune_case",
        "known_conditions": known_conditions,
        "symptoms": {
            "fever": _truthy(row.get("Low-grade fever")),
            "rash_active": _truthy(row.get("Rashes and skin lesions")),
            "arthritis_active": _truthy(row.get("Stiffness in the joints")) or _truthy(row.get("Joint pain")),
        },
        "infection_evidence": {},
        "urine_sediment": {},
        "labs": _labs_from_row(row, AUTOIMMUNE_LAB_MAP),
    }


def build_severity_baseline_rows(rows: list[dict[str, str]], limit: int | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    selected = rows[:limit] if limit else rows
    for idx, row in enumerate(selected, start=1):
        case = severity_row_to_case(row, idx)
        state = evaluate_case(case)
        static_state = trajectory_from_static_severity(row.get("Severity", "0"))
        population = static_state.get("source_population", UNKNOWN_POPULATION)
        out.append({
            "case_id": case["patient_id"],
            "source": "kaggle_sle_severity",
            "source_age_group": population.get("age_group", "unknown"),
            "severity": row.get("Severity", ""),
            "rule_trajectory_state": state["trajectory_state"],
            "rule_confidence": state["confidence"],
            "static_trajectory_state": static_state["trajectory_state"],
            "static_confidence": static_state["confidence"],
            "T_trajectory_json": json.dumps(static_state, ensure_ascii=False),
        })
    return out


def build_autoimmune_mapping_rows(rows: list[dict[str, str]], limit: int | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    selected = rows[:limit] if limit else rows
    for row in selected:
        case = autoimmune_row_to_case(row)
        state = evaluate_case(case)
        out.append({
            "case_id": case["patient_id"],
            "source": "kaggle_autoimmune",
            "age": row.get("Age", ""),
            "age_group": age_group_from_age(row.get("Age")),
            "diagnosis": row.get("Diagnosis", ""),
            "mapped_trajectory_state": state["trajectory_state"],
            "mapped_confidence": state["confidence"],
            "known_conditions": ";".join(case["known_conditions"]),
        })
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _labs_from_row(row: dict[str, str], mapping: dict[str, tuple[str, str]]) -> dict[str, list[dict[str, Any]]]:
    labs: dict[str, list[dict[str, Any]]] = {}
    for source_name, (marker, unit) in mapping.items():
        value = _float(row.get(source_name))
        if value is None:
            continue
        labs.setdefault(marker, []).append({"date": "baseline", "value": value, "unit": unit})
    return labs


def _float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def age_group_from_age(value: str | int | float | None) -> str:
    age = _float(str(value)) if value is not None else None
    if age is None:
        return "unknown"
    if age < 18:
        return "pediatric"
    return "adult"


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "positive", "present", "阳性"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Kaggle SLE adapter outputs.")
    parser.add_argument("mode", choices=["severity", "autoimmune"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    rows = read_csv(args.input)
    if args.mode == "severity":
        out = build_severity_baseline_rows(rows, args.limit)
    else:
        out = build_autoimmune_mapping_rows(rows, args.limit)
    write_csv(args.out, out)
    print(f"wrote {len(out)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
