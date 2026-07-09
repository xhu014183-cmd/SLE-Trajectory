from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

try:
    from .sle_host_adapter import _canonical_lab_name
    from .sle_state_engine import evaluate_case
except ImportError:  # pragma: no cover - allows direct script execution
    from sle_host_adapter import _canonical_lab_name
    from sle_state_engine import evaluate_case


MARKERS = ("anti_dsDNA", "C3", "C4", "UPCR", "creatinine", "eGFR", "CRP", "PCT", "platelet")
TARGET_COLUMNS = (
    "target_renal_flare_90d",
    "target_infection_overlap_90d",
    "target_severe_organ_90d",
)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_feature_rows(
    lab_events: list[dict[str, str]],
    labels: list[dict[str, str]],
    horizon_days: int = 90,
) -> list[dict[str, Any]]:
    events_by_patient: dict[str, list[dict[str, str]]] = defaultdict(list)
    for event in lab_events:
        patient_id = _first(event, "patient_id", "person_id", "subject_id")
        if patient_id:
            events_by_patient[patient_id].append(event)

    rows: list[dict[str, Any]] = []
    for label in labels:
        patient_id = _first(label, "patient_id", "person_id", "subject_id")
        index_date = _first(label, "index_date", "prediction_time", "date")
        if not patient_id or not index_date:
            continue
        case = _case_for_index(events_by_patient.get(patient_id, []), label, index_date)
        state = evaluate_case(case)
        age = _first(label, "age")
        row = {
            "patient_id": patient_id,
            "index_date": index_date,
            "split": patient_split(patient_id),
            "risk_horizon_days": horizon_days,
            "trajectory_state": state["trajectory_state"],
            "trajectory_confidence": state["confidence"],
            "weak_renal_flare_score": weak_score(state, "renal_flare"),
            "weak_infection_overlap_score": weak_score(state, "infection_overlap"),
            "weak_severe_organ_score": weak_score(state, "severe_organ"),
            "age": age,
            "age_group": age_group_from_age(age),
            "sex": _first(label, "sex"),
            "race": _first(label, "race"),
        }
        for marker in MARKERS:
            _add_marker_features(row, marker, case["labs"].get(marker, []))
        for target in TARGET_COLUMNS:
            if target in label:
                row[target] = label[target]
        rows.append(row)
    return rows


def patient_split(patient_id: str, train_frac: float = 0.70, val_frac: float = 0.15) -> str:
    bucket = int(hashlib.sha256(patient_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if bucket < train_frac:
        return "train"
    if bucket < train_frac + val_frac:
        return "val"
    return "test"


def weak_score(state: dict[str, Any], target: str) -> float:
    trajectory = state.get("trajectory_state")
    infection_status = (state.get("infection_overlap") or {}).get("status")
    if target == "renal_flare":
        if trajectory == "renal_flare_suspected":
            return 0.80
        if trajectory == "severe_organ_threatening_flare":
            return 0.55
        if trajectory == "serologic_activity":
            return 0.35
        return 0.10
    if target == "infection_overlap":
        if trajectory == "infection_mimic_or_overlap" or infection_status == "likely":
            return 0.80
        if infection_status == "unknown":
            return 0.35
        return 0.10
    if target == "severe_organ":
        return 0.80 if trajectory == "severe_organ_threatening_flare" else 0.15
    raise ValueError(f"unknown target: {target}")


def evaluate_scores(rows: list[dict[str, Any]], target_col: str, score_col: str) -> dict[str, float | int | None]:
    pairs = [
        (_as_int(row.get(target_col)), _as_float(row.get(score_col)))
        for row in rows
        if _as_int(row.get(target_col)) is not None and _as_float(row.get(score_col)) is not None
    ]
    if not pairs:
        return {"n": 0, "positives": 0, "auroc": None, "auprc": None, "brier": None}
    y = [p[0] for p in pairs if p[0] is not None]
    s = [p[1] for p in pairs if p[1] is not None]
    positives = sum(y)
    return {
        "n": len(y),
        "positives": positives,
        "auroc": auroc(y, s),
        "auprc": auprc(y, s),
        "brier": brier_score(y, s),
    }


def auroc(y_true: list[int], scores: list[float]) -> float | None:
    pos = [score for y, score in zip(y_true, scores) if y == 1]
    neg = [score for y, score in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def auprc(y_true: list[int], scores: list[float]) -> float | None:
    positives = sum(y_true)
    if positives == 0:
        return None
    ordered = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    precision_sum = 0.0
    for idx, (_, y) in enumerate(ordered, start=1):
        if y == 1:
            tp += 1
            precision_sum += tp / idx
    return precision_sum / positives


def brier_score(y_true: list[int], scores: list[float]) -> float:
    return sum((score - y) ** 2 for y, score in zip(y_true, scores)) / len(y_true)


def _case_for_index(events: list[dict[str, str]], label: dict[str, str], index_date: str) -> dict[str, Any]:
    labs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cutoff = _parse_date(index_date)
    for event in events:
        event_date = _parse_date(_first(event, "date", "charttime", "event_date", "lab_date"))
        if cutoff and event_date and event_date > cutoff:
            continue
        marker = _canonical_lab_name(_first(event, "lab_name", "item", "test_name", "concept_name"))
        value = _as_float(_first(event, "value", "valuenum", "result"))
        if marker is None or value is None:
            continue
        labs[marker].append({
            "date": _first(event, "date", "charttime", "event_date", "lab_date") or "unknown",
            "value": value,
            "unit": _first(event, "unit", "valueuom", "result_unit"),
        })

    known_conditions = ["systemic lupus erythematosus"]
    if _truthy(_first(label, "known_lupus_nephritis", "prior_lupus_nephritis")):
        known_conditions.append("lupus nephritis")

    return {
        "patient_id": _first(label, "patient_id", "person_id", "subject_id"),
        "known_conditions": known_conditions,
        "symptoms": {
            "fever": _truthy(_first(label, "fever")),
            "rash_active": _truthy(_first(label, "rash_active")),
            "arthritis_active": _truthy(_first(label, "arthritis_active")),
            "serositis_active": _truthy(_first(label, "serositis_active")),
            "neurologic_signal": _truthy(_first(label, "neurologic_signal")),
            "pulmonary_hemorrhage_signal": _truthy(_first(label, "pulmonary_hemorrhage_signal")),
        },
        "infection_evidence": {
            "culture_positive": _truthy(_first(label, "culture_positive")),
            "pyuria": _truthy(_first(label, "pyuria")),
            "localizing_infection": _truthy(_first(label, "localizing_infection")),
        },
        "urine_sediment": {"active": _truthy(_first(label, "active_urine_sediment"))},
        "labs": dict(labs),
    }


def _add_marker_features(row: dict[str, Any], marker: str, series: list[dict[str, Any]]) -> None:
    ordered = sorted(series, key=lambda x: str(x.get("date", "")))
    latest = ordered[-1]["value"] if ordered else None
    prev = ordered[-2]["value"] if len(ordered) >= 2 else None
    row[f"{marker}_latest"] = latest
    row[f"{marker}_missing"] = 0 if latest is not None else 1
    if latest is not None and prev not in (None, 0):
        row[f"{marker}_relative_change"] = (latest - prev) / abs(prev)
    else:
        row[f"{marker}_relative_change"] = ""


def _fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    preferred = [
        "patient_id",
        "index_date",
        "split",
        "risk_horizon_days",
        "trajectory_state",
        "trajectory_confidence",
        "weak_renal_flare_score",
        "weak_infection_overlap_score",
        "weak_severe_organ_score",
        "age",
        "age_group",
        "sex",
        "race",
    ]
    keys = set().union(*(row.keys() for row in rows)) if rows else set()
    return [key for key in preferred if key in keys] + sorted(keys - set(preferred))


def _first(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def _parse_date(value: str) -> date | None:
    if not value:
        return None
    text = str(value).strip()[:10]
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def age_group_from_age(value: Any) -> str:
    age = _as_float(value)
    if age is None:
        return "unknown"
    if age < 18:
        return "pediatric"
    return "adult"


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "positive", "阳性"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build public-data SLE trajectory feature rows.")
    parser.add_argument("--events", type=Path, required=True, help="Longitudinal lab events CSV")
    parser.add_argument("--labels", type=Path, required=True, help="Index-date labels CSV")
    parser.add_argument("--out", type=Path, required=True, help="Output feature CSV")
    parser.add_argument("--metrics-out", type=Path, help="Optional JSON metrics report")
    parser.add_argument("--horizon-days", type=int, default=90)
    args = parser.parse_args()

    rows = build_feature_rows(read_csv_rows(args.events), read_csv_rows(args.labels), args.horizon_days)
    write_csv_rows(args.out, rows)

    if args.metrics_out:
        metrics = {
            "renal_flare_90d": evaluate_scores(rows, "target_renal_flare_90d", "weak_renal_flare_score"),
            "infection_overlap_90d": evaluate_scores(rows, "target_infection_overlap_90d", "weak_infection_overlap_score"),
            "severe_organ_90d": evaluate_scores(rows, "target_severe_organ_90d", "weak_severe_organ_score"),
        }
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
