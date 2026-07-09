from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.sle_state_engine_v2 import evaluate_case


REQUIRED_CASE_KEYS = {
    "_schema", "_source", "patient_id", "known_conditions", "symptoms",
    "infection_evidence", "urine_sediment", "labs", "extraction",
}
REQUIRED_STATE_KEYS = {
    "disease", "trajectory_state", "confidence", "evidence",
    "differential", "next_gate", "do_not_say",
}
ALLOWED_STATES = {
    "insufficient_evidence",
    "treatment_response_or_remission",
    "remission_or_low_activity",
    "serologic_activity",
    "non_renal_flare_likely",
    "renal_flare_suspected",
    "severe_organ_threatening_flare",
    "infection_mimic_or_overlap",
}
ALLOWED_CONFIDENCE = {"low", "moderate", "high"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the final SLE PubMed 50 dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("build/final_sle_pubmed_50"))
    parser.add_argument("--out-dir", type=Path, default=Path("build/final_sle_pubmed_50/evaluation"))
    args = parser.parse_args()

    result = evaluate_dataset(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "final50_eval_metrics.json", result)
    write_csv(args.out_dir / "final50_eval_mismatches.csv", result["mismatches"])
    (args.out_dir / "final50_eval_summary.md").write_text(render_summary(result), encoding="utf-8")

    print(json.dumps({
        "case_count": result["case_count"],
        "state_count": result["state_count"],
        "errors_count": len(result["errors"]),
        "rerun_matches": result["rerun_matches"],
        "rerun_total": result["rerun_total"],
        "rerun_accuracy": result["rerun_accuracy"],
    }, ensure_ascii=False, indent=2))
    return 0 if not result["errors"] else 1


def evaluate_dataset(data_dir: Path) -> dict[str, Any]:
    cases_dir = data_dir / "cases"
    states_dir = data_dir / "states"
    case_files = sorted(cases_dir.glob("PMID_*.json"))
    state_files = sorted(states_dir.glob("PMID_*.state.json"))
    errors: list[dict[str, str]] = []
    mismatches: list[dict[str, str]] = []
    rows: list[dict[str, str]] = []

    curated_counts: Counter[str] = Counter()
    rerun_counts: Counter[str] = Counter()
    confidence_counts: Counter[str] = Counter()
    source_tiers: Counter[str] = Counter()
    state_engines: Counter[str] = Counter()
    pmc_count = 0

    for case_path in case_files:
        patient_id = case_path.stem
        state_path = states_dir / f"{patient_id}.state.json"
        if not state_path.exists():
            errors.append({"patient_id": patient_id, "type": "missing_state", "message": str(state_path)})
            continue

        try:
            case = json.loads(case_path.read_text(encoding="utf-8"))
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append({"patient_id": patient_id, "type": "json_error", "message": str(exc)})
            continue

        validate_case(patient_id, case, errors)
        validate_state(patient_id, state, errors)

        rerun_state = evaluate_case(case)
        curated_label = str(state.get("trajectory_state", ""))
        rerun_label = str(rerun_state.get("trajectory_state", ""))
        confidence = str(state.get("confidence", ""))
        source = case.get("_source") or {}
        source_tier = str(source.get("full_text_tier", ""))
        title = str(source.get("title", ""))
        pmid = str(source.get("pmid", patient_id.replace("PMID_", "")))

        curated_counts[curated_label] += 1
        rerun_counts[rerun_label] += 1
        confidence_counts[confidence] += 1
        source_tiers[source_tier] += 1
        state_engines[str(state.get("state_engine", ""))] += 1
        if source_tier == "pmc":
            pmc_count += 1

        row = {
            "patient_id": patient_id,
            "pmid": pmid,
            "curated_label": curated_label,
            "rerun_label": rerun_label,
            "match": str(curated_label == rerun_label),
            "confidence": confidence,
            "source_tier": source_tier,
            "title": title,
        }
        rows.append(row)
        if curated_label != rerun_label:
            mismatches.append(row)

    matches = sum(1 for row in rows if row["match"] == "True")
    total = len(rows)
    classification = classification_metrics(rows)
    return {
        "dataset": str(data_dir),
        "case_count": len(case_files),
        "state_count": len(state_files),
        "errors": errors,
        "curated_label_counts": dict(curated_counts),
        "rerun_label_counts": dict(rerun_counts),
        "confidence_counts": dict(confidence_counts),
        "source_tiers": dict(source_tiers),
        "state_engines": dict(state_engines),
        "pmc_count": pmc_count,
        "rerun_matches": matches,
        "rerun_total": total,
        "rerun_accuracy": round(matches / total, 4) if total else None,
        "classification_metrics": classification,
        "mismatches": mismatches,
    }


def classification_metrics(rows: list[dict[str, str]]) -> dict[str, Any]:
    labels = sorted({row["curated_label"] for row in rows} | {row["rerun_label"] for row in rows})
    confusion: dict[str, dict[str, int]] = {
        label: {pred: 0 for pred in labels}
        for label in labels
    }
    for row in rows:
        confusion[row["curated_label"]][row["rerun_label"]] += 1

    per_label = {}
    f1_values = []
    recall_values = []
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        fn = sum(confusion[label][pred] for pred in labels if pred != label)
        support = sum(confusion[label].values())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_label[label] = {
            "support": support,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        if support:
            f1_values.append(f1)
            recall_values.append(recall)

    return {
        "labels": labels,
        "macro_f1": round(sum(f1_values) / len(f1_values), 4) if f1_values else None,
        "balanced_accuracy": round(sum(recall_values) / len(recall_values), 4) if recall_values else None,
        "per_label": per_label,
        "confusion_matrix": confusion,
    }


def validate_case(patient_id: str, case: dict[str, Any], errors: list[dict[str, str]]) -> None:
    missing = sorted(REQUIRED_CASE_KEYS - set(case))
    if missing:
        errors.append({"patient_id": patient_id, "type": "case_missing_keys", "message": ",".join(missing)})
    if case.get("_schema") != "SLECaseInput.v0.1":
        errors.append({"patient_id": patient_id, "type": "case_schema_version", "message": str(case.get("_schema"))})
    source = case.get("_source") or {}
    if source.get("source_type") not in {"pubmed", "pmc", "local_text"}:
        errors.append({"patient_id": patient_id, "type": "case_source_type", "message": str(source.get("source_type"))})


def validate_state(patient_id: str, state: dict[str, Any], errors: list[dict[str, str]]) -> None:
    missing = sorted(REQUIRED_STATE_KEYS - set(state))
    if missing:
        errors.append({"patient_id": patient_id, "type": "state_missing_keys", "message": ",".join(missing)})
    if state.get("disease") != "SLE":
        errors.append({"patient_id": patient_id, "type": "state_disease", "message": str(state.get("disease"))})
    if state.get("trajectory_state") not in ALLOWED_STATES:
        errors.append({"patient_id": patient_id, "type": "state_label", "message": str(state.get("trajectory_state"))})
    if state.get("confidence") not in ALLOWED_CONFIDENCE:
        errors.append({"patient_id": patient_id, "type": "state_confidence", "message": str(state.get("confidence"))})


def render_summary(result: dict[str, Any]) -> str:
    return f"""# Final SLE PubMed 50 Evaluation

## Dataset

- data_dir: `{result['dataset']}`
- cases: `{result['case_count']}`
- states: `{result['state_count']}`
- structural errors: `{len(result['errors'])}`
- PMC/full-text cases: `{result['pmc_count']}`

## Curated Label Distribution

{counter_md(result['curated_label_counts'])}

## Rerun Label Distribution

{counter_md(result['rerun_label_counts'])}

## Confidence Distribution

{counter_md(result['confidence_counts'])}

## Source Tiers

{counter_md(result['source_tiers'])}

## Rerun Agreement

- matches: `{result['rerun_matches']} / {result['rerun_total']}`
- accuracy vs curated labels: `{result['rerun_accuracy']}`
- macro F1: `{result['classification_metrics']['macro_f1']}`
- balanced accuracy: `{result['classification_metrics']['balanced_accuracy']}`

This agreement is a regression-test signal for the rule engine, not a clinical-performance metric. The curated labels remain the gold/reference labels for this dataset.

## Per-Label Metrics

{per_label_md(result['classification_metrics']['per_label'])}

## Confusion Matrix

{confusion_md(result['classification_metrics']['labels'], result['classification_metrics']['confusion_matrix'])}

## Mismatches

{mismatch_md(result['mismatches'])}

## Errors

{errors_md(result['errors'])}
"""


def counter_md(values: dict[str, int]) -> str:
    if not values:
        return "- none"
    return "\n".join(f"- `{key}`: {value}" for key, value in sorted(values.items(), key=lambda item: (-item[1], item[0])))


def mismatch_md(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "- none"
    lines = []
    for row in rows:
        lines.append(
            f"- {row['patient_id']}: curated `{row['curated_label']}` vs rerun `{row['rerun_label']}` "
            f"({row['confidence']}) -- {row['title']}"
        )
    return "\n".join(lines)


def per_label_md(per_label: dict[str, dict[str, Any]]) -> str:
    lines = ["| label | support | precision | recall | f1 |", "|---|---:|---:|---:|---:|"]
    for label, metrics in sorted(per_label.items()):
        lines.append(
            f"| `{label}` | {metrics['support']} | {metrics['precision']} | {metrics['recall']} | {metrics['f1']} |"
        )
    return "\n".join(lines)


def confusion_md(labels: list[str], matrix: dict[str, dict[str, int]]) -> str:
    header = "| curated \\ rerun | " + " | ".join(f"`{label}`" for label in labels) + " |"
    sep = "|---|" + "|".join("---:" for _ in labels) + "|"
    rows = [header, sep]
    for gold in labels:
        values = " | ".join(str(matrix[gold].get(pred, 0)) for pred in labels)
        rows.append(f"| `{gold}` | {values} |")
    return "\n".join(rows)


def errors_md(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "- none"
    return "\n".join(f"- {row['patient_id']} `{row['type']}`: {row['message']}" for row in rows)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = ["patient_id", "pmid", "curated_label", "rerun_label", "match", "confidence", "source_tier", "title"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
