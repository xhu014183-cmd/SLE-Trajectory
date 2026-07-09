from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .sle_trajectory_outputs import GSE65391_PEDIATRIC_POPULATION, trajectory_from_flare_probability


PROBABILITY_COLUMNS = (
    "flare_probability",
    "predicted_flare_probability",
    "probability",
    "y_score",
    "score",
    "pred_prob",
)


def convert_prediction_rows(
    rows: list[dict[str, str]],
    horizon_days: int = 90,
    source_population: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    population = dict(source_population or GSE65391_PEDIATRIC_POPULATION)
    for idx, row in enumerate(rows, start=1):
        probability = _find_probability(row)
        if probability is None:
            continue
        patient_id = _first(row, "patient_id", "subject_id", "participant_id", "individual_id") or f"gse65391_{idx}"
        visit_id = _first(row, "visit_id", "sample_id", "geo_accession", "index_visit") or str(idx)
        trajectory = trajectory_from_flare_probability(
            probability,
            horizon_days=horizon_days,
            model_version="gse65391_flare_probability_adapter_v0",
            source_population=population,
        )
        trajectory_population = trajectory.get("source_population", {})
        out.append({
            "patient_id": patient_id,
            "visit_id": visit_id,
            "source_age_group": trajectory_population.get("age_group", "unknown"),
            "source_cohort": trajectory_population.get("cohort", ""),
            "flare_probability": probability,
            "trajectory_state": trajectory["trajectory_state"],
            "confidence": trajectory["confidence"],
            "risk_horizon_days": horizon_days,
            "T_trajectory_json": json.dumps(trajectory, ensure_ascii=False),
        })
    return out


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _find_probability(row: dict[str, str]) -> float | None:
    for key in PROBABILITY_COLUMNS:
        if key in row:
            try:
                return float(row[key])
            except ValueError:
                return None
    return None


def _first(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert GSE65391 flare prediction output to T_trajectory schema.")
    parser.add_argument("--predictions", type=Path, required=True, help="CSV with a flare probability column")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizon-days", type=int, default=90)
    parser.add_argument(
        "--source-age-group",
        choices=["pediatric", "adult", "mixed", "unknown"],
        default=GSE65391_PEDIATRIC_POPULATION["age_group"],
        help="Age group of the source cohort. GSE65391 defaults to pediatric.",
    )
    parser.add_argument(
        "--source-cohort",
        default=GSE65391_PEDIATRIC_POPULATION["cohort"],
        help="Human-readable source cohort name.",
    )
    args = parser.parse_args()

    source_population = {
        "age_group": args.source_age_group,
        "cohort": args.source_cohort,
        "source": "gse65391",
        "transfer_warning": "Do not transfer pediatric and adult SLE model claims without external validation.",
    }
    rows = convert_prediction_rows(read_csv(args.predictions), args.horizon_days, source_population)
    write_csv(args.out, rows)
    print(f"wrote {len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
