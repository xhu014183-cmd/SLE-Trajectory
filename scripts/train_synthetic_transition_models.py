from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TASKS = {
    "renal": {
        "target": "target_renal_flare_90d",
        "positive_state": "renal_flare_suspected",
        "probability_key": "renal_flare_90d",
        "model_version": "synthetic_transition_renal_logreg_v0",
    },
    "infection": {
        "target": "target_infection_overlap_90d",
        "positive_state": "infection_mimic_or_overlap",
        "probability_key": "infection_overlap_90d",
        "model_version": "synthetic_transition_infection_logreg_v0",
    },
    "severe": {
        "target": "target_severe_organ_90d",
        "positive_state": "severe_organ_threatening_flare",
        "probability_key": "severe_organ_90d",
        "model_version": "synthetic_transition_severe_logreg_v0",
    },
}

ML_INSTALL_HINT = """ML dependencies are not usable in this Python environment.

Run from the repo root inside the project virtual environment:

  .\\.venv\\Scripts\\Activate.ps1
  pip install -r requirements-ml.txt
"""


def require_ml_deps() -> dict[str, Any]:
    try:
        import numpy as np
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            balanced_accuracy_score,
            brier_score_loss,
            f1_score,
            roc_auc_score,
        )
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:
        raise SystemExit(f"{ML_INSTALL_HINT}\nOriginal error: {exc}") from exc
    return {
        "np": np,
        "SimpleImputer": SimpleImputer,
        "LogisticRegression": LogisticRegression,
        "Pipeline": Pipeline,
        "StandardScaler": StandardScaler,
        "accuracy_score": accuracy_score,
        "average_precision_score": average_precision_score,
        "balanced_accuracy_score": balanced_accuracy_score,
        "brier_score_loss": brier_score_loss,
        "f1_score": f1_score,
        "roc_auc_score": roc_auc_score,
    }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames_for(rows)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train_transition_models(args: argparse.Namespace) -> dict[str, Any]:
    deps = require_ml_deps()
    rows = read_csv_rows(args.features)
    if not rows:
        raise SystemExit(f"No rows found in {args.features}")

    for row in rows:
        row["_split"] = row.get("split") or "train"
    tasks = args.tasks or list(TASKS)
    feature_columns = numeric_feature_columns(rows, excluded_columns(tasks))
    if not feature_columns:
        raise SystemExit("No numeric feature columns available for transition training.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "task_family": "synthetic_sle_state_transition",
        "source": "synthetic_longitudinal_sle_simulator",
        "n_rows": len(rows),
        "split_counts": dict(Counter(row["_split"] for row in rows)),
        "feature_columns": feature_columns,
        "models": {},
        "caveat": "Synthetic transition models demonstrate sepsis-style trajectory plumbing only; they are not clinical validation.",
    }

    for task_name in tasks:
        spec = TASKS[task_name]
        result = fit_binary_transition(task_name, spec, rows, feature_columns, deps, args)
        summary["models"][task_name] = result["metrics"]
        write_task_outputs(task_name, spec, result, rows, args.out_dir)

    write_json(args.out_dir / "synthetic_transition_training_summary.json", summary)
    write_summary_md(args.out_dir / "synthetic_transition_training_summary.md", summary)
    return summary


def fit_binary_transition(
    task_name: str,
    spec: dict[str, str],
    rows: list[dict[str, Any]],
    feature_columns: list[str],
    deps: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    target = spec["target"]
    usable_indices = [idx for idx, row in enumerate(rows) if as_int(row.get(target)) is not None]
    if not usable_indices:
        raise SystemExit(f"No labels available for task {task_name}: {target}")

    np = deps["np"]
    X = build_matrix([rows[idx] for idx in usable_indices], feature_columns, np)
    y = np.array([as_int(rows[idx][target]) for idx in usable_indices], dtype=int)
    train_local = [local for local, idx in enumerate(usable_indices) if rows[idx].get("_split") == "train"]
    eval_local = [local for local, idx in enumerate(usable_indices) if rows[idx].get("_split") == "test"]
    eval_split = "test"
    if not eval_local:
        eval_split = "val"
        eval_local = [local for local, idx in enumerate(usable_indices) if rows[idx].get("_split") == "val"]
    if not eval_local:
        eval_split = "train"
        eval_local = train_local
    if len(set(y[train_local].tolist())) < 2:
        raise SystemExit(f"Training split for {task_name} contains fewer than two classes.")

    model = deps["Pipeline"]([
        ("imputer", deps["SimpleImputer"](strategy="median")),
        ("scaler", deps["StandardScaler"]()),
        ("classifier", deps["LogisticRegression"](max_iter=args.max_iter, class_weight="balanced")),
    ])
    model.fit(X[train_local], y[train_local])
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= args.threshold).astype(int)

    y_eval = y[eval_local]
    p_eval = probabilities[eval_local]
    pred_eval = predictions[eval_local]
    metrics = {
        "model_type": "logistic_regression_transition",
        "task": task_name,
        "target": target,
        "positive_state": spec["positive_state"],
        "n_rows": len(usable_indices),
        "n_train": len(train_local),
        "n_eval": len(eval_local),
        "eval_split": eval_split,
        "positive_rate": float(y.mean()),
        "accuracy": float(deps["accuracy_score"](y_eval, pred_eval)),
        "balanced_accuracy": float(deps["balanced_accuracy_score"](y_eval, pred_eval)),
        "macro_f1": float(deps["f1_score"](y_eval, pred_eval, average="macro", zero_division=0)),
        "auroc": float(deps["roc_auc_score"](y_eval, p_eval)) if len(set(y_eval.tolist())) == 2 else None,
        "auprc": float(deps["average_precision_score"](y_eval, p_eval)) if int(y_eval.sum()) > 0 else None,
        "brier": float(deps["brier_score_loss"](y_eval, p_eval)),
        "subgroup_metrics": binary_subgroup_metrics(rows, usable_indices, eval_local, y.tolist(), probabilities.tolist(), "age_group"),
    }
    return {
        "model": model,
        "feature_columns": feature_columns,
        "classes": ["0", "1"],
        "probabilities": probabilities.tolist(),
        "predictions": predictions.tolist(),
        "usable_indices": usable_indices,
        "metrics": metrics,
    }


def write_task_outputs(
    task_name: str,
    spec: dict[str, str],
    result: dict[str, Any],
    rows: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    prefix = f"synthetic_transition_{task_name}_logreg"
    artifact = {
        "model": result["model"],
        "feature_columns": result["feature_columns"],
        "classes": result["classes"],
        "task": task_name,
        "target": spec["target"],
        "metrics": result["metrics"],
    }
    model_path = out_dir / f"{prefix}.pkl"
    with model_path.open("wb") as fh:
        pickle.dump(artifact, fh)

    metrics = dict(result["metrics"])
    metrics["model_path"] = str(model_path)
    write_json(out_dir / f"{prefix}.metrics.json", metrics)

    prediction_rows: list[dict[str, Any]] = []
    for local_idx, row_idx in enumerate(result["usable_indices"]):
        row = rows[row_idx]
        probability = float(result["probabilities"][local_idx])
        prediction_rows.append({
            "patient_id": row.get("patient_id", ""),
            "index_date": row.get("index_date", ""),
            "split": row.get("_split", ""),
            "age": row.get("age", ""),
            "age_group": row.get("age_group", ""),
            "current_state": row.get("trajectory_state", ""),
            "target": row.get(spec["target"], ""),
            "predicted": int(result["predictions"][local_idx]),
            "probability": f"{probability:.6f}",
            "T_trajectory_json": json.dumps(
                transition_trajectory(row, task_name, spec, probability),
                ensure_ascii=False,
            ),
        })
    write_csv_rows(out_dir / f"{prefix}.predictions.csv", prediction_rows)


def transition_trajectory(row: dict[str, Any], task_name: str, spec: dict[str, str], probability: float) -> dict[str, Any]:
    current_state = row.get("trajectory_state") or "unknown"
    predicted_state = spec["positive_state"] if probability >= 0.50 else "no_transition_predicted"
    return {
        "disease": "SLE",
        "current_state": current_state,
        "trajectory_state": current_state,
        "predicted_next_state": predicted_state,
        "risk_horizon_days": int(float(row.get("risk_horizon_days") or 90)),
        "transition_probabilities": {
            f"{current_state}->{spec['positive_state']}": round(float(probability), 6),
        },
        "risk_probabilities": {
            spec["probability_key"]: round(float(probability), 6),
        },
        "trajectory_drivers": transition_drivers(row),
        "evidence": [{
            "type": "model",
            "finding": f"{task_name} transition probability {probability:.3f}",
            "clinical_meaning": "synthetic state-transition model output",
            "value_summary": f"{probability:.3f}",
        }],
        "missing_evidence": [
            "synthetic transition model demonstrates engineering behavior only",
            "replace with real longitudinal SLE EHR data before clinical use",
        ],
        "do_not_say": [
            "do not describe synthetic transition output as validated clinical prediction",
            "do not recommend medication dose changes directly",
        ],
        "model_version": spec["model_version"],
    }


def transition_drivers(row: dict[str, Any]) -> list[str]:
    drivers: list[str] = []
    checks = {
        "anti_dsDNA_relative_change": "anti-dsDNA rising",
        "UPCR_relative_change": "UPCR rising",
        "creatinine_relative_change": "creatinine rising",
        "CRP_relative_change": "CRP rising",
        "PCT_relative_change": "PCT rising",
    }
    for column, label in checks.items():
        value = as_float(row.get(column))
        if value is not None and value > 0.15:
            drivers.append(label)
    for column, label in {"C3_relative_change": "C3 decreasing", "C4_relative_change": "C4 decreasing", "eGFR_relative_change": "eGFR decreasing"}.items():
        value = as_float(row.get(column))
        if value is not None and value < -0.15:
            drivers.append(label)
    return drivers[:6] or ["latest longitudinal lab features"]


def numeric_feature_columns(rows: list[dict[str, Any]], exclude: set[str]) -> list[str]:
    keys = sorted(set().union(*(row.keys() for row in rows)) - exclude)
    return [key for key in keys if any(as_float(row.get(key)) is not None for row in rows)]


def excluded_columns(tasks: list[str]) -> set[str]:
    excluded = {
        "patient_id",
        "index_date",
        "split",
        "_split",
        "trajectory_state",
        "trajectory_confidence",
        "age_group",
        "sex",
        "race",
    }
    excluded.update(spec["target"] for spec in TASKS.values())
    excluded.update(key for key in ("weak_renal_flare_score", "weak_infection_overlap_score", "weak_severe_organ_score"))
    return excluded


def build_matrix(rows: list[dict[str, Any]], feature_columns: list[str], np: Any) -> Any:
    return np.array([
        [
            as_float(row.get(column)) if as_float(row.get(column)) is not None else np.nan
            for column in feature_columns
        ]
        for row in rows
    ], dtype=float)


def binary_subgroup_metrics(
    rows: list[dict[str, Any]],
    usable_indices: list[int],
    eval_local: list[int],
    y: list[int],
    scores: list[float],
    group_key: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for local_idx in eval_local:
        row_idx = usable_indices[local_idx]
        group = str(rows[row_idx].get(group_key) or "unknown")
        grouped[group].append((int(y[local_idx]), float(scores[local_idx])))
    out: dict[str, dict[str, Any]] = {}
    for group, pairs in grouped.items():
        labels = [item[0] for item in pairs]
        out[group] = {"n": len(labels), "positives": int(sum(labels))}
    return out


def write_summary_md(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Synthetic SLE Transition Training Summary",
        "",
        f"- rows: `{summary['n_rows']}`",
        f"- source: `{summary['source']}`",
        "",
        "| task | target | AUROC | AUPRC | Brier | macro F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for task, metrics in summary["models"].items():
        lines.append(
            f"| `{task}` | `{metrics['target']}` | {fmt(metrics['auroc'])} | "
            f"{fmt(metrics['auprc'])} | {fmt(metrics['brier'])} | {fmt(metrics['macro_f1'])} |"
        )
    lines.extend(["", summary["caveat"], ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def fieldnames_for(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    preferred = [
        "patient_id",
        "index_date",
        "split",
        "age",
        "age_group",
        "current_state",
        "target",
        "predicted",
        "probability",
        "T_trajectory_json",
    ]
    keys = set().union(*(row.keys() for row in rows))
    return [key for key in preferred if key in keys] + sorted(keys - set(preferred))


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def as_int(value: Any) -> int | None:
    parsed = as_float(value)
    return int(parsed) if parsed is not None else None


def fmt(value: Any) -> str:
    return "NA" if value is None else f"{float(value):.4f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train synthetic SLE state-transition models.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("build/training/synthetic_transition"))
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--max-iter", type=int, default=3000)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    summary = train_transition_models(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
