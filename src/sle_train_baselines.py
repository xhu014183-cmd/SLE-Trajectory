from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from .sle_public_data_pipeline import age_group_from_age, auprc, auroc, brier_score, patient_split
    from .sle_trajectory_outputs import (
        GSE65391_PEDIATRIC_POPULATION,
        UNKNOWN_POPULATION,
        trajectory_from_flare_probability,
        trajectory_from_renal_flare_probability,
        trajectory_from_static_severity,
    )
except ImportError:  # pragma: no cover - allows direct script execution
    from sle_public_data_pipeline import age_group_from_age, auprc, auroc, brier_score, patient_split
    from sle_trajectory_outputs import (
        GSE65391_PEDIATRIC_POPULATION,
        UNKNOWN_POPULATION,
        trajectory_from_flare_probability,
        trajectory_from_renal_flare_probability,
        trajectory_from_static_severity,
    )


ML_INSTALL_HINT = """ML dependencies are not usable in this Python environment.

Create a clean virtual environment from the repo root:

  python -m venv .venv
  .\\.venv\\Scripts\\Activate.ps1
  python -m pip install --upgrade pip
  pip install numpy==2.0.2 pandas==2.2.2 scikit-learn==1.5.2 xgboost==2.1.1 matplotlib==3.9.2 optuna==4.0.0 pyarrow==17.0.0 GEOparse==2.0.4

Then rerun this training command inside the activated .venv.
"""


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require_ml_deps() -> dict[str, Any]:
    try:
        import numpy as np
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
    except Exception as exc:  # catches binary incompatibility as well as ImportError
        raise SystemExit(f"{ML_INSTALL_HINT}\nOriginal error: {exc}") from exc

    return {
        "np": np,
        "SimpleImputer": SimpleImputer,
        "LogisticRegression": LogisticRegression,
        "accuracy_score": accuracy_score,
        "average_precision_score": average_precision_score,
        "balanced_accuracy_score": balanced_accuracy_score,
        "brier_score_loss": brier_score_loss,
        "f1_score": f1_score,
        "Pipeline": Pipeline,
        "SelectKBest": SelectKBest,
        "StandardScaler": StandardScaler,
        "VarianceThreshold": VarianceThreshold,
        "f_classif": f_classif,
        "roc_auc_score": roc_auc_score,
    }


def run_severity(args: argparse.Namespace) -> dict[str, Any]:
    deps = require_ml_deps()
    rows = read_csv_rows(args.input)
    for idx, row in enumerate(rows, start=1):
        row["_case_id"] = f"kaggle_sle_severity_{idx}"
        row["_split"] = patient_split(row["_case_id"])
        row["_target_severity"] = str(_severity_class(row.get("Severity")))
        row["source_age_group"] = "unknown"

    exclude = {"Severity", "_case_id", "_split", "_target_severity", "source_age_group"}
    feature_columns = numeric_feature_columns(rows, exclude)
    result = fit_logistic_classifier(
        rows=rows,
        target_col="_target_severity",
        split_col="_split",
        feature_columns=feature_columns,
        deps=deps,
    )

    prediction_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        predicted = result["predictions"][idx]
        trajectory = trajectory_from_static_severity(predicted, source_population=UNKNOWN_POPULATION)
        out = {
            "case_id": row["_case_id"],
            "split": row["_split"],
            "source": "kaggle_sle_severity",
            "source_age_group": "unknown",
            "true_severity": row["_target_severity"],
            "predicted_severity": predicted,
            "T_trajectory_json": json.dumps(trajectory, ensure_ascii=False),
        }
        out.update(_probability_columns("prob_severity", result["classes"], result["probabilities"][idx]))
        prediction_rows.append(out)

    metrics = {
        **result["metrics"],
        "task": "single_visit_sle_severity",
        "source": "kaggle_sle_severity",
        "source_age_group": "unknown",
        "population_note": "The Kaggle SLE severity table used here does not expose age; do not use it for pediatric-vs-adult claims.",
        "feature_columns": feature_columns,
    }
    write_training_outputs(args.out_dir, "severity_logreg", result, metrics, prediction_rows)
    return metrics


def run_autoimmune(args: argparse.Namespace) -> dict[str, Any]:
    deps = require_ml_deps()
    rows = read_csv_rows(args.input)
    for idx, row in enumerate(rows, start=1):
        diagnosis = row.get("Diagnosis", "")
        row["_case_id"] = row.get("Patient_ID") or f"kaggle_autoimmune_{idx}"
        row["_split"] = patient_split(row["_case_id"])
        row["_target_sle"] = str(int(_is_sle_diagnosis(diagnosis)))
        row["age_group"] = age_group_from_age(row.get("Age"))

    exclude = {"Patient_ID", "Diagnosis", "_case_id", "_split", "_target_sle", "age_group"}
    feature_columns = numeric_feature_columns(rows, exclude)
    result = fit_logistic_classifier(
        rows=rows,
        target_col="_target_sle",
        split_col="_split",
        feature_columns=feature_columns,
        deps=deps,
    )

    sle_probabilities = positive_class_probabilities(result, positive_class="1")
    prediction_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        prediction_rows.append({
            "case_id": row["_case_id"],
            "split": row["_split"],
            "source": "kaggle_autoimmune",
            "age": row.get("Age", ""),
            "age_group": row["age_group"],
            "diagnosis": row.get("Diagnosis", ""),
            "true_sle": row["_target_sle"],
            "predicted_sle": result["predictions"][idx],
            "prob_sle": sle_probabilities[idx],
        })

    eval_indices = result["eval_indices"]
    y_true = [int(rows[i]["_target_sle"]) for i in eval_indices]
    y_score = [sle_probabilities[i] for i in eval_indices]
    metrics = {
        **result["metrics"],
        "task": "static_sle_vs_non_sle_classifier",
        "source": "kaggle_autoimmune",
        "source_age_group": "mixed",
        "population_note": "This is cross-sectional autoimmune classification, not SLE trajectory prediction; report pediatric/adult subgroup metrics separately.",
        "feature_columns": feature_columns,
        "subgroup_metrics": binary_subgroup_metrics(rows, eval_indices, y_true, y_score, "age_group"),
    }
    write_training_outputs(args.out_dir, "autoimmune_sle_logreg", result, metrics, prediction_rows)
    return metrics


def run_synthetic_renal(args: argparse.Namespace) -> dict[str, Any]:
    deps = require_ml_deps()
    rows = read_csv_rows(args.features)
    for idx, row in enumerate(rows, start=1):
        row["_case_id"] = _first(row, "patient_id") or f"synthetic_sle_{idx}"
        row["_split"] = _first(row, "split") or patient_split(row["_case_id"])
        if not row.get("age_group"):
            row["age_group"] = age_group_from_age(row.get("age"))

    target_col = args.target
    exclude = {
        "patient_id",
        "index_date",
        "split",
        "_case_id",
        "_split",
        "trajectory_state",
        "trajectory_confidence",
        "risk_horizon_days",
        "age_group",
        "sex",
        "race",
    }
    exclude.update(key for key in rows[0].keys() if key.startswith("target_") or key.startswith("weak_"))
    feature_columns = numeric_feature_columns(rows, exclude)
    result = fit_logistic_classifier(
        rows=rows,
        target_col=target_col,
        split_col="_split",
        feature_columns=feature_columns,
        deps=deps,
    )

    renal_probabilities = positive_class_probabilities(result, positive_class="1")
    prediction_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        source_population = {
            "age_group": _valid_age_group(row.get("age_group")),
            "cohort": "synthetic longitudinal SLE simulator",
            "source": "synthetic",
            "transfer_warning": "Synthetic data demonstrates pipeline behavior only; it is not clinical validation.",
        }
        trajectory = trajectory_from_renal_flare_probability(
            renal_probabilities[idx],
            horizon_days=int(float(row.get("risk_horizon_days") or 90)),
            model_version="synthetic_renal_flare_logreg_v0",
            source_population=source_population,
        )
        prediction_rows.append({
            "case_id": row["_case_id"],
            "index_date": row.get("index_date", ""),
            "split": row["_split"],
            "source": "synthetic_sle",
            "age": row.get("age", ""),
            "age_group": row.get("age_group", "unknown"),
            "true_renal_flare_90d": row.get(target_col, ""),
            "predicted_renal_flare_90d": result["predictions"][idx],
            "prob_renal_flare_90d": renal_probabilities[idx],
            "T_trajectory_json": json.dumps(trajectory, ensure_ascii=False),
        })

    eval_indices = result["eval_indices"]
    y_true = [int(float(rows[i][target_col])) for i in eval_indices]
    y_score = [renal_probabilities[i] for i in eval_indices]
    metrics = {
        **result["metrics"],
        "task": "synthetic_renal_flare_trajectory",
        "source": "synthetic_sle",
        "source_age_group": "derived_from_age_column",
        "population_note": "Synthetic rows are only an engineering demo. Use age_group to keep pediatric/adult analyses separated.",
        "feature_columns": feature_columns,
        "subgroup_metrics": binary_subgroup_metrics(rows, eval_indices, y_true, y_score, "age_group"),
    }
    write_training_outputs(args.out_dir, "synthetic_renal_logreg", result, metrics, prediction_rows)
    return metrics


def run_gse65391(args: argparse.Namespace) -> dict[str, Any]:
    deps = require_ml_deps()
    try:
        import pandas as pd
    except Exception as exc:
        raise SystemExit(f"{ML_INSTALL_HINT}\nOriginal error: {exc}") from exc

    df = pd.read_pickle(args.input)
    gene_columns = [column for column in df.columns if str(column).startswith("ILMN_")]
    if not gene_columns:
        raise SystemExit("No ILMN_* gene-expression columns found in the GSE65391 input.")
    required = {"subject", "preflare_bool"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"GSE65391 input missing required columns: {missing}")

    rows = df.reset_index().rename(columns={"index": "sample_index"}).to_dict("records")
    for row in rows:
        row["_case_id"] = _first(row, "baseline_gsm_id", "sample_index")
        row["_split"] = patient_split(str(row.get("subject", "")))
        row["_target_preflare"] = str(int(float(row["preflare_bool"])))
        row["source_age_group"] = GSE65391_PEDIATRIC_POPULATION["age_group"]
        row["age_group"] = age_group_from_age(row.get("age"))

    train_indices = [idx for idx, row in enumerate(rows) if row["_split"] == "train"]
    eval_indices = [idx for idx, row in enumerate(rows) if row["_split"] != "train"]
    if not train_indices or not eval_indices:
        raise SystemExit("GSE65391 subject-level split produced an empty train or eval split.")

    np = deps["np"]
    X = build_matrix(rows, gene_columns, np)
    y = np.array([int(row["_target_preflare"]) for row in rows])
    if len(set(y[train_indices].tolist())) < 2:
        raise SystemExit("GSE65391 training split contains fewer than two target classes.")

    prefilter_k = min(args.prefilter_k, len(gene_columns))
    model = deps["Pipeline"]([
        ("imputer", deps["SimpleImputer"](strategy="median")),
        ("variance", deps["VarianceThreshold"](threshold=args.variance_threshold)),
        ("anova", deps["SelectKBest"](score_func=deps["f_classif"], k=prefilter_k)),
        ("scaler", deps["StandardScaler"]()),
        ("classifier", deps["LogisticRegression"](max_iter=5000, class_weight="balanced")),
    ])
    model.fit(X[train_indices], y[train_indices])
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= args.threshold).astype(int)

    y_eval = y[eval_indices]
    p_eval = probabilities[eval_indices]
    pred_eval = predictions[eval_indices]
    metrics = {
        "model_type": "logistic_regression_anova_gene_expression",
        "task": "gse65391_pediatric_preflare_90d",
        "source": "gse65391",
        "source_age_group": GSE65391_PEDIATRIC_POPULATION["age_group"],
        "population_note": "GSE65391 is pediatric/pediatric-onset SLE gene-expression flare prediction; do not present this as adult SLE validation.",
        "n_rows": len(rows),
        "n_train": len(train_indices),
        "n_eval": len(eval_indices),
        "eval_split": "val+test",
        "positives_eval": int(y_eval.sum()),
        "n_gene_features": len(gene_columns),
        "prefilter_k": prefilter_k,
        "threshold": args.threshold,
        "accuracy": float(deps["accuracy_score"](y_eval, pred_eval)),
        "balanced_accuracy": float(deps["balanced_accuracy_score"](y_eval, pred_eval)),
        "macro_f1": float(deps["f1_score"](y_eval, pred_eval, average="macro", zero_division=0)),
        "auroc": float(deps["roc_auc_score"](y_eval, p_eval)) if len(set(y_eval.tolist())) == 2 else None,
        "auprc": float(deps["average_precision_score"](y_eval, p_eval)) if y_eval.sum() > 0 else None,
        "brier": float(deps["brier_score_loss"](y_eval, p_eval)),
        "subgroup_metrics": binary_subgroup_metrics(rows, eval_indices, y_eval.tolist(), p_eval.tolist(), "source_age_group"),
    }

    prediction_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        trajectory = trajectory_from_flare_probability(
            probabilities[idx],
            horizon_days=args.horizon_days,
            model_version="gse65391_anova_logreg_v0",
            source_population=GSE65391_PEDIATRIC_POPULATION,
        )
        prediction_rows.append({
            "case_id": row["_case_id"],
            "patient_id": row.get("subject", ""),
            "visit_id": row.get("baseline_gsm_id", row.get("sample_index", "")),
            "split": row["_split"],
            "source": "gse65391",
            "source_age_group": row["source_age_group"],
            "age": row.get("age", ""),
            "age_group_from_value": row.get("age_group", "unknown"),
            "true_preflare_90d": row["_target_preflare"],
            "predicted_preflare_90d": int(predictions[idx]),
            "flare_probability": float(probabilities[idx]),
            "trajectory_state": trajectory["trajectory_state"],
            "T_trajectory_json": json.dumps(trajectory, ensure_ascii=False),
        })

    result = {
        "model": model,
        "feature_columns": gene_columns,
        "classes": ["0", "1"],
        "predictions": [str(int(value)) for value in predictions.tolist()],
        "probabilities": [[float(1.0 - p), float(p)] for p in probabilities.tolist()],
        "train_indices": train_indices,
        "eval_indices": eval_indices,
        "metrics": metrics,
    }
    write_training_outputs(args.out_dir, "gse65391_preflare_logreg", result, metrics, prediction_rows)
    return metrics


def fit_logistic_classifier(
    *,
    rows: list[dict[str, Any]],
    target_col: str,
    split_col: str,
    feature_columns: list[str],
    deps: dict[str, Any],
) -> dict[str, Any]:
    np = deps["np"]
    if not rows:
        raise SystemExit("No rows were provided for training.")
    if not feature_columns:
        raise SystemExit("No numeric feature columns were available for training.")

    X = build_matrix(rows, feature_columns, np)
    y = np.array([int(float(row[target_col])) for row in rows])
    train_indices = [idx for idx, row in enumerate(rows) if row.get(split_col) == "train"]
    eval_split = "test"
    eval_indices = [idx for idx, row in enumerate(rows) if row.get(split_col) == "test"]
    if not eval_indices:
        eval_split = "val"
        eval_indices = [idx for idx, row in enumerate(rows) if row.get(split_col) == "val"]
    if not train_indices:
        train_indices = [idx for idx in range(len(rows)) if idx not in eval_indices]
    if not eval_indices:
        eval_split = "train"
        eval_indices = train_indices
    if len(set(y[train_indices].tolist())) < 2:
        raise SystemExit("Training split contains fewer than two target classes; add more rows or change the split.")

    model = deps["Pipeline"]([
        ("imputer", deps["SimpleImputer"](strategy="median")),
        ("scaler", deps["StandardScaler"]()),
        ("classifier", deps["LogisticRegression"](max_iter=2000, class_weight="balanced")),
    ])
    model.fit(X[train_indices], y[train_indices])

    predictions = model.predict(X).tolist()
    probabilities = model.predict_proba(X).tolist()
    classes = [str(value) for value in model.named_steps["classifier"].classes_.tolist()]
    y_eval = y[eval_indices].tolist()
    pred_eval = [predictions[idx] for idx in eval_indices]

    metrics = {
        "model_type": "logistic_regression",
        "n_rows": len(rows),
        "n_train": len(train_indices),
        "n_eval": len(eval_indices),
        "eval_split": eval_split,
        "classes": classes,
        "accuracy": float(deps["accuracy_score"](y_eval, pred_eval)),
        "balanced_accuracy": float(deps["balanced_accuracy_score"](y_eval, pred_eval)),
        "macro_f1": float(deps["f1_score"](y_eval, pred_eval, average="macro", zero_division=0)),
    }
    if len(classes) == 2:
        pos_scores = positive_class_probabilities(
            {"classes": classes, "probabilities": probabilities},
            positive_class="1" if "1" in classes else classes[-1],
        )
        y_binary = [1 if str(value) == ("1" if "1" in classes else classes[-1]) else 0 for value in y_eval]
        eval_scores = [pos_scores[idx] for idx in eval_indices]
        metrics.update({
            "auroc": auroc(y_binary, eval_scores),
            "auprc": auprc(y_binary, eval_scores),
            "brier": brier_score(y_binary, eval_scores),
        })

    return {
        "model": model,
        "feature_columns": feature_columns,
        "classes": classes,
        "predictions": [str(value) for value in predictions],
        "probabilities": probabilities,
        "train_indices": train_indices,
        "eval_indices": eval_indices,
        "metrics": metrics,
    }


def write_training_outputs(
    out_dir: Path,
    model_name: str,
    result: dict[str, Any],
    metrics: dict[str, Any],
    prediction_rows: list[dict[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{model_name}.pkl"
    with model_path.open("wb") as fh:
        pickle.dump({
            "model": result["model"],
            "feature_columns": result["feature_columns"],
            "classes": result["classes"],
            "metrics": metrics,
        }, fh)
    metrics["model_path"] = str(model_path)
    write_json(out_dir / f"{model_name}.metrics.json", metrics)
    write_csv_rows(out_dir / f"{model_name}.predictions.csv", prediction_rows)


def numeric_feature_columns(rows: list[dict[str, Any]], exclude: set[str]) -> list[str]:
    keys = sorted(set().union(*(row.keys() for row in rows)) - exclude)
    feature_columns: list[str] = []
    for key in keys:
        if any(_as_float(row.get(key)) is not None for row in rows):
            feature_columns.append(key)
    return feature_columns


def build_matrix(rows: list[dict[str, Any]], feature_columns: list[str], np: Any) -> Any:
    matrix = []
    for row in rows:
        matrix.append([
            _as_float(row.get(column)) if _as_float(row.get(column)) is not None else np.nan
            for column in feature_columns
        ])
    return np.array(matrix, dtype=float)


def positive_class_probabilities(result: dict[str, Any], positive_class: str) -> list[float]:
    classes = [str(value) for value in result["classes"]]
    class_idx = classes.index(positive_class) if positive_class in classes else len(classes) - 1
    return [float(row[class_idx]) for row in result["probabilities"]]


def binary_subgroup_metrics(
    rows: list[dict[str, Any]],
    eval_indices: list[int],
    y_true: list[int],
    y_score: list[float],
    group_key: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for local_idx, row_idx in enumerate(eval_indices):
        group = str(rows[row_idx].get(group_key) or "unknown")
        grouped[group].append((y_true[local_idx], y_score[local_idx]))

    out: dict[str, dict[str, Any]] = {}
    for group, pairs in sorted(grouped.items()):
        y = [pair[0] for pair in pairs]
        s = [pair[1] for pair in pairs]
        out[group] = {
            "n": len(y),
            "positives": sum(y),
            "auroc": auroc(y, s),
            "auprc": auprc(y, s),
            "brier": brier_score(y, s) if y else None,
        }
    return out


def _probability_columns(prefix: str, classes: list[str], probabilities: list[float]) -> dict[str, float]:
    return {f"{prefix}_{label}": float(probabilities[idx]) for idx, label in enumerate(classes)}


def _fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    keys = set().union(*(row.keys() for row in rows))
    preferred = [
        "case_id",
        "patient_id",
        "index_date",
        "split",
        "source",
        "source_age_group",
        "age",
        "age_group",
        "diagnosis",
    ]
    return [key for key in preferred if key in keys] + sorted(keys - set(preferred))


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def _severity_class(value: Any) -> int:
    text = str(value or "").strip().lower()
    if text in {"mild", "low", "inactive", "0"}:
        return 0
    if text in {"moderate", "medium", "1"}:
        return 1
    if text in {"severe", "high", "2", "3"}:
        return 2
    parsed = _as_float(value)
    return int(parsed) if parsed is not None else 0


def _is_sle_diagnosis(value: str) -> bool:
    text = str(value or "").strip().lower()
    return text == "sle" or "lupus" in text or "systemic lupus erythematosus" in text


def _valid_age_group(value: Any) -> str:
    text = str(value or "unknown").strip().lower()
    return text if text in {"pediatric", "adult", "mixed", "unknown"} else "unknown"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train baseline SLE/host-report models from downloaded public-demo datasets.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    severity = subparsers.add_parser("severity", help="Train single-visit Kaggle SLE severity baseline.")
    severity.add_argument("--input", type=Path, required=True)
    severity.add_argument("--out-dir", type=Path, default=Path("build/training/kaggle_sle_severity"))
    severity.set_defaults(func=run_severity)

    autoimmune = subparsers.add_parser("autoimmune", help="Train static SLE-vs-non-SLE classifier on Kaggle autoimmune data.")
    autoimmune.add_argument("--input", type=Path, required=True)
    autoimmune.add_argument("--out-dir", type=Path, default=Path("build/training/kaggle_autoimmune"))
    autoimmune.set_defaults(func=run_autoimmune)

    synthetic = subparsers.add_parser("synthetic-renal", help="Train renal flare trajectory baseline on generated feature rows.")
    synthetic.add_argument("--features", type=Path, required=True)
    synthetic.add_argument("--target", default="target_renal_flare_90d")
    synthetic.add_argument("--out-dir", type=Path, default=Path("build/training/synthetic_renal"))
    synthetic.set_defaults(func=run_synthetic_renal)

    gse = subparsers.add_parser("gse65391", help="Train a fast pediatric GSE65391 pre-flare gene-expression baseline.")
    gse.add_argument("--input", type=Path, required=True, help="Path to lupus_final_df.pkl")
    gse.add_argument("--out-dir", type=Path, default=Path("build/training/gse65391"))
    gse.add_argument("--prefilter-k", type=int, default=300)
    gse.add_argument("--variance-threshold", type=float, default=1e-5)
    gse.add_argument("--threshold", type=float, default=0.50)
    gse.add_argument("--horizon-days", type=int, default=90)
    gse.set_defaults(func=run_gse65391)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    metrics = args.func(args)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
