from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from train_pubmed_trajectory_baseline import build_structured_features, load_dataset


TASKS = {
    "infection": {
        "positive_label": "infection_mimic_or_overlap",
        "probability_key": "infection_overlap",
        "model_version": "pubmed300_structured_infection_logreg_v0",
    },
    "severe": {
        "positive_label": "severe_organ_threatening_flare",
        "probability_key": "severe_organ_threatening_flare",
        "model_version": "pubmed300_structured_severe_logreg_v0",
    },
}

ML_INSTALL_HINT = """ML dependencies are not usable in this Python environment.

Run from the repo root inside the project virtual environment:

  .\\.venv\\Scripts\\Activate.ps1
  pip install -r requirements-ml.txt
"""


def require_ml_deps() -> dict[str, Any]:
    try:
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            balanced_accuracy_score,
            brier_score_loss,
            f1_score,
            roc_auc_score,
        )
    except Exception as exc:
        raise SystemExit(f"{ML_INSTALL_HINT}\nOriginal error: {exc}") from exc
    return {
        "DictVectorizer": DictVectorizer,
        "LogisticRegression": LogisticRegression,
        "accuracy_score": accuracy_score,
        "average_precision_score": average_precision_score,
        "balanced_accuracy_score": balanced_accuracy_score,
        "brier_score_loss": brier_score_loss,
        "f1_score": f1_score,
        "roc_auc_score": roc_auc_score,
    }


def train_binary_models(args: argparse.Namespace) -> dict[str, Any]:
    deps = require_ml_deps()
    train_rows_all = load_dataset(args.train_dir)
    test_rows = load_dataset(args.test_dir) if args.test_dir else []
    excluded_pmids: set[str] = set()
    if args.exclude_test_pmids_from_train and test_rows:
        excluded_pmids = {row["pmid"] for row in test_rows}
    train_rows = [row for row in train_rows_all if row["pmid"] not in excluded_pmids]
    if args.dev_fraction > 0 and not test_rows:
        train_rows, test_rows = split_train_dev(train_rows, args.dev_fraction)
    elif not test_rows:
        test_rows = train_rows

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "task_family": "pubmed_structured_binary_risk",
        "source": "PubMed300 weak/semi-curated SLE case reports",
        "n_train_all": len(train_rows_all),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "excluded_overlap_pmids": len(excluded_pmids),
        "models": {},
        "caveat": "Binary PubMed models use weak/semi-curated case-report labels, not real-world clinical outcomes.",
    }
    tasks = args.tasks or list(TASKS)
    for task_name in tasks:
        spec = TASKS[task_name]
        result = fit_task(task_name, spec, train_rows, test_rows, deps, args)
        summary["models"][task_name] = result["metrics"]
        write_task_outputs(task_name, spec, result, train_rows, test_rows, args.out_dir)

    write_json(args.out_dir / "pubmed_binary_risk_training_summary.json", summary)
    write_summary_md(args.out_dir / "pubmed_binary_risk_training_summary.md", summary)
    return summary


def fit_task(
    task_name: str,
    spec: dict[str, str],
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    deps: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    vectorizer = deps["DictVectorizer"](sparse=True)
    X_train = vectorizer.fit_transform([build_structured_features(row["case"], profile="host") for row in train_rows])
    X_test = vectorizer.transform([build_structured_features(row["case"], profile="host") for row in test_rows])
    y_train = [1 if row["label"] == spec["positive_label"] else 0 for row in train_rows]
    y_test = [1 if row["label"] == spec["positive_label"] else 0 for row in test_rows]
    if len(set(y_train)) < 2:
        raise SystemExit(f"Task {task_name} training split contains fewer than two classes.")

    model = deps["LogisticRegression"](max_iter=args.max_iter, class_weight="balanced")
    model.fit(X_train, y_train)
    probabilities = [float(row[1]) for row in model.predict_proba(X_test).tolist()]
    predictions = [1 if value >= args.threshold else 0 for value in probabilities]
    metrics = {
        "model_type": "host_safe_structured_logreg_binary",
        "task": task_name,
        "positive_label": spec["positive_label"],
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "train_positive": int(sum(y_train)),
        "test_positive": int(sum(y_test)),
        "positive_rate_train": float(sum(y_train) / len(y_train)),
        "positive_rate_test": float(sum(y_test) / len(y_test)),
        "accuracy": float(deps["accuracy_score"](y_test, predictions)),
        "balanced_accuracy": float(deps["balanced_accuracy_score"](y_test, predictions)),
        "macro_f1": float(deps["f1_score"](y_test, predictions, average="macro", zero_division=0)),
        "auroc": float(deps["roc_auc_score"](y_test, probabilities)) if len(set(y_test)) == 2 else None,
        "auprc": float(deps["average_precision_score"](y_test, probabilities)) if sum(y_test) > 0 else None,
        "brier": float(deps["brier_score_loss"](y_test, probabilities)),
        "subgroup_metrics": {
            "age_group": subgroup_counts(test_rows, y_test, predictions, "age_group"),
            "source_tier": subgroup_counts(test_rows, y_test, predictions, "source_tier"),
        },
    }
    return {
        "model": model,
        "vectorizer": vectorizer,
        "classes": ["0", "1"],
        "probabilities": probabilities,
        "predictions": predictions,
        "metrics": metrics,
    }


def write_task_outputs(
    task_name: str,
    spec: dict[str, str],
    result: dict[str, Any],
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    prefix = f"pubmed_structured_{task_name}_binary_logreg"
    model_path = out_dir / f"{prefix}.pkl"
    artifact = {
        "model": result["model"],
        "vectorizer": result["vectorizer"],
        "classes": result["classes"],
        "task": task_name,
        "positive_label": spec["positive_label"],
        "metrics": result["metrics"],
    }
    with model_path.open("wb") as fh:
        pickle.dump(artifact, fh)
    metrics = dict(result["metrics"])
    metrics["model_path"] = str(model_path)
    write_json(out_dir / f"{prefix}.metrics.json", metrics)

    prediction_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(test_rows):
        probability = result["probabilities"][idx]
        prediction_rows.append({
            "case_id": row["case_id"],
            "pmid": row["pmid"],
            "age": row["case"].get("age", ""),
            "age_group": row["age_group"],
            "source_tier": row["source_tier"],
            "true_label": int(row["label"] == spec["positive_label"]),
            "true_trajectory_state": row["label"],
            "predicted_label": result["predictions"][idx],
            "probability": f"{probability:.6f}",
            "title": (row["case"].get("_source") or {}).get("title", ""),
            "T_trajectory_json": json.dumps(binary_trajectory(task_name, spec, probability), ensure_ascii=False),
        })
    write_csv_rows(out_dir / f"{prefix}.predictions.csv", prediction_rows)


def binary_trajectory(task_name: str, spec: dict[str, str], probability: float) -> dict[str, Any]:
    return {
        "disease": "SLE",
        "trajectory_state": spec["positive_label"] if probability >= 0.50 else "binary_risk_not_high",
        "confidence": "high" if probability >= 0.70 else ("moderate" if probability >= 0.45 else "low"),
        "risk_probabilities": {spec["probability_key"]: round(float(probability), 6)},
        "evidence": [{
            "type": "model",
            "finding": f"{task_name} binary risk probability {probability:.3f}",
            "clinical_meaning": "PubMed weak-label binary risk classifier",
            "value_summary": f"{probability:.3f}",
        }],
        "missing_evidence": [
            "PubMed case-report labels are weak/semi-curated",
            "external testing is required before clinical interpretation",
        ],
        "do_not_say": [
            "do not present this binary model as clinically validated prediction",
            "do not recommend medication dose changes directly",
        ],
        "model_version": spec["model_version"],
    }


def split_train_dev(rows: list[dict[str, Any]], dev_fraction: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    train: list[dict[str, Any]] = []
    dev: list[dict[str, Any]] = []
    for label_rows in by_label.values():
        label_rows = sorted(label_rows, key=lambda row: row["pmid"])
        n_dev = max(1, int(round(len(label_rows) * dev_fraction)))
        dev.extend(label_rows[:n_dev])
        train.extend(label_rows[n_dev:])
    return train, dev


def subgroup_counts(rows: list[dict[str, Any]], y_true: list[int], y_pred: list[int], key: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        grouped[str(row.get(key) or "unknown")].append(idx)
    return {
        group: {
            "n": len(indices),
            "positives": int(sum(y_true[idx] for idx in indices)),
            "predicted_positive": int(sum(y_pred[idx] for idx in indices)),
        }
        for group, indices in sorted(grouped.items())
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames_for(rows)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fieldnames_for(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    preferred = [
        "case_id",
        "pmid",
        "age",
        "age_group",
        "source_tier",
        "true_label",
        "true_trajectory_state",
        "predicted_label",
        "probability",
        "title",
        "T_trajectory_json",
    ]
    keys = set().union(*(row.keys() for row in rows))
    return [key for key in preferred if key in keys] + sorted(keys - set(preferred))


def write_summary_md(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# PubMed Binary Risk Training Summary",
        "",
        f"- train rows: `{summary['n_train']}`",
        f"- test rows: `{summary['n_test']}`",
        "",
        "| task | positives train | positives test | AUROC | AUPRC | Brier | macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, metrics in summary["models"].items():
        lines.append(
            f"| `{task}` | {metrics['train_positive']} | {metrics['test_positive']} | "
            f"{fmt(metrics['auroc'])} | {fmt(metrics['auprc'])} | {fmt(metrics['brier'])} | {fmt(metrics['macro_f1'])} |"
        )
    lines.extend(["", summary["caveat"], ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def fmt(value: Any) -> str:
    return "NA" if value is None else f"{float(value):.4f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PubMed host-safe binary SLE risk models.")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("build/training/pubmed_binary_risk"))
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    parser.add_argument("--exclude-test-pmids-from-train", action="store_true")
    parser.add_argument("--dev-fraction", type=float, default=0.0)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--max-iter", type=int, default=5000)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    summary = train_binary_models(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
