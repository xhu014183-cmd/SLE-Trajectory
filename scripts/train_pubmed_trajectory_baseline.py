from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


STATE_LABELS = [
    "infection_mimic_or_overlap",
    "non_renal_flare_likely",
    "remission_or_low_activity",
    "renal_flare_suspected",
    "serologic_activity",
    "severe_organ_threatening_flare",
    "treatment_response_or_remission",
]

MODEL_SPECS = ("text", "structured", "structured_runtime", "hybrid")

ML_INSTALL_HINT = """ML dependencies are not usable in this Python environment.

Run from the repo root inside the project virtual environment:

  .\\.venv\\Scripts\\Activate.ps1
  pip install -r requirements-ml.txt

Then rerun this script.
"""


def require_ml_deps() -> dict[str, Any]:
    try:
        import numpy as np
        from scipy import sparse
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
        )
        from sklearn.preprocessing import LabelEncoder
    except Exception as exc:
        raise SystemExit(f"{ML_INSTALL_HINT}\nOriginal error: {exc}") from exc

    return {
        "np": np,
        "sparse": sparse,
        "DictVectorizer": DictVectorizer,
        "TfidfVectorizer": TfidfVectorizer,
        "LogisticRegression": LogisticRegression,
        "LabelEncoder": LabelEncoder,
        "accuracy_score": accuracy_score,
        "balanced_accuracy_score": balanced_accuracy_score,
        "classification_report": classification_report,
        "confusion_matrix": confusion_matrix,
        "f1_score": f1_score,
    }


def load_dataset(data_dir: Path) -> list[dict[str, Any]]:
    case_dir = data_dir / "cases"
    state_dir = data_dir / "states"
    if not case_dir.is_dir():
        raise SystemExit(f"Missing cases directory: {case_dir}")
    if not state_dir.is_dir():
        raise SystemExit(f"Missing states directory: {state_dir}")

    rows: list[dict[str, Any]] = []
    for case_path in sorted(case_dir.glob("*.json")):
        case_id = case_path.stem
        state_path = state_dir / f"{case_id}.state.json"
        if not state_path.is_file():
            raise SystemExit(f"Missing state file for {case_id}: {state_path}")
        case = read_json(case_path)
        state = read_json(state_path)
        label = str(state.get("trajectory_state") or "").strip()
        if not label:
            raise SystemExit(f"Missing trajectory_state in {state_path}")
        rows.append({
            "case_id": case_id,
            "pmid": str((case.get("_source") or {}).get("pmid") or case_id.replace("PMID_", "")),
            "case_path": str(case_path),
            "state_path": str(state_path),
            "case": case,
            "state": state,
            "label": label,
            "age_group": age_group(case.get("age")),
            "source_tier": str((case.get("_source") or {}).get("full_text_tier") or "unknown"),
        })
    return rows


def train_models(args: argparse.Namespace) -> dict[str, Any]:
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

    if not train_rows:
        raise SystemExit("No training rows remain after overlap exclusion.")
    if not test_rows:
        raise SystemExit("No test/dev rows available for evaluation.")

    train_labels = [row["label"] for row in train_rows]
    test_labels = [row["label"] for row in test_rows]
    unseen = sorted(set(test_labels) - set(train_labels))
    if unseen:
        raise SystemExit(f"Test labels not present in training split: {unseen}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset_summary = {
        "task": "pubmed_case_report_sle_trajectory_state",
        "source": "pubmed_sle_case_reports",
        "train_dir": str(args.train_dir),
        "test_dir": str(args.test_dir) if args.test_dir else "",
        "n_train_all": len(train_rows_all),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "excluded_overlap_pmids": len(excluded_pmids),
        "train_label_counts": dict(Counter(train_labels)),
        "test_label_counts": dict(Counter(test_labels)),
        "train_source_tiers": dict(Counter(row["source_tier"] for row in train_rows)),
        "test_source_tiers": dict(Counter(row["source_tier"] for row in test_rows)),
        "train_age_groups": dict(Counter(row["age_group"] for row in train_rows)),
        "test_age_groups": dict(Counter(row["age_group"] for row in test_rows)),
        "caveat": (
            "This is a PubMed case-report trajectory classifier trained on weak/semi-curated labels. "
            "It is not a real-world clinical longitudinal prediction model."
        ),
    }
    write_json(args.out_dir / "pubmed_trajectory_dataset_summary.json", dataset_summary)

    results: dict[str, Any] = {"dataset": dataset_summary, "models": {}}
    for model_kind in args.models:
        for algorithm in args.algorithms:
            result = fit_one_model(model_kind, algorithm, train_rows, test_rows, deps, args)
            results["models"][f"{model_kind}_{algorithm}"] = result["metrics"]
            write_model_outputs(model_kind, result, train_rows, test_rows, args.out_dir)

    write_json(args.out_dir / "pubmed_trajectory_training_summary.json", results)
    write_summary_markdown(args.out_dir / "pubmed_trajectory_training_summary.md", results)
    return results


def fit_one_model(
    model_kind: str,
    algorithm: str,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    deps: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    if model_kind not in MODEL_SPECS:
        raise SystemExit(f"Unknown model kind: {model_kind}")

    train_texts = [build_text(row["case"]) for row in train_rows]
    test_texts = [build_text(row["case"]) for row in test_rows]
    structured_profile = "host" if model_kind == "structured_runtime" else "pubmed"
    train_dicts = [build_structured_features(row["case"], profile=structured_profile) for row in train_rows]
    test_dicts = [build_structured_features(row["case"], profile=structured_profile) for row in test_rows]
    y_train = [row["label"] for row in train_rows]
    y_test = [row["label"] for row in test_rows]

    vectorizers: dict[str, Any] = {}
    if model_kind in {"text", "hybrid"}:
        text_vectorizer = deps["TfidfVectorizer"](
            lowercase=True,
            ngram_range=(1, 2),
            min_df=args.text_min_df,
            max_features=args.text_max_features,
            token_pattern=r"(?u)\b[^\W_][^\W_]+\b",
        )
        X_train_text = text_vectorizer.fit_transform(train_texts)
        X_test_text = text_vectorizer.transform(test_texts)
        vectorizers["text"] = text_vectorizer
    else:
        X_train_text = X_test_text = None

    if model_kind in {"structured", "structured_runtime", "hybrid"}:
        dict_vectorizer = deps["DictVectorizer"](sparse=True)
        X_train_structured = dict_vectorizer.fit_transform(train_dicts)
        X_test_structured = dict_vectorizer.transform(test_dicts)
        vectorizers["structured"] = dict_vectorizer
    else:
        X_train_structured = X_test_structured = None

    if model_kind == "text":
        X_train = X_train_text
        X_test = X_test_text
    elif model_kind in {"structured", "structured_runtime"}:
        X_train = X_train_structured
        X_test = X_test_structured
    else:
        X_train = deps["sparse"].hstack([X_train_text, X_train_structured], format="csr")
        X_test = deps["sparse"].hstack([X_test_text, X_test_structured], format="csr")

    classifier, predictions, probabilities, classes, label_encoder = fit_classifier(
        algorithm,
        X_train,
        X_test,
        y_train,
        deps,
        args,
    )
    labels_for_report = sorted(set(y_train) | set(y_test), key=label_sort_key)

    metrics = build_metrics(
        model_kind=model_kind,
        algorithm=algorithm,
        y_true=y_test,
        y_pred=predictions,
        probabilities=probabilities,
        classes=classes,
        rows=test_rows,
        labels_for_report=labels_for_report,
        deps=deps,
    )
    return {
        "model_kind": model_kind,
        "algorithm": algorithm,
        "classifier": classifier,
        "vectorizers": vectorizers,
        "label_encoder": label_encoder,
        "classes": classes,
        "metrics": metrics,
        "predictions": predictions,
        "probabilities": probabilities,
        "labels_for_report": labels_for_report,
    }


def fit_classifier(
    algorithm: str,
    X_train: Any,
    X_test: Any,
    y_train: list[str],
    deps: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[Any, list[str], list[list[float]], list[str], Any | None]:
    if algorithm == "logreg":
        classifier = deps["LogisticRegression"](
            max_iter=args.max_iter,
            class_weight="balanced",
            solver="lbfgs",
        )
        classifier.fit(X_train, y_train)
        predictions = [str(item) for item in classifier.predict(X_test).tolist()]
        probabilities = classifier.predict_proba(X_test).tolist()
        classes = [str(item) for item in classifier.classes_.tolist()]
        return classifier, predictions, probabilities, classes, None

    if algorithm == "xgboost":
        try:
            from xgboost import XGBClassifier
        except Exception as exc:
            raise SystemExit(f"{ML_INSTALL_HINT}\nOriginal error: {exc}") from exc

        label_encoder = deps["LabelEncoder"]()
        y_encoded = label_encoder.fit_transform(y_train)
        counts = Counter(y_encoded.tolist())
        sample_weight = [
            len(y_encoded) / (len(counts) * counts[int(encoded_label)])
            for encoded_label in y_encoded
        ]
        classifier = XGBClassifier(
            objective="multi:softprob",
            num_class=len(label_encoder.classes_),
            n_estimators=args.xgb_estimators,
            max_depth=args.xgb_max_depth,
            learning_rate=args.xgb_learning_rate,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="mlogloss",
            random_state=args.random_state,
            n_jobs=1,
        )
        classifier.fit(X_train, y_encoded, sample_weight=sample_weight)
        pred_encoded = classifier.predict(X_test)
        predictions = [str(item) for item in label_encoder.inverse_transform(pred_encoded).tolist()]
        probabilities = classifier.predict_proba(X_test).tolist()
        classes = [str(item) for item in label_encoder.classes_.tolist()]
        return classifier, predictions, probabilities, classes, label_encoder

    raise SystemExit(f"Unknown algorithm: {algorithm}")


def build_metrics(
    *,
    model_kind: str,
    algorithm: str,
    y_true: list[str],
    y_pred: list[str],
    probabilities: list[list[float]],
    classes: list[str],
    rows: list[dict[str, Any]],
    labels_for_report: list[str],
    deps: dict[str, Any],
) -> dict[str, Any]:
    report = deps["classification_report"](
        y_true,
        y_pred,
        labels=labels_for_report,
        output_dict=True,
        zero_division=0,
    )
    matrix = deps["confusion_matrix"](y_true, y_pred, labels=labels_for_report)
    return {
        "model_type": _model_type_name(model_kind, algorithm),
        "algorithm": algorithm,
        "task": "pubmed_case_report_sle_trajectory_state",
        "source": "pubmed_sle_case_reports",
        "n_eval": len(y_true),
        "classes": classes,
        "accuracy": float(deps["accuracy_score"](y_true, y_pred)),
        "balanced_accuracy": float(deps["balanced_accuracy_score"](y_true, y_pred)),
        "macro_f1": float(deps["f1_score"](y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(deps["f1_score"](y_true, y_pred, average="weighted", zero_division=0)),
        "per_label": report,
        "confusion_matrix": {
            true_label: {
                pred_label: int(matrix[row_idx, col_idx])
                for col_idx, pred_label in enumerate(labels_for_report)
            }
            for row_idx, true_label in enumerate(labels_for_report)
        },
        "subgroup_metrics": {
            "age_group": multiclass_subgroup_metrics(rows, y_true, y_pred, "age_group", deps),
            "source_tier": multiclass_subgroup_metrics(rows, y_true, y_pred, "source_tier", deps),
        },
        "probability_note": f"Top-class probabilities are uncalibrated {algorithm} probabilities.",
        "clinical_note": (
            "Use as an engineering PubMed case-report classifier only; do not report as validated "
            "clinical SLE deterioration prediction."
        ),
    }


def multiclass_subgroup_metrics(
    rows: list[dict[str, Any]],
    y_true: list[str],
    y_pred: list[str],
    key: str,
    deps: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        grouped[str(row.get(key) or "unknown")].append(idx)
    out: dict[str, dict[str, Any]] = {}
    for group, indices in sorted(grouped.items()):
        true_values = [y_true[idx] for idx in indices]
        pred_values = [y_pred[idx] for idx in indices]
        out[group] = {
            "n": len(indices),
            "label_counts": dict(Counter(true_values)),
            "accuracy": float(deps["accuracy_score"](true_values, pred_values)),
            "macro_f1": float(deps["f1_score"](true_values, pred_values, average="macro", zero_division=0)),
        }
    return out


def write_model_outputs(
    model_kind: str,
    result: dict[str, Any],
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    algorithm = result["algorithm"]
    prefix_kind = "structured" if model_kind == "structured_runtime" else model_kind
    prefix = f"pubmed_trajectory_{prefix_kind}_{algorithm}"
    model_path = out_dir / f"{prefix}.pkl"
    artifact = {
        "model": result["classifier"],
        "model_kind": model_kind,
        "algorithm": algorithm,
        "vectorizers": result["vectorizers"],
        "label_encoder": result.get("label_encoder"),
        "classes": result["classes"],
        "state_labels": STATE_LABELS,
        "metrics": result["metrics"],
        "feature_builders": {
            "text": "scripts.train_pubmed_trajectory_baseline.build_text",
            "structured": "scripts.train_pubmed_trajectory_baseline.build_structured_features",
        },
    }
    with model_path.open("wb") as fh:
        pickle.dump(artifact, fh)

    metrics = dict(result["metrics"])
    metrics["model_path"] = str(model_path)
    metrics["n_train"] = len(train_rows)
    metrics["train_label_counts"] = dict(Counter(row["label"] for row in train_rows))
    metrics["test_label_counts"] = dict(Counter(row["label"] for row in test_rows))
    write_json(out_dir / f"{prefix}.metrics.json", metrics)
    write_prediction_csv(out_dir / f"{prefix}.predictions.csv", result, test_rows)
    write_classification_report_md(out_dir / f"{prefix}.classification_report.md", model_kind, algorithm, metrics)


def write_prediction_csv(path: Path, result: dict[str, Any], test_rows: list[dict[str, Any]]) -> None:
    classes = result["classes"]
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(test_rows):
        probabilities = [float(value) for value in result["probabilities"][idx]]
        pred = result["predictions"][idx]
        top_probability = probabilities[classes.index(pred)] if pred in classes else max(probabilities)
        out = {
            "case_id": row["case_id"],
            "pmid": row["pmid"],
            "source_tier": row["source_tier"],
            "age": row["case"].get("age", ""),
            "age_group": row["age_group"],
            "true_trajectory_state": row["label"],
            "predicted_trajectory_state": pred,
            "top_probability": f"{top_probability:.6f}",
            "match": str(row["label"] == pred),
            "title": (row["case"].get("_source") or {}).get("title", ""),
            "T_trajectory_json": json.dumps(
                trajectory_from_prediction(pred, classes, probabilities, result["model_kind"], result["algorithm"]),
                ensure_ascii=False,
            ),
        }
        for class_idx, label in enumerate(classes):
            out[f"prob_{label}"] = f"{probabilities[class_idx]:.6f}"
        rows.append(out)
    write_csv_rows(path, rows)


def write_classification_report_md(path: Path, model_kind: str, algorithm: str, metrics: dict[str, Any]) -> None:
    per_label = metrics["per_label"]
    labels = [label for label in per_label if label not in {"accuracy", "macro avg", "weighted avg"}]
    lines = [
        f"# PubMed Trajectory {model_kind} {algorithm} Baseline",
        "",
        "## Metrics",
        "",
        f"- accuracy: `{metrics['accuracy']:.4f}`",
        f"- balanced_accuracy: `{metrics['balanced_accuracy']:.4f}`",
        f"- macro_f1: `{metrics['macro_f1']:.4f}`",
        f"- weighted_f1: `{metrics['weighted_f1']:.4f}`",
        "",
        "## Per Label",
        "",
        "| label | precision | recall | f1 | support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in labels:
        item = per_label[label]
        lines.append(
            f"| `{label}` | {item['precision']:.4f} | {item['recall']:.4f} | "
            f"{item['f1-score']:.4f} | {int(item['support'])} |"
        )
    lines.extend([
        "",
        "## Clinical Boundary",
        "",
        metrics["clinical_note"],
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_summary_markdown(path: Path, results: dict[str, Any]) -> None:
    dataset = results["dataset"]
    lines = [
        "# PubMed Trajectory Training Summary",
        "",
        "## Dataset",
        "",
        f"- train rows before exclusion: `{dataset['n_train_all']}`",
        f"- train rows used: `{dataset['n_train']}`",
        f"- test rows: `{dataset['n_test']}`",
        f"- excluded overlap PMIDs: `{dataset['excluded_overlap_pmids']}`",
        "",
        "## Model Comparison",
        "",
        "| model | accuracy | balanced_accuracy | macro_f1 | weighted_f1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_kind, metrics in results["models"].items():
        lines.append(
            f"| `{model_kind}` | {metrics['accuracy']:.4f} | {metrics['balanced_accuracy']:.4f} | "
            f"{metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} |"
        )
    lines.extend([
        "",
        "## Use Boundary",
        "",
        dataset["caveat"],
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def trajectory_from_prediction(
    predicted_state: str,
    classes: list[str],
    probabilities: list[float],
    model_kind: str,
    algorithm: str,
) -> dict[str, Any]:
    top_probability = probabilities[classes.index(predicted_state)] if predicted_state in classes else max(probabilities)
    if top_probability >= 0.70:
        confidence = "high"
    elif top_probability >= 0.45:
        confidence = "moderate"
    else:
        confidence = "low"
    return {
        "disease": "SLE",
        "trajectory_state": predicted_state,
        "confidence": confidence,
        "evidence": [{
            "type": "model",
            "finding": f"PubMed case-report classifier predicted {predicted_state}",
            "clinical_meaning": "model-estimated case-report trajectory state",
            "value_summary": f"top_probability={top_probability:.3f}",
        }],
        "contradicting_evidence": [],
        "missing_evidence": [
            "PubMed case reports are biased toward unusual or severe cases",
            "labels are weak/semi-curated and should not be treated as real-world clinical outcome labels",
            "this model does not replace longitudinal EHR validation",
        ],
        "infection_overlap": {"status": "unknown", "reason": ["use state-specific evidence and source text review"]},
        "differential": top_differential(classes, probabilities),
        "next_gate": [
            "compare with deterministic state_engine_v2 output",
            "manually review source text for infection overlap and severe organ signals",
            "keep pediatric and adult interpretations separated when age is available",
        ],
        "do_not_say": [
            "do not present this as validated real-world clinical deterioration prediction",
            "do not recommend medication dose changes directly",
            "do not ignore source-tier and pediatric/adult boundaries",
        ],
        "risk_probabilities": {
            label: round(float(probabilities[idx]), 6)
            for idx, label in enumerate(classes)
        },
        "model_version": f"pubmed300_{model_kind}_{algorithm}_v0",
    }


def top_differential(classes: list[str], probabilities: list[float]) -> list[dict[str, str]]:
    pairs = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)[:3]
    return [
        {
            "diagnosis": label,
            "likelihood": likelihood(float(probability)),
            "reason": f"model probability {float(probability):.3f}",
        }
        for label, probability in pairs
    ]


def likelihood(probability: float) -> str:
    if probability >= 0.70:
        return "high"
    if probability >= 0.45:
        return "moderate_to_high"
    if probability >= 0.25:
        return "moderate"
    return "low"


def build_text(case: dict[str, Any]) -> str:
    source = case.get("_source") or {}
    extraction = case.get("extraction") or {}
    pubmed = case.get("pubmed_assist") or {}
    parts: list[str] = [
        str(source.get("title") or ""),
        " ".join(str(item) for item in source.get("publication_types") or []),
        " ".join(str(item) for item in case.get("known_conditions") or []),
        " ".join(str(item) for item in extraction.get("source_sentences") or []),
        " ".join(str(item) for item in pubmed.get("mesh_terms") or []),
        " ".join(str(item) for item in pubmed.get("keywords") or []),
    ]
    return "\n".join(part for part in parts if part.strip())


def _model_type_name(model_kind: str, algorithm: str) -> str:
    if model_kind == "text":
        return f"tfidf_{algorithm}"
    if model_kind == "structured":
        return f"pubmed_assisted_structured_{algorithm}"
    if model_kind == "structured_runtime":
        return f"host_safe_structured_{algorithm}"
    return f"tfidf_pubmed_assisted_structured_{algorithm}"


def build_structured_features(case: dict[str, Any], *, profile: str = "pubmed") -> dict[str, Any]:
    source = case.get("_source") or {}
    features: dict[str, Any] = {
        "age": numeric_or_missing(case.get("age")),
        "age_missing": int(case.get("age") in (None, "")),
        f"age_group={age_group(case.get('age'))}": 1,
        f"sex={case.get('sex') or 'unknown'}": 1,
    }
    if profile == "pubmed":
        features[f"source_tier={source.get('full_text_tier') or 'unknown'}"] = 1
        features["publication_year"] = numeric_or_missing(source.get("publication_year"))
    add_bool_dict(features, "symptom", case.get("symptoms") or {})
    add_bool_dict(features, "infection", case.get("infection_evidence") or {})
    add_bool_dict(features, "urine_sediment", case.get("urine_sediment") or {})
    add_bool_dict(features, "renal_context", case.get("renal_context") or {})
    add_bool_dict(features, "qualitative", case.get("qualitative_evidence") or {})
    if profile == "pubmed":
        add_bool_dict(features, "pubmed_topic", ((case.get("pubmed_assist") or {}).get("pubmed_topic_flags") or {}))

    labs = case.get("labs") or {}
    for marker, series in labs.items():
        add_lab_features(features, marker, series)
    for marker in (
        "anti_dsDNA",
        "C3",
        "C4",
        "UPCR",
        "urine_protein_24h",
        "creatinine",
        "eGFR",
        "CRP",
        "PCT",
        "platelet",
        "albumin",
        "ESR",
        "Hb",
        "WBC",
        "lymphocyte",
    ):
        features.setdefault(f"lab_{marker}_count", 0)
        features.setdefault(f"lab_{marker}_missing", 1)
    return features


def add_bool_dict(features: dict[str, Any], prefix: str, values: dict[str, Any]) -> None:
    for key, value in values.items():
        if isinstance(value, bool):
            features[f"{prefix}_{key}"] = int(value)
        elif value in (None, ""):
            features[f"{prefix}_{key}_missing"] = 1
        elif isinstance(value, (int, float)):
            features[f"{prefix}_{key}"] = float(value)
        else:
            features[f"{prefix}_{key}={str(value).strip().lower()}"] = 1


def add_lab_features(features: dict[str, Any], marker: str, series: Any) -> None:
    if not isinstance(series, list):
        return
    numeric_items = []
    for item in series:
        if not isinstance(item, dict):
            continue
        value = to_float(item.get("value"))
        if value is None:
            continue
        numeric_items.append((str(item.get("date") or ""), value))
    numeric_items.sort(key=lambda item: item[0])
    count = len(numeric_items)
    features[f"lab_{marker}_count"] = count
    features[f"lab_{marker}_missing"] = int(count == 0)
    if not numeric_items:
        return
    latest = numeric_items[-1][1]
    features[f"lab_{marker}_latest"] = latest
    if count >= 2:
        previous = numeric_items[-2][1]
        features[f"lab_{marker}_delta"] = latest - previous
        if previous != 0:
            features[f"lab_{marker}_relative_change"] = (latest - previous) / abs(previous)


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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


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
        "source_tier",
        "age",
        "age_group",
        "true_trajectory_state",
        "predicted_trajectory_state",
        "top_probability",
        "match",
        "title",
        "T_trajectory_json",
    ]
    keys = set().union(*(row.keys() for row in rows))
    return [key for key in preferred if key in keys] + sorted(keys - set(preferred))


def label_sort_key(label: str) -> tuple[int, str]:
    try:
        return (STATE_LABELS.index(label), label)
    except ValueError:
        return (len(STATE_LABELS), label)


def age_group(value: Any) -> str:
    age = to_float(value)
    if age is None:
        return "unknown"
    return "pediatric" if age < 18 else "adult"


def numeric_or_missing(value: Any) -> float:
    parsed = to_float(value)
    return parsed if parsed is not None else 0.0


def to_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PubMed SLE trajectory case-report baselines.")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("build/training/pubmed_trajectory"))
    parser.add_argument("--models", nargs="+", choices=MODEL_SPECS, default=list(MODEL_SPECS))
    parser.add_argument("--algorithms", nargs="+", choices=("logreg", "xgboost"), default=["logreg"])
    parser.add_argument("--exclude-test-pmids-from-train", action="store_true")
    parser.add_argument("--dev-fraction", type=float, default=0.0)
    parser.add_argument("--text-max-features", type=int, default=6000)
    parser.add_argument("--text-min-df", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--xgb-estimators", type=int, default=200)
    parser.add_argument("--xgb-max-depth", type=int, default=3)
    parser.add_argument("--xgb-learning-rate", type=float, default=0.05)
    parser.add_argument("--random-state", type=int, default=7)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    results = train_models(args)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
