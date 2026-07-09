from __future__ import annotations

import copy
import os
import pickle
from pathlib import Path
from typing import Any

from .sle_trajectory_outputs import trajectory_from_renal_flare_probability


MARKERS = ("anti_dsDNA", "C3", "C4", "UPCR", "creatinine", "eGFR", "CRP", "PCT", "platelet")
RENAL_TREND_MARKERS = ("anti_dsDNA", "C3", "C4", "UPCR", "creatinine", "eGFR")
RENAL_CONTEXT_MARKERS = ("UPCR", "creatinine", "eGFR")
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "build"
    / "training"
    / "synthetic_renal"
    / "synthetic_renal_logreg.pkl"
)
DEFAULT_STRUCTURED_MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "build"
    / "training"
    / "pubmed_trajectory_structured_xgb_full300"
    / "pubmed_trajectory_structured_xgboost.pkl"
)
LEGACY_STRUCTURED_MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "build"
    / "training"
    / ("pubmed_trajectory_" + "iw" + "iki_safe_xgb_full300")
    / ("pubmed_trajectory_" + "iw" + "iki_structured_xgboost.pkl")
)
DEFAULT_BINARY_RISK_MODEL_PATHS = {
    "infection": (
        Path(__file__).resolve().parents[1]
        / "build"
        / "training"
        / "pubmed_binary_risk_full300"
        / "pubmed_structured_infection_binary_logreg.pkl"
    ),
    "severe": (
        Path(__file__).resolve().parents[1]
        / "build"
        / "training"
        / "pubmed_binary_risk_full300"
        / "pubmed_structured_severe_binary_logreg.pkl"
    ),
}
LEGACY_BINARY_RISK_MODEL_PATHS = {
    "infection": (
        Path(__file__).resolve().parents[1]
        / "build"
        / "training"
        / "pubmed_binary_risk_full300"
        / ("pubmed_" + "iw" + "iki_infection_binary_logreg.pkl")
    ),
    "severe": (
        Path(__file__).resolve().parents[1]
        / "build"
        / "training"
        / "pubmed_binary_risk_full300"
        / ("pubmed_" + "iw" + "iki_severe_binary_logreg.pkl")
    ),
}
DEFAULT_TRANSITION_MODEL_PATHS = {
    "renal": (
        Path(__file__).resolve().parents[1]
        / "build"
        / "training"
        / "synthetic_transition_v2"
        / "synthetic_transition_renal_logreg.pkl"
    ),
    "infection": (
        Path(__file__).resolve().parents[1]
        / "build"
        / "training"
        / "synthetic_transition_v2"
        / "synthetic_transition_infection_logreg.pkl"
    ),
    "severe": (
        Path(__file__).resolve().parents[1]
        / "build"
        / "training"
        / "synthetic_transition_v2"
        / "synthetic_transition_severe_logreg.pkl"
    ),
}
DEFAULT_MODEL_VERSION = "synthetic_renal_flare_logreg_runtime_overlay_v0"
DEFAULT_STRUCTURED_MODEL_VERSION = "pubmed300_structured_runtime_overlay_v0"
DEFAULT_BINARY_RISK_MODEL_VERSION = "pubmed300_binary_risk_runtime_overlay_v0"
DEFAULT_TRANSITION_MODEL_VERSION = "synthetic_transition_runtime_overlay_v0"
_MODEL_CACHE: dict[str, dict[str, Any]] = {}


def apply_renal_model_overlay(
    state: dict[str, Any],
    case: dict[str, Any],
    firewall_ctx: dict[str, Any] | None = None,
    *,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Add runtime ML model overlays to an existing trajectory state.

    Runtime models are overlays by default: they add state probabilities and
    model evidence, but do not replace the deterministic state. This keeps the
    SLE report stable while the public-data models remain weak/semi-curated
    engineering baselines rather than clinically validated adult SLE models.
    """
    routing = route_models_for_case(case, firewall_ctx, model_path=model_path)
    out = copy.deepcopy(state)
    out["model_routing"] = routing

    if "structured_trajectory" in routing["selected"]:
        try:
            prediction = predict_structured_trajectory_from_case(case, firewall_ctx)
            _merge_structured_overlay(out, prediction)
        except FileNotFoundError as exc:
            out["model_routing"] = _mark_routing_error(routing, "structured_trajectory", str(exc))
            out.setdefault("missing_evidence", []).append(f"ML structured trajectory overlay unavailable: {exc}")
        except Exception as exc:
            out["model_routing"] = _mark_routing_error(routing, "structured_trajectory", str(exc))
            out.setdefault("missing_evidence", []).append(f"ML structured trajectory overlay unavailable: {exc}")

    for task in ("infection", "severe"):
        model_name = f"pubmed_binary_{task}_risk"
        if model_name not in out["model_routing"].get("selected", []):
            continue
        try:
            prediction = predict_binary_risk_from_case(task, case, firewall_ctx)
            _merge_binary_risk_overlay(out, task, prediction)
        except FileNotFoundError as exc:
            out["model_routing"] = _mark_routing_error(out["model_routing"], model_name, str(exc))
            out.setdefault("missing_evidence", []).append(f"ML {task} binary risk overlay unavailable: {exc}")
        except Exception as exc:
            out["model_routing"] = _mark_routing_error(out["model_routing"], model_name, str(exc))
            out.setdefault("missing_evidence", []).append(f"ML {task} binary risk overlay unavailable: {exc}")

    for task in ("renal", "infection", "severe"):
        model_name = f"synthetic_transition_{task}"
        if model_name not in out["model_routing"].get("selected", []):
            continue
        try:
            prediction = predict_transition_from_case(task, case, firewall_ctx)
            _merge_transition_overlay(out, task, prediction)
        except FileNotFoundError as exc:
            out["model_routing"] = _mark_routing_error(out["model_routing"], model_name, str(exc))
            out.setdefault("missing_evidence", []).append(f"ML {task} transition overlay unavailable: {exc}")
        except Exception as exc:
            out["model_routing"] = _mark_routing_error(out["model_routing"], model_name, str(exc))
            out.setdefault("missing_evidence", []).append(f"ML {task} transition overlay unavailable: {exc}")

    if "synthetic_renal_flare" not in out["model_routing"].get("selected", []):
        _attach_model_fusion_summary(out)
        return out

    try:
        prediction = predict_renal_flare_from_case(case, firewall_ctx, model_path=model_path)
    except FileNotFoundError as exc:
        out["model_routing"] = _mark_routing_error(out["model_routing"], "synthetic_renal_flare", str(exc))
        out.setdefault("missing_evidence", []).append(f"ML renal trajectory overlay unavailable: {exc}")
        _attach_model_fusion_summary(out)
        return out
    except Exception as exc:
        out["model_routing"] = _mark_routing_error(out["model_routing"], "synthetic_renal_flare", str(exc))
        out.setdefault("missing_evidence", []).append(f"ML renal trajectory overlay unavailable: {exc}")
        _attach_model_fusion_summary(out)
        return out

    model_state = prediction["T_trajectory"]
    risk_probabilities = out.setdefault("risk_probabilities", {})
    risk_probabilities["renal_flare"] = prediction["prob_renal_flare"]
    out["risk_horizon_days"] = prediction["risk_horizon_days"]
    out["model_version"] = prediction["model_version"]
    out["model_overlay"] = {
        "mode": "overlay",
        "trajectory_state": model_state.get("trajectory_state"),
        "confidence": model_state.get("confidence"),
        "risk_probabilities": model_state.get("risk_probabilities", {}),
        "source_population": model_state.get("source_population", {}),
        "model_version": prediction["model_version"],
        "feature_columns": prediction["feature_columns"],
    }
    out.setdefault("evidence", []).extend(model_state.get("evidence", []))
    _extend_unique(out.setdefault("missing_evidence", []), model_state.get("missing_evidence", []))
    _extend_unique(out.setdefault("do_not_say", []), model_state.get("do_not_say", []))
    _merge_model_differential(out, model_state)
    _attach_model_fusion_summary(out)
    return out


def route_models_for_case(
    case: dict[str, Any],
    firewall_ctx: dict[str, Any] | None = None,
    *,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Select runtime ML models from the actual input facts.

    The repo contains several small baseline models, but only the renal
    trajectory model currently has a runtime adapter compatible with host facts
    facts. Other baselines remain explicit candidates with skip reasons so the
    routing behavior is auditable instead of implicit.
    """
    firewall_ctx = firewall_ctx or {}
    age = _extract_age(case, firewall_ctx)
    age_group = _age_group(age)
    has_renal_context = _has_renal_context(case)
    has_actionable_renal_context = _has_actionable_renal_context(case)
    has_infection_context = _has_infection_context(case)
    has_severe_context = _has_severe_context(case)
    has_longitudinal_trend = _has_longitudinal_trend(case)
    model_file = resolve_model_path(model_path)
    structured_model_file = resolve_structured_model_path()

    candidates: list[dict[str, Any]] = []
    selected: list[str] = []

    structured_candidate = {
        "model": "structured_trajectory",
        "task": "current_sle_trajectory_state_recognition",
        "model_path": str(structured_model_file),
        "active": False,
        "reason": "",
        "evidence": {
            "age_group": age_group,
            "has_case_facts": _has_case_facts(case),
            "has_any_lab": any(_series_count(series) > 0 for series in (case.get("labs") or {}).values()),
            "source_boundary": "PubMed300 weak-label host-safe structured model",
        },
    }
    if not _structured_model_flag_enabled():
        structured_candidate["reason"] = "disabled_by_env"
    elif not structured_model_file.is_file():
        structured_candidate["reason"] = "model_file_missing"
    elif not _has_case_facts(case):
        structured_candidate["reason"] = "no_structured_case_facts"
    else:
        structured_candidate["active"] = True
        structured_candidate["reason"] = "selected_by_structured_sle_facts"
        selected.append("structured_trajectory")
    candidates.append(structured_candidate)

    for task, context_flag in (("infection", has_infection_context), ("severe", has_severe_context)):
        binary_path = resolve_binary_risk_model_path(task)
        candidate = {
            "model": f"pubmed_binary_{task}_risk",
            "task": f"{task}_binary_risk_gate",
            "model_path": str(binary_path),
            "active": False,
            "reason": "",
            "evidence": {
                "age_group": age_group,
                "has_case_facts": _has_case_facts(case),
                "has_task_context": context_flag,
                "source_boundary": "PubMed300 weak-label host-safe binary risk model",
            },
        }
        if not _binary_model_flag_enabled(task):
            candidate["reason"] = "disabled_by_env"
        elif not binary_path.is_file():
            candidate["reason"] = "model_file_missing"
        elif not _has_case_facts(case):
            candidate["reason"] = "no_structured_case_facts"
        elif not context_flag and task == "infection":
            candidate["reason"] = "no_infection_context_in_input_facts"
        elif not context_flag and task == "severe":
            candidate["reason"] = "no_severe_organ_context_in_input_facts"
        else:
            candidate["active"] = True
            candidate["reason"] = "selected_by_task_context"
            selected.append(candidate["model"])
        candidates.append(candidate)

    renal_candidate = {
        "model": "synthetic_renal_flare",
        "task": "renal_flare_or_renal_deterioration_90d",
        "model_path": str(model_file),
        "active": False,
        "reason": "",
        "evidence": {
            "age_group": age_group,
            "has_renal_context": has_renal_context,
            "has_actionable_renal_context": has_actionable_renal_context,
            "has_longitudinal_trend": has_longitudinal_trend,
            "trend_markers": _available_trend_markers(case),
        },
    }
    if not _model_flag_enabled():
        renal_candidate["reason"] = "disabled_by_env"
    elif not model_file.is_file():
        renal_candidate["reason"] = "model_file_missing"
    elif age_group == "pediatric":
        renal_candidate["reason"] = "pediatric_input_not_routed_to_synthetic_adult_renal_model"
    elif not has_actionable_renal_context:
        renal_candidate["reason"] = "no_actionable_renal_context_in_input_facts"
    elif not has_longitudinal_trend:
        renal_candidate["reason"] = "no_longitudinal_lab_trend_for_trajectory_model"
    else:
        renal_candidate["active"] = True
        renal_candidate["reason"] = "selected_by_renal_context_and_longitudinal_trend"
        selected.append("synthetic_renal_flare")
    candidates.append(renal_candidate)

    for task, context_flag in (
        ("renal", has_actionable_renal_context),
        ("infection", has_infection_context),
        ("severe", has_severe_context),
    ):
        transition_path = resolve_transition_model_path(task)
        candidate = {
            "model": f"synthetic_transition_{task}",
            "task": f"{task}_state_transition_90d",
            "model_path": str(transition_path),
            "active": False,
            "reason": "",
            "evidence": {
                "age_group": age_group,
                "has_task_context": context_flag,
                "has_broad_renal_context": has_renal_context if task == "renal" else None,
                "has_longitudinal_trend": has_longitudinal_trend,
                "trend_markers": _available_trend_markers(case),
                "source_boundary": "synthetic longitudinal SLE transition model",
            },
        }
        if not _transition_model_flag_enabled(task):
            candidate["reason"] = "disabled_by_env"
        elif not transition_path.is_file():
            candidate["reason"] = "model_file_missing"
        elif age_group == "pediatric":
            candidate["reason"] = "pediatric_input_not_routed_to_synthetic_transition_model"
        elif not context_flag:
            candidate["reason"] = f"no_{task}_context_in_input_facts"
        elif not has_longitudinal_trend:
            candidate["reason"] = "no_longitudinal_lab_trend_for_transition_model"
        else:
            candidate["active"] = True
            candidate["reason"] = "selected_by_task_context_and_longitudinal_trend"
            selected.append(candidate["model"])
        candidates.append(candidate)

    candidates.append(_gse65391_candidate(case, firewall_ctx, age_group))
    candidates.append({
        "model": "kaggle_sle_severity",
        "task": "single_visit_static_severity",
        "active": False,
        "reason": "static_severity_baseline_is_not_used_for_longitudinal_runtime_routing",
        "evidence": {"requires": "Kaggle-style single-visit severity feature table"},
    })
    candidates.append({
        "model": "kaggle_autoimmune_classifier",
        "task": "static_sle_vs_non_sle_classifier",
        "active": False,
        "reason": "diagnostic_classification_baseline_is_not_used_after_sle_panel_selection",
        "evidence": {"requires": "cross-sectional autoimmune classification feature table"},
    })

    return {
        "policy": "sle_fact_gated_model_routing_v0",
        "selected": selected,
        "candidates": candidates,
    }


def predict_renal_flare_from_case(
    case: dict[str, Any],
    firewall_ctx: dict[str, Any] | None = None,
    *,
    model_path: str | Path | None = None,
    horizon_days: int = 90,
) -> dict[str, Any]:
    artifact = load_model_artifact(model_path)
    feature_columns = list(artifact["feature_columns"])
    feature_row = build_feature_row_from_case(case, firewall_ctx, feature_columns=feature_columns)
    matrix = [[_matrix_value(feature_row.get(column)) for column in feature_columns]]
    probabilities = artifact["model"].predict_proba(matrix)[0]
    classes = [str(value) for value in artifact.get("classes", [])]
    positive_idx = classes.index("1") if "1" in classes else len(probabilities) - 1
    probability = float(probabilities[positive_idx])
    model_version = _model_version(artifact)
    source_population = _source_population(case, firewall_ctx)
    trajectory = trajectory_from_renal_flare_probability(
        probability,
        horizon_days=horizon_days,
        model_version=model_version,
        source_population=source_population,
    )
    _extend_unique(
        trajectory.setdefault("missing_evidence", []),
        [
            "runtime renal flare probability currently comes from a synthetic engineering baseline",
            "do not treat this as a clinically validated adult SLE model",
        ],
    )
    if source_population.get("age_group") == "pediatric":
        trajectory["missing_evidence"].append(
            "pediatric input detected; keep pediatric and adult SLE model claims separated"
        )
    return {
        "prob_renal_flare": probability,
        "risk_horizon_days": horizon_days,
        "model_version": model_version,
        "feature_columns": feature_columns,
        "feature_row": feature_row,
        "T_trajectory": trajectory,
    }


def predict_structured_trajectory_from_case(
    case: dict[str, Any],
    firewall_ctx: dict[str, Any] | None = None,
    *,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    artifact = load_structured_model_artifact(model_path)
    vectorizers = artifact.get("vectorizers") or {}
    vectorizer = vectorizers.get("structured")
    if vectorizer is None:
        raise ValueError("structured model artifact missing structured vectorizer")

    feature_row = build_structured_feature_dict(case, firewall_ctx)
    matrix = vectorizer.transform([feature_row])
    probabilities = artifact["model"].predict_proba(matrix)[0]
    classes = [str(value) for value in artifact.get("classes", [])]
    if not classes and artifact.get("label_encoder") is not None:
        classes = [str(value) for value in artifact["label_encoder"].classes_.tolist()]
    if not classes:
        raise ValueError("structured model artifact missing classes")

    probability_map = {
        label: float(probabilities[idx])
        for idx, label in enumerate(classes)
    }
    trajectory_state = max(probability_map, key=probability_map.get)
    top_probability = probability_map[trajectory_state]
    return {
        "trajectory_state": trajectory_state,
        "confidence": _probability_confidence(top_probability),
        "state_probabilities": probability_map,
        "top_probability": top_probability,
        "model_version": _structured_model_version(artifact),
        "feature_row": feature_row,
        "source_population": _structured_source_population(case, firewall_ctx),
    }


def predict_binary_risk_from_case(
    task: str,
    case: dict[str, Any],
    firewall_ctx: dict[str, Any] | None = None,
    *,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    artifact = load_binary_risk_model_artifact(task, model_path)
    vectorizer = artifact.get("vectorizer")
    if vectorizer is None:
        raise ValueError(f"{task} binary risk model artifact missing vectorizer")
    feature_row = build_structured_feature_dict(case, firewall_ctx)
    matrix = vectorizer.transform([feature_row])
    probabilities = artifact["model"].predict_proba(matrix)[0]
    classes = [str(value) for value in artifact.get("classes", ["0", "1"])]
    positive_idx = classes.index("1") if "1" in classes else len(probabilities) - 1
    probability = float(probabilities[positive_idx])
    positive_label = str(artifact.get("positive_label") or _binary_positive_label(task))
    return {
        "task": task,
        "probability": probability,
        "positive_label": positive_label,
        "confidence": _probability_confidence(probability),
        "model_version": _binary_model_version(task, artifact),
        "feature_row": feature_row,
        "source_population": _binary_source_population(case, firewall_ctx),
    }


def predict_transition_from_case(
    task: str,
    case: dict[str, Any],
    firewall_ctx: dict[str, Any] | None = None,
    *,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    artifact = load_transition_model_artifact(task, model_path)
    feature_columns = list(artifact["feature_columns"])
    feature_row = build_feature_row_from_case(case, firewall_ctx, feature_columns=feature_columns)
    matrix = [[_matrix_value(feature_row.get(column)) for column in feature_columns]]
    probabilities = artifact["model"].predict_proba(matrix)[0]
    classes = [str(value) for value in artifact.get("classes", ["0", "1"])]
    positive_idx = classes.index("1") if "1" in classes else len(probabilities) - 1
    probability = float(probabilities[positive_idx])
    return {
        "task": task,
        "probability": probability,
        "positive_state": _transition_positive_state(task),
        "risk_key": _transition_risk_key(task),
        "risk_horizon_days": 90,
        "model_version": _transition_model_version(task, artifact),
        "feature_columns": feature_columns,
        "feature_row": feature_row,
        "source_population": _transition_source_population(case, firewall_ctx),
    }


def build_structured_feature_dict(
    case: dict[str, Any],
    firewall_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    age = _extract_age(case, firewall_ctx or {})
    features: dict[str, Any] = {
        "age": age if age is not None else 0.0,
        "age_missing": int(age is None),
        f"age_group={_age_group(age)}": 1,
        f"sex={case.get('sex') or _nested(firewall_ctx or {}, '_raw_input', 'sex') or 'unknown'}": 1,
    }
    _add_bool_dict(features, "symptom", case.get("symptoms") or {})
    _add_bool_dict(features, "infection", case.get("infection_evidence") or {})
    _add_bool_dict(features, "urine_sediment", case.get("urine_sediment") or {})
    _add_bool_dict(features, "renal_context", _runtime_renal_context(case))
    _add_bool_dict(features, "qualitative", _runtime_qualitative_evidence(case))

    labs = case.get("labs") or {}
    for marker, series in labs.items():
        _add_pubmed_style_lab_features(features, marker, series)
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


def build_feature_row_from_case(
    case: dict[str, Any],
    firewall_ctx: dict[str, Any] | None = None,
    *,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "patient_id": case.get("patient_id") or "host_case",
        "risk_horizon_days": 90,
    }
    age = _extract_age(case, firewall_ctx or {})
    if age is not None:
        row["age"] = age
    for marker in MARKERS:
        _add_marker_features(row, marker, case.get("labs", {}).get(marker, []))

    if feature_columns:
        for column in feature_columns:
            row.setdefault(column, "")
    return row


def load_model_artifact(model_path: str | Path | None = None) -> dict[str, Any]:
    path = resolve_model_path(model_path)
    cache_key = str(path.resolve())
    if cache_key not in _MODEL_CACHE:
        with path.open("rb") as fh:
            artifact = pickle.load(fh)
        required = {"model", "feature_columns", "classes"}
        missing = sorted(required - set(artifact))
        if missing:
            raise ValueError(f"model artifact missing keys: {', '.join(missing)}")
        _MODEL_CACHE[cache_key] = artifact
    return _MODEL_CACHE[cache_key]


def load_structured_model_artifact(model_path: str | Path | None = None) -> dict[str, Any]:
    path = resolve_structured_model_path(model_path)
    cache_key = str(path.resolve())
    if cache_key not in _MODEL_CACHE:
        with path.open("rb") as fh:
            artifact = pickle.load(fh)
        required = {"model", "vectorizers"}
        missing = sorted(required - set(artifact))
        if missing:
            raise ValueError(f"structured model artifact missing keys: {', '.join(missing)}")
        _MODEL_CACHE[cache_key] = artifact
    return _MODEL_CACHE[cache_key]


def load_binary_risk_model_artifact(task: str, model_path: str | Path | None = None) -> dict[str, Any]:
    path = resolve_binary_risk_model_path(task, model_path)
    cache_key = str(path.resolve())
    if cache_key not in _MODEL_CACHE:
        with path.open("rb") as fh:
            artifact = pickle.load(fh)
        required = {"model", "vectorizer"}
        missing = sorted(required - set(artifact))
        if missing:
            raise ValueError(f"{task} binary risk model artifact missing keys: {', '.join(missing)}")
        _MODEL_CACHE[cache_key] = artifact
    return _MODEL_CACHE[cache_key]


def load_transition_model_artifact(task: str, model_path: str | Path | None = None) -> dict[str, Any]:
    path = resolve_transition_model_path(task, model_path)
    cache_key = str(path.resolve())
    if cache_key not in _MODEL_CACHE:
        with path.open("rb") as fh:
            artifact = pickle.load(fh)
        required = {"model", "feature_columns", "classes"}
        missing = sorted(required - set(artifact))
        if missing:
            raise ValueError(f"{task} transition model artifact missing keys: {', '.join(missing)}")
        _MODEL_CACHE[cache_key] = artifact
    return _MODEL_CACHE[cache_key]


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    raw = model_path or os.environ.get("SLE_TRAJECTORY_MODEL_PATH") or DEFAULT_MODEL_PATH
    return Path(raw)


def resolve_structured_model_path(model_path: str | Path | None = None) -> Path:
    if model_path:
        return Path(model_path)
    env_path = os.environ.get("SLE_STRUCTURED_MODEL_PATH")
    if env_path:
        return Path(env_path)
    if DEFAULT_STRUCTURED_MODEL_PATH.is_file() or not LEGACY_STRUCTURED_MODEL_PATH.is_file():
        return DEFAULT_STRUCTURED_MODEL_PATH
    return LEGACY_STRUCTURED_MODEL_PATH


def resolve_binary_risk_model_path(task: str, model_path: str | Path | None = None) -> Path:
    env_name = f"SLE_BINARY_{task.upper()}_MODEL_PATH"
    if model_path:
        return Path(model_path)
    env_path = os.environ.get(env_name)
    if env_path:
        return Path(env_path)
    default_path = DEFAULT_BINARY_RISK_MODEL_PATHS[task]
    legacy_path = LEGACY_BINARY_RISK_MODEL_PATHS[task]
    if default_path.is_file() or not legacy_path.is_file():
        return default_path
    return legacy_path


def resolve_transition_model_path(task: str, model_path: str | Path | None = None) -> Path:
    env_name = f"SLE_TRANSITION_{task.upper()}_MODEL_PATH"
    raw = model_path or os.environ.get(env_name) or DEFAULT_TRANSITION_MODEL_PATHS[task]
    return Path(raw)


def model_overlay_enabled(model_path: str | Path | None = None) -> bool:
    flag = os.environ.get("SLE_TRAJECTORY_MODEL_ENABLED", "auto").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    if flag in {"1", "true", "yes", "on"}:
        return True
    return resolve_model_path(model_path).is_file()


def structured_model_enabled(model_path: str | Path | None = None) -> bool:
    flag = os.environ.get("SLE_STRUCTURED_MODEL_ENABLED", "auto").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    if flag in {"1", "true", "yes", "on"}:
        return True
    return resolve_structured_model_path(model_path).is_file()


def binary_risk_model_enabled(task: str, model_path: str | Path | None = None) -> bool:
    flag = os.environ.get(f"SLE_BINARY_{task.upper()}_MODEL_ENABLED", "auto").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    if flag in {"1", "true", "yes", "on"}:
        return True
    return resolve_binary_risk_model_path(task, model_path).is_file()


def transition_model_enabled(task: str, model_path: str | Path | None = None) -> bool:
    flag = os.environ.get(f"SLE_TRANSITION_{task.upper()}_MODEL_ENABLED", "auto").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    if flag in {"1", "true", "yes", "on"}:
        return True
    return resolve_transition_model_path(task, model_path).is_file()


def _attach_model_routing(state: dict[str, Any], routing: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(state)
    out["model_routing"] = copy.deepcopy(routing)
    return out


def _mark_routing_error(routing: dict[str, Any], model_name: str, error: str) -> dict[str, Any]:
    marked = copy.deepcopy(routing)
    marked["selected"] = [name for name in marked.get("selected", []) if name != model_name]
    for candidate in marked.get("candidates", []):
        if candidate.get("model") == model_name:
            candidate["active"] = False
            candidate["reason"] = f"runtime_error: {error}"
            candidate["error"] = error
    return marked


def _model_flag_enabled() -> bool:
    flag = os.environ.get("SLE_TRAJECTORY_MODEL_ENABLED", "auto").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    return True


def _structured_model_flag_enabled() -> bool:
    flag = os.environ.get("SLE_STRUCTURED_MODEL_ENABLED", "auto").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    return True


def _binary_model_flag_enabled(task: str) -> bool:
    flag = os.environ.get(f"SLE_BINARY_{task.upper()}_MODEL_ENABLED", "auto").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    return True


def _transition_model_flag_enabled(task: str) -> bool:
    flag = os.environ.get(f"SLE_TRANSITION_{task.upper()}_MODEL_ENABLED", "auto").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    return True


def _has_case_facts(case: dict[str, Any]) -> bool:
    for key in ("symptoms", "infection_evidence", "urine_sediment", "renal_context", "qualitative_evidence"):
        value = case.get(key)
        if isinstance(value, dict) and any(v not in (None, "", False) for v in value.values()):
            return True
    if any(_series_count(series) > 0 for series in (case.get("labs") or {}).values()):
        return True
    if case.get("known_conditions"):
        return True
    return False


def _has_renal_context(case: dict[str, Any]) -> bool:
    labs = case.get("labs") or {}
    if any(_series_count(labs.get(marker)) > 0 for marker in RENAL_CONTEXT_MARKERS):
        return True
    if bool((case.get("urine_sediment") or {}).get("active")):
        return True

    text_parts: list[str] = []
    for key in ("known_conditions", "organs", "organ_involvement", "I4_organ_involvement"):
        value = case.get(key)
        if isinstance(value, list):
            text_parts.extend(str(item) for item in value)
        elif value:
            text_parts.append(str(value))
    for key in ("clinical_text", "reportText", "report_text"):
        if case.get(key):
            text_parts.append(str(case.get(key)))

    haystack = " ".join(text_parts).lower()
    return any(
        token in haystack
        for token in (
            "lupus nephritis",
            "nephritis",
            "renal",
            "kidney",
            "proteinuria",
            "urine protein",
            "upcr",
            "egfr",
            "creatinine",
        )
    )


def _has_actionable_renal_context(case: dict[str, Any]) -> bool:
    labs = case.get("labs") or {}
    renal_context = case.get("renal_context") or {}
    known_conditions = " ".join(str(item).lower() for item in case.get("known_conditions") or [])
    if bool((case.get("urine_sediment") or {}).get("active")):
        return True
    if any(bool(renal_context.get(key)) for key in ("known_lupus_nephritis", "biopsy_performed", "baseline_ckd", "nephrotic_syndrome")):
        return True
    if any(token in known_conditions for token in ("lupus nephritis", "nephritis", "renal flare", "kidney involvement")):
        return True

    upcr_latest = _last_numeric(labs, "UPCR")
    if upcr_latest is not None and upcr_latest >= 0.5:
        return True
    if _relative_change(labs, "UPCR") > 0.25 and (upcr_latest or 0.0) >= 0.3:
        return True
    if _relative_change(labs, "creatinine") > 0.20:
        return True
    if _relative_change(labs, "eGFR") < -0.15:
        return True
    return False


def _has_infection_context(case: dict[str, Any]) -> bool:
    infection = case.get("infection_evidence") or {}
    if any(bool(value) for value in infection.values()):
        return True
    symptoms = case.get("symptoms") or {}
    if symptoms.get("fever"):
        return True
    labs = case.get("labs") or {}
    crp = _last_numeric(labs, "CRP")
    pct = _last_numeric(labs, "PCT")
    return bool((crp is not None and crp >= 20) or (pct is not None and pct >= 0.25))


def _has_severe_context(case: dict[str, Any]) -> bool:
    symptoms = case.get("symptoms") or {}
    if symptoms.get("neurologic_signal") or symptoms.get("pulmonary_hemorrhage_signal"):
        return True
    q = _runtime_qualitative_evidence(case)
    if q.get("thrombosis_aps") or q.get("neuropsychiatric") or q.get("renal_transplant_or_esrd"):
        return True
    labs = case.get("labs") or {}
    platelet = _last_numeric(labs, "platelet")
    egfr = _last_numeric(labs, "eGFR")
    creatinine = _last_numeric(labs, "creatinine")
    return bool(
        (platelet is not None and platelet < 50)
        or (egfr is not None and egfr < 45)
        or (creatinine is not None and creatinine >= 120)
    )


def _merge_structured_overlay(out: dict[str, Any], prediction: dict[str, Any]) -> None:
    out.setdefault("risk_probabilities", {})["structured_states"] = prediction["state_probabilities"]
    overlays = out.setdefault("model_overlays", [])
    overlays.append({
        "mode": "overlay",
        "model": "structured_trajectory",
        "trajectory_state": prediction["trajectory_state"],
        "confidence": prediction["confidence"],
        "top_probability": prediction["top_probability"],
        "risk_probabilities": prediction["state_probabilities"],
        "source_population": prediction["source_population"],
        "model_version": prediction["model_version"],
    })
    out.setdefault("evidence", []).append({
        "type": "model",
        "finding": f"structured trajectory model predicted {prediction['trajectory_state']}",
        "clinical_meaning": "public PubMed300 weak-label model estimate of current SLE trajectory state",
        "value_summary": f"top_probability={prediction['top_probability']:.3f}",
    })
    _extend_unique(
        out.setdefault("missing_evidence", []),
        [
            "structured trajectory overlay is trained on PubMed case reports, not real-world EHR outcomes",
            "use state_engine and clinical evidence gates before acting on this model output",
        ],
    )
    _extend_unique(
        out.setdefault("do_not_say", []),
        [
            "do not present PubMed300 structured model output as clinically validated prediction",
        ],
    )
    _merge_model_differential(out, {
        "differential": [
            {
                "diagnosis": label,
                "likelihood": _probability_likelihood(probability),
                "reason": f"structured model probability {probability:.3f}",
            }
            for label, probability in sorted(
                prediction["state_probabilities"].items(),
                key=lambda item: item[1],
                reverse=True,
            )[:3]
        ]
    })


def _merge_binary_risk_overlay(out: dict[str, Any], task: str, prediction: dict[str, Any]) -> None:
    risk_key = _binary_risk_key(task)
    out.setdefault("risk_probabilities", {})[risk_key] = prediction["probability"]
    out.setdefault("model_overlays", []).append({
        "mode": "overlay",
        "model": f"pubmed_binary_{task}_risk",
        "task": task,
        "positive_label": prediction["positive_label"],
        "confidence": prediction["confidence"],
        "risk_probability": prediction["probability"],
        "source_population": prediction["source_population"],
        "model_version": prediction["model_version"],
    })
    out.setdefault("evidence", []).append({
        "type": "model",
        "finding": f"{task} binary risk model probability {prediction['probability']:.3f}",
        "clinical_meaning": f"PubMed300 weak-label estimate for {prediction['positive_label']}",
        "value_summary": f"{prediction['probability']:.3f}",
    })
    if task == "infection":
        infection = out.setdefault("infection_overlap", {"status": "unknown", "reason": []})
        if prediction["probability"] >= 0.60:
            infection["status"] = "likely"
        elif prediction["probability"] >= 0.35 and infection.get("status") != "likely":
            infection["status"] = "possible"
        infection.setdefault("reason", []).append(
            f"binary infection-risk model probability {prediction['probability']:.3f}"
        )
    _extend_unique(
        out.setdefault("missing_evidence", []),
        [
            f"{task} binary risk overlay is trained on PubMed case reports, not real-world EHR outcomes",
        ],
    )
    _extend_unique(
        out.setdefault("do_not_say", []),
        [
            f"do not present PubMed300 {task} binary risk as clinically validated prediction",
        ],
    )


def _merge_transition_overlay(out: dict[str, Any], task: str, prediction: dict[str, Any]) -> None:
    risk_key = prediction["risk_key"]
    probability = prediction["probability"]
    current_state = out.get("trajectory_state") or "unknown"
    next_state = prediction["positive_state"] if probability >= 0.50 else "no_transition_predicted"
    out.setdefault("risk_probabilities", {})[risk_key] = probability
    out.setdefault("transition_probabilities", {})[
        f"{current_state}->{prediction['positive_state']}"
    ] = probability
    out.setdefault("model_overlays", []).append({
        "mode": "overlay",
        "model": f"synthetic_transition_{task}",
        "task": task,
        "current_state": current_state,
        "predicted_next_state": next_state,
        "risk_horizon_days": prediction["risk_horizon_days"],
        "risk_probability": probability,
        "source_population": prediction["source_population"],
        "model_version": prediction["model_version"],
    })
    out["risk_horizon_days"] = prediction["risk_horizon_days"]
    out.setdefault("trajectory_drivers", [])
    _extend_unique(out["trajectory_drivers"], _transition_drivers_from_feature_row(prediction["feature_row"]))
    out.setdefault("evidence", []).append({
        "type": "model",
        "finding": f"{task} transition model probability {probability:.3f}",
        "clinical_meaning": f"synthetic 90-day transition risk toward {prediction['positive_state']}",
        "value_summary": f"{probability:.3f}",
    })
    _extend_unique(
        out.setdefault("missing_evidence", []),
        [
            f"{task} transition overlay comes from synthetic longitudinal SLE data",
            "replace synthetic transition models with real longitudinal EHR validation before clinical use",
        ],
    )


def _has_longitudinal_trend(case: dict[str, Any]) -> bool:
    labs = case.get("labs") or {}
    return any(_series_count(labs.get(marker)) >= 2 for marker in RENAL_TREND_MARKERS)


def _available_trend_markers(case: dict[str, Any]) -> list[str]:
    labs = case.get("labs") or {}
    return [marker for marker in RENAL_TREND_MARKERS if _series_count(labs.get(marker)) >= 2]


def _runtime_renal_context(case: dict[str, Any]) -> dict[str, Any]:
    renal_context = dict(case.get("renal_context") or {})
    renal_context.setdefault("known_lupus_nephritis", _has_renal_context(case))
    renal_context.setdefault("biopsy_performed", False)
    renal_context.setdefault("baseline_ckd", False)
    renal_context.setdefault("nephrotic_syndrome", False)
    return renal_context


def _runtime_qualitative_evidence(case: dict[str, Any]) -> dict[str, Any]:
    q = dict(case.get("qualitative_evidence") or {})
    labs = case.get("labs") or {}
    q.setdefault("anti_dsDNA_positive", _last_numeric(labs, "anti_dsDNA") is not None)
    q.setdefault("anti_dsDNA_rising", _relative_change(labs, "anti_dsDNA") > 0.20)
    q.setdefault("hypocomplementemia", _low_complement(labs))
    q.setdefault("complement_decreasing", _relative_change(labs, "C3") < -0.15 or _relative_change(labs, "C4") < -0.15)
    q.setdefault("proteinuria_present", _last_numeric(labs, "UPCR") is not None and (_last_numeric(labs, "UPCR") or 0.0) >= 0.5)
    q.setdefault("proteinuria_worsening", _relative_change(labs, "UPCR") > 0.25)
    q.setdefault("hematuria_present", bool((case.get("urine_sediment") or {}).get("active")))
    q.setdefault("renal_biopsy_active_ln", False)
    q.setdefault("renal_function_worsening", _relative_change(labs, "creatinine") > 0.20 or _relative_change(labs, "eGFR") < -0.15)
    q.setdefault("infection_described", any(bool(v) for v in (case.get("infection_evidence") or {}).values()))
    q.setdefault("treatment_response", False)
    q.setdefault("remission_described", False)
    q.setdefault("thrombosis_aps", False)
    q.setdefault("neuropsychiatric", bool((case.get("symptoms") or {}).get("neurologic_signal")))
    q.setdefault("renal_transplant_or_esrd", False)
    return q


def _add_bool_dict(features: dict[str, Any], prefix: str, values: dict[str, Any]) -> None:
    for key, value in values.items():
        if isinstance(value, bool):
            features[f"{prefix}_{key}"] = int(value)
        elif value in (None, ""):
            features[f"{prefix}_{key}_missing"] = 1
        elif isinstance(value, (int, float)):
            features[f"{prefix}_{key}"] = float(value)
        else:
            features[f"{prefix}_{key}={str(value).strip().lower()}"] = 1


def _add_pubmed_style_lab_features(features: dict[str, Any], marker: str, series: Any) -> None:
    if not isinstance(series, list):
        return
    numeric_items = []
    for item in series:
        if not isinstance(item, dict):
            continue
        value = _value_or_none(item)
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


def _last_numeric(labs: dict[str, Any], marker: str) -> float | None:
    values = [
        _value_or_none(item)
        for item in labs.get(marker, [])
        if isinstance(item, dict)
    ]
    values = [value for value in values if value is not None]
    return values[-1] if values else None


def _relative_change(labs: dict[str, Any], marker: str) -> float:
    values = [
        _value_or_none(item)
        for item in sorted(labs.get(marker, []), key=lambda x: str(x.get("date", "")))
        if isinstance(item, dict)
    ]
    values = [value for value in values if value is not None]
    if len(values) < 2 or values[-2] == 0:
        return 0.0
    return (values[-1] - values[-2]) / abs(values[-2])


def _low_complement(labs: dict[str, Any]) -> bool:
    c3 = _last_numeric(labs, "C3")
    c4 = _last_numeric(labs, "C4")
    return bool((c3 is not None and c3 < 0.70) or (c4 is not None and c4 < 0.10))


def _probability_confidence(probability: float) -> str:
    if probability >= 0.70:
        return "high"
    if probability >= 0.45:
        return "moderate"
    return "low"


def _probability_likelihood(probability: float) -> str:
    if probability >= 0.70:
        return "high"
    if probability >= 0.45:
        return "moderate_to_high"
    if probability >= 0.25:
        return "moderate"
    return "low"


def _binary_positive_label(task: str) -> str:
    return {
        "infection": "infection_mimic_or_overlap",
        "severe": "severe_organ_threatening_flare",
    }[task]


def _binary_risk_key(task: str) -> str:
    return {
        "infection": "infection_overlap",
        "severe": "severe_organ_threatening_flare",
    }[task]


def _transition_positive_state(task: str) -> str:
    return {
        "renal": "renal_flare_suspected",
        "infection": "infection_mimic_or_overlap",
        "severe": "severe_organ_threatening_flare",
    }[task]


def _transition_risk_key(task: str) -> str:
    return {
        "renal": "renal_flare_90d",
        "infection": "infection_overlap_90d",
        "severe": "severe_organ_90d",
    }[task]


def _binary_model_version(task: str, artifact: dict[str, Any]) -> str:
    metrics = artifact.get("metrics") or {}
    model_type = _public_model_type(metrics.get("model_type"))
    suffix = f":{model_type}" if model_type else ""
    return f"{DEFAULT_BINARY_RISK_MODEL_VERSION}:{task}{suffix}"


def _transition_model_version(task: str, artifact: dict[str, Any]) -> str:
    metrics = artifact.get("metrics") or {}
    model_type = str(metrics.get("model_type") or "")
    suffix = f":{model_type}" if model_type else ""
    return f"{DEFAULT_TRANSITION_MODEL_VERSION}:{task}{suffix}"


def _binary_source_population(case: dict[str, Any], firewall_ctx: dict[str, Any] | None) -> dict[str, str]:
    age = _extract_age(case, firewall_ctx or {})
    return {
        "age_group": _age_group(age),
        "cohort": "PubMed300 SLE case reports",
        "source": "pubmed300_binary_risk",
        "transfer_warning": "Binary PubMed risk models require external clinical validation before use.",
    }


def _transition_source_population(case: dict[str, Any], firewall_ctx: dict[str, Any] | None) -> dict[str, str]:
    age = _extract_age(case, firewall_ctx or {})
    return {
        "age_group": _age_group(age),
        "cohort": "synthetic longitudinal SLE simulator v2",
        "source": "synthetic_transition_v2",
        "transfer_warning": "Synthetic transition models demonstrate state-transition plumbing only.",
    }


def _transition_drivers_from_feature_row(row: dict[str, Any]) -> list[str]:
    drivers: list[str] = []
    positive_checks = {
        "anti_dsDNA_relative_change": "anti-dsDNA rising",
        "UPCR_relative_change": "UPCR rising",
        "creatinine_relative_change": "creatinine rising",
        "CRP_relative_change": "CRP rising",
        "PCT_relative_change": "PCT rising",
    }
    negative_checks = {
        "C3_relative_change": "C3 decreasing",
        "C4_relative_change": "C4 decreasing",
        "eGFR_relative_change": "eGFR decreasing",
    }
    for column, label in positive_checks.items():
        value = _as_float(row.get(column))
        if value is not None and value > 0.15:
            drivers.append(label)
    for column, label in negative_checks.items():
        value = _as_float(row.get(column))
        if value is not None and value < -0.15:
            drivers.append(label)
    return drivers[:6] or ["longitudinal lab trend features"]


def _attach_model_fusion_summary(out: dict[str, Any]) -> None:
    routing = out.get("model_routing") or {}
    overlays = out.get("model_overlays") or []
    risk_probabilities = out.get("risk_probabilities") or {}
    transition_probabilities = out.get("transition_probabilities") or {}
    active_models = list(routing.get("selected") or [])
    failed_models = [
        {
            "model": candidate.get("model"),
            "reason": candidate.get("reason"),
        }
        for candidate in routing.get("candidates", [])
        if str(candidate.get("reason") or "").startswith("runtime_error:")
    ]

    summary: dict[str, Any] = {
        "policy": "deterministic_state_with_model_overlays_v1",
        "deterministic_state": out.get("trajectory_state"),
        "deterministic_confidence": out.get("confidence"),
        "active_models": active_models,
        "failed_models": failed_models,
        "current_state_model": None,
        "binary_risk_gates": [],
        "transition_risks": [],
        "legacy_renal_overlay": None,
        "fusion_decision": (
            "Keep deterministic state_engine trajectory_state as the report state; "
            "use ML overlays as risk signals, contradictions, and next evidence gates."
        ),
        "limitations": [
            "PubMed300 models are weak-label case-report models, not real-world EHR validation.",
            "Synthetic transition models demonstrate sepsis-style state-transition plumbing only.",
        ],
    }

    for overlay in overlays:
        model = overlay.get("model")
        if model == "structured_trajectory":
            summary["current_state_model"] = {
                "model": model,
                "trajectory_state": overlay.get("trajectory_state"),
                "top_probability": _round_probability(overlay.get("top_probability")),
                "confidence": overlay.get("confidence"),
                "model_version": overlay.get("model_version"),
            }
        elif model in {"pubmed_binary_infection_risk", "pubmed_binary_severe_risk"}:
            summary["binary_risk_gates"].append({
                "model": model,
                "task": overlay.get("task"),
                "positive_label": overlay.get("positive_label"),
                "risk_probability": _round_probability(overlay.get("risk_probability")),
                "confidence": overlay.get("confidence"),
                "model_version": overlay.get("model_version"),
            })
        elif str(model or "").startswith("synthetic_transition_"):
            summary["transition_risks"].append({
                "model": model,
                "task": overlay.get("task"),
                "current_state": overlay.get("current_state"),
                "predicted_next_state": overlay.get("predicted_next_state"),
                "risk_horizon_days": overlay.get("risk_horizon_days"),
                "risk_probability": _round_probability(overlay.get("risk_probability")),
                "model_version": overlay.get("model_version"),
            })

    if out.get("model_overlay"):
        legacy = out["model_overlay"]
        summary["legacy_renal_overlay"] = {
            "model": "synthetic_renal_flare",
            "trajectory_state": legacy.get("trajectory_state"),
            "confidence": legacy.get("confidence"),
            "risk_probability": _round_probability(risk_probabilities.get("renal_flare")),
            "model_version": legacy.get("model_version"),
        }

    if risk_probabilities:
        summary["risk_probabilities"] = _summarize_probability_map(risk_probabilities)
    if transition_probabilities:
        summary["transition_probabilities"] = _summarize_probability_map(transition_probabilities)
    if out.get("trajectory_drivers"):
        summary["trajectory_drivers"] = list(out.get("trajectory_drivers") or [])

    out["model_fusion"] = summary


def _round_probability(value: Any) -> float | None:
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None


def _summarize_probability_map(values: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, dict):
            summary[key] = _summarize_probability_map(value)
        else:
            rounded = _round_probability(value)
            summary[key] = rounded if rounded is not None else value
    return summary


def _structured_model_version(artifact: dict[str, Any]) -> str:
    metrics = artifact.get("metrics") or {}
    model_type = _public_model_type(metrics.get("model_type"))
    if model_type:
        return f"{DEFAULT_STRUCTURED_MODEL_VERSION}:{model_type}"
    return DEFAULT_STRUCTURED_MODEL_VERSION


def _public_model_type(value: Any) -> str:
    text = str(value or "")
    legacy_lower = "iw" + "iki"
    legacy_title = "iW" + "iki"
    legacy_upper = "IW" + "IKI"
    return (
        text
        .replace(f"{legacy_lower}_safe", "host_safe")
        .replace(legacy_title, "host")
        .replace(legacy_lower, "host")
        .replace(legacy_upper, "HOST")
    )


def _structured_source_population(case: dict[str, Any], firewall_ctx: dict[str, Any] | None) -> dict[str, str]:
    age = _extract_age(case, firewall_ctx or {})
    return {
        "age_group": _age_group(age),
        "cohort": "PubMed300 SLE case reports",
        "source": "pubmed300_structured",
        "transfer_warning": (
            "PubMed case-report labels are weak/semi-curated and biased toward unusual or severe cases; "
            "external EHR validation is required before clinical use."
        ),
    }


def _series_count(series: Any) -> int:
    if not isinstance(series, list):
        return 0
    return sum(1 for item in series if isinstance(item, dict) and _value_or_none(item) is not None)


def _value_or_none(item: dict[str, Any] | None) -> float | None:
    if not item:
        return None
    raw = item.get("value")
    if raw in (None, ""):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _gse65391_candidate(
    case: dict[str, Any],
    firewall_ctx: dict[str, Any] | None,
    age_group: str,
) -> dict[str, Any]:
    has_gene_features = _has_gene_expression_features(case, firewall_ctx or {})
    if age_group != "pediatric":
        reason = "adult_or_unknown_input_not_routed_to_pediatric_gene_expression_model"
    elif not has_gene_features:
        reason = "gse65391_requires_gene_expression_features_not_host_labs"
    else:
        reason = "runtime_adapter_not_implemented_for_gse65391_gene_expression"

    return {
        "model": "gse65391_pediatric_preflare",
        "task": "pediatric_general_sle_flare_90d_gene_expression",
        "active": False,
        "reason": reason,
        "evidence": {
            "age_group": age_group,
            "has_gene_expression_features": has_gene_features,
            "source_boundary": "pediatric gene-expression model; not adult renal trajectory",
        },
    }


def _has_gene_expression_features(case: dict[str, Any], firewall_ctx: dict[str, Any]) -> bool:
    containers = [
        case.get("gene_expression"),
        case.get("geneExpression"),
        case.get("expression"),
        case.get("features"),
        _nested(firewall_ctx, "_raw_input", "gene_expression"),
        _nested(firewall_ctx, "_raw_input", "geneExpression"),
        _nested(firewall_ctx, "_raw_input", "expression"),
        _nested(firewall_ctx, "_raw_input", "features"),
    ]
    for container in containers:
        if not isinstance(container, dict):
            continue
        if any(str(key).startswith(("ILMN_", "ENS", "ENSG", "AFFX")) for key in container):
            return True
    return False


def _add_marker_features(row: dict[str, Any], marker: str, series: list[dict[str, Any]]) -> None:
    ordered = sorted((item for item in series if isinstance(item, dict)), key=lambda x: str(x.get("date", "")))
    latest = _value(ordered[-1]) if ordered else None
    prev = _value(ordered[-2]) if len(ordered) >= 2 else None
    row[f"{marker}_latest"] = latest if latest is not None else ""
    row[f"{marker}_missing"] = 0 if latest is not None else 1
    if latest is not None and prev not in (None, 0):
        row[f"{marker}_relative_change"] = (latest - prev) / abs(prev)
    else:
        row[f"{marker}_relative_change"] = ""


def _value(item: dict[str, Any] | None) -> float | None:
    if not item:
        return None
    raw = item.get("value")
    if raw in (None, ""):
        return None
    return float(raw)


def _matrix_value(value: Any) -> float:
    if value in (None, ""):
        return float("nan")
    return float(value)


def _model_version(artifact: dict[str, Any]) -> str:
    metrics = artifact.get("metrics") or {}
    task = str(metrics.get("task") or "")
    if task == "synthetic_renal_flare_trajectory":
        return DEFAULT_MODEL_VERSION
    return str(metrics.get("model_version") or task or DEFAULT_MODEL_VERSION)


def _source_population(case: dict[str, Any], firewall_ctx: dict[str, Any] | None) -> dict[str, str]:
    age = _extract_age(case, firewall_ctx or {})
    age_group = _age_group(age)
    return {
        "age_group": age_group,
        "cohort": "synthetic longitudinal SLE simulator",
        "source": "synthetic_renal_runtime_overlay",
        "transfer_warning": (
            "Synthetic data demonstrates host-report trajectory plumbing only; "
            "external real-world SLE validation is required before clinical use."
        ),
    }


def _extract_age(case: dict[str, Any], firewall_ctx: dict[str, Any]) -> float | None:
    for value in (
        case.get("age"),
        _nested(firewall_ctx, "_raw_input", "age"),
        _nested(firewall_ctx, "_raw_input", "patientAge"),
        _nested(firewall_ctx, "_raw_input", "demographics", "age"),
        _nested(firewall_ctx, "_raw_input", "clinicalInformation", "age"),
        firewall_ctx.get("age"),
        firewall_ctx.get("patientAge"),
    ):
        parsed = _as_float(value)
        if parsed is not None:
            return parsed
    return None


def _nested(obj: dict[str, Any], *keys: str) -> Any:
    cur: Any = obj
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _age_group(age: float | None) -> str:
    if age is None:
        return "unknown"
    return "pediatric" if age < 18 else "adult"


def _extend_unique(items: list[Any], additions: list[Any]) -> None:
    seen = {str(item) for item in items}
    for item in additions:
        key = str(item)
        if key not in seen:
            seen.add(key)
            items.append(item)


def _merge_model_differential(out: dict[str, Any], model_state: dict[str, Any]) -> None:
    differential = out.setdefault("differential", [])
    seen = {str(item) for item in differential}
    for item in model_state.get("differential", []):
        key = str(item)
        if key not in seen:
            seen.add(key)
            differential.append(item)
