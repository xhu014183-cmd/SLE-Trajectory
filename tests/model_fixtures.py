from __future__ import annotations

import os
import pickle
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from src import sle_model_inference


class DummyProbabilityModel:
    def __init__(self, positive_probability: float = 0.80) -> None:
        self.positive_probability = positive_probability

    def predict_proba(self, matrix):
        negative = 1.0 - self.positive_probability
        return [[negative, self.positive_probability] for _ in matrix]


class DummyVectorizer:
    def transform(self, rows):
        return rows


MODEL_ENV = {
    "SLE_TRAJECTORY_MODEL_PATH": "renal.pkl",
    "SLE_STRUCTURED_MODEL_PATH": "structured.pkl",
    "SLE_BINARY_INFECTION_MODEL_PATH": "binary_infection.pkl",
    "SLE_BINARY_SEVERE_MODEL_PATH": "binary_severe.pkl",
    "SLE_TRANSITION_RENAL_MODEL_PATH": "transition_renal.pkl",
    "SLE_TRANSITION_INFECTION_MODEL_PATH": "transition_infection.pkl",
    "SLE_TRANSITION_SEVERE_MODEL_PATH": "transition_severe.pkl",
}

MODEL_FLAGS = (
    "SLE_TRAJECTORY_MODEL_ENABLED",
    "SLE_STRUCTURED_MODEL_ENABLED",
    "SLE_BINARY_INFECTION_MODEL_ENABLED",
    "SLE_BINARY_SEVERE_MODEL_ENABLED",
    "SLE_TRANSITION_RENAL_MODEL_ENABLED",
    "SLE_TRANSITION_INFECTION_MODEL_ENABLED",
    "SLE_TRANSITION_SEVERE_MODEL_ENABLED",
)


def write_dummy_renal_model(path: Path) -> None:
    _write_pickle(path, {
        "model": DummyProbabilityModel(),
        "feature_columns": [
            "UPCR_latest",
            "UPCR_missing",
            "UPCR_relative_change",
            "C3_latest",
            "C3_missing",
            "C3_relative_change",
            "age",
        ],
        "classes": ["0", "1"],
        "metrics": {"task": "synthetic_renal_flare_trajectory"},
    })


def _write_all_fixtures(root: Path) -> None:
    write_dummy_renal_model(root / MODEL_ENV["SLE_TRAJECTORY_MODEL_PATH"])
    _write_pickle(root / MODEL_ENV["SLE_STRUCTURED_MODEL_PATH"], {
        "model": DummyProbabilityModel(),
        "vectorizers": {"structured": DummyVectorizer()},
        "classes": ["remission_or_low_activity", "renal_flare_suspected"],
        "metrics": {"model_version": "test_structured_model"},
    })
    for task in ("infection", "severe"):
        _write_pickle(root / MODEL_ENV[f"SLE_BINARY_{task.upper()}_MODEL_PATH"], {
            "model": DummyProbabilityModel(0.75),
            "vectorizer": DummyVectorizer(),
            "classes": ["0", "1"],
            "positive_label": task,
            "metrics": {"model_version": f"test_binary_{task}"},
        })
    for task in ("renal", "infection", "severe"):
        _write_pickle(root / MODEL_ENV[f"SLE_TRANSITION_{task.upper()}_MODEL_PATH"], {
            "model": DummyProbabilityModel(0.70),
            "feature_columns": ["UPCR_latest", "C3_latest", "CRP_latest", "PCT_latest", "age"],
            "classes": ["0", "1"],
            "metrics": {"model_version": f"test_transition_{task}"},
        })


@contextmanager
def configured_model_fixtures() -> Iterator[Path]:
    keys = [*MODEL_ENV, *MODEL_FLAGS]
    old_values = {key: os.environ.get(key) for key in keys}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_all_fixtures(root)
        for key, filename in MODEL_ENV.items():
            os.environ[key] = str(root / filename)
        for key in MODEL_FLAGS:
            os.environ[key] = "true"
        sle_model_inference._MODEL_CACHE.clear()
        try:
            yield root
        finally:
            for key, value in old_values.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            sle_model_inference._MODEL_CACHE.clear()


def _write_pickle(path: Path, payload: dict) -> None:
    with path.open("wb") as fh:
        pickle.dump(payload, fh)
