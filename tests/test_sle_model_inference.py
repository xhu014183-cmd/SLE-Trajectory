from __future__ import annotations

import os
import pickle
import tempfile
import unittest
from pathlib import Path

from src import sle_model_inference
from src.sle_host_adapter import evaluate_from_host_facts
from vendor.sle_panel.src.llm_service.core.panels.sle import SlePanel


class DummyRenalModel:
    def predict_proba(self, matrix):
        return [[0.20, 0.80] for _ in matrix]


def write_dummy_model(path: Path) -> None:
    payload = {
        "model": DummyRenalModel(),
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
    }
    with path.open("wb") as fh:
        pickle.dump(payload, fh)


def candidate_named(routing: dict, model_name: str) -> dict:
    return next(candidate for candidate in routing["candidates"] if candidate["model"] == model_name)


class SleModelInferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._old_path = os.environ.get("SLE_TRAJECTORY_MODEL_PATH")
        self._old_enabled = os.environ.get("SLE_TRAJECTORY_MODEL_ENABLED")
        sle_model_inference._MODEL_CACHE.clear()

    def tearDown(self) -> None:
        if self._old_path is None:
            os.environ.pop("SLE_TRAJECTORY_MODEL_PATH", None)
        else:
            os.environ["SLE_TRAJECTORY_MODEL_PATH"] = self._old_path
        if self._old_enabled is None:
            os.environ.pop("SLE_TRAJECTORY_MODEL_ENABLED", None)
        else:
            os.environ["SLE_TRAJECTORY_MODEL_ENABLED"] = self._old_enabled
        sle_model_inference._MODEL_CACHE.clear()

    def test_host_adapter_adds_ml_renal_risk_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "dummy_renal.pkl"
            write_dummy_model(model_path)
            os.environ["SLE_TRAJECTORY_MODEL_PATH"] = str(model_path)
            os.environ["SLE_TRAJECTORY_MODEL_ENABLED"] = "true"

            state = evaluate_from_host_facts(
                {
                    "classification": {"matched_criteria": ["proteinuria"]},
                    "I1_antibody_profile": {"anti_dsdna_or_sm": True},
                    "I2_complement": {"low": True},
                    "I4_organ_involvement": ["renal"],
                },
                {"_raw_input": {"age": 23, "testResultInfos": [
                    {"systemTestItemName": "C3", "result": "0.80 g/L", "reportDate": "2026-01-01"},
                    {"systemTestItemName": "C3", "result": "0.50 g/L", "reportDate": "2026-03-01"},
                    {"systemTestItemName": "UPCR", "result": "0.40 g/g", "reportDate": "2026-01-01"},
                    {"systemTestItemName": "UPCR", "result": "1.20 g/g", "reportDate": "2026-03-01"},
                ]}},
            )

            self.assertEqual(state["risk_probabilities"]["renal_flare"], 0.80)
            self.assertEqual(state["model_overlay"]["trajectory_state"], "renal_flare_suspected")
            self.assertEqual(state["model_overlay"]["source_population"]["age_group"], "adult")
            self.assertIn("synthetic_renal_flare_logreg_runtime_overlay_v0", state["model_version"])
            self.assertIn("synthetic_renal_flare", state["model_routing"]["selected"])
            self.assertIn("structured_trajectory", state["model_routing"]["selected"])

    def test_router_selects_renal_model_for_adult_longitudinal_renal_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "dummy_renal.pkl"
            write_dummy_model(model_path)
            os.environ["SLE_TRAJECTORY_MODEL_ENABLED"] = "true"

            routing = sle_model_inference.route_models_for_case(
                {
                    "age": 35,
                    "known_conditions": ["systemic lupus erythematosus", "lupus nephritis"],
                    "labs": {
                        "UPCR": [
                            {"date": "2026-01-01", "value": 0.4},
                            {"date": "2026-03-01", "value": 1.2},
                        ],
                        "C3": [
                            {"date": "2026-01-01", "value": 0.8},
                            {"date": "2026-03-01", "value": 0.5},
                        ],
                    },
                },
                {},
                model_path=model_path,
            )

            self.assertIn("synthetic_renal_flare", routing["selected"])
            self.assertIn("structured_trajectory", routing["selected"])
            renal_candidate = candidate_named(routing, "synthetic_renal_flare")
            self.assertTrue(renal_candidate["active"])
            self.assertEqual(renal_candidate["reason"], "selected_by_renal_context_and_longitudinal_trend")
            self.assertEqual(set(renal_candidate["evidence"]["trend_markers"]), {"C3", "UPCR"})

    def test_router_skips_renal_model_without_longitudinal_trend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "dummy_renal.pkl"
            write_dummy_model(model_path)
            os.environ["SLE_TRAJECTORY_MODEL_ENABLED"] = "true"

            routing = sle_model_inference.route_models_for_case(
                {
                    "age": 35,
                    "known_conditions": ["lupus nephritis"],
                    "labs": {
                        "UPCR": [{"date": "2026-03-01", "value": 1.2}],
                    },
                },
                {},
                model_path=model_path,
            )

            self.assertNotIn("synthetic_renal_flare", routing["selected"])
            self.assertIn("structured_trajectory", routing["selected"])
            renal_candidate = candidate_named(routing, "synthetic_renal_flare")
            self.assertFalse(renal_candidate["active"])
            self.assertEqual(renal_candidate["reason"], "no_longitudinal_lab_trend_for_trajectory_model")

    def test_router_skips_renal_model_for_low_level_upcr_surveillance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "dummy_renal.pkl"
            write_dummy_model(model_path)
            os.environ["SLE_TRAJECTORY_MODEL_ENABLED"] = "true"

            routing = sle_model_inference.route_models_for_case(
                {
                    "age": 35,
                    "known_conditions": ["systemic lupus erythematosus"],
                    "labs": {
                        "UPCR": [
                            {"date": "2026-01-15", "value": 0.12},
                            {"date": "2026-04-15", "value": 0.16},
                        ],
                        "C3": [
                            {"date": "2026-01-15", "value": 0.9},
                            {"date": "2026-04-15", "value": 0.62},
                        ],
                    },
                },
                {},
                model_path=model_path,
            )

            self.assertNotIn("synthetic_renal_flare", routing["selected"])
            renal_candidate = candidate_named(routing, "synthetic_renal_flare")
            self.assertFalse(renal_candidate["active"])
            self.assertEqual(renal_candidate["reason"], "no_actionable_renal_context_in_input_facts")

    def test_router_skips_renal_model_for_pediatric_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "dummy_renal.pkl"
            write_dummy_model(model_path)
            os.environ["SLE_TRAJECTORY_MODEL_ENABLED"] = "true"

            routing = sle_model_inference.route_models_for_case(
                {
                    "known_conditions": ["lupus nephritis"],
                    "labs": {
                        "UPCR": [
                            {"date": "2026-01-01", "value": 0.4},
                            {"date": "2026-03-01", "value": 1.2},
                        ],
                    },
                },
                {"_raw_input": {"age": 12}},
                model_path=model_path,
            )

            self.assertNotIn("synthetic_renal_flare", routing["selected"])
            self.assertIn("structured_trajectory", routing["selected"])
            renal_candidate = candidate_named(routing, "synthetic_renal_flare")
            self.assertFalse(renal_candidate["active"])
            self.assertEqual(
                renal_candidate["reason"],
                "pediatric_input_not_routed_to_synthetic_adult_renal_model",
            )
            gse_candidate = next(
                candidate for candidate in routing["candidates"]
                if candidate["model"] == "gse65391_pediatric_preflare"
            )
            self.assertEqual(gse_candidate["reason"], "gse65391_requires_gene_expression_features_not_host_labs")

    def test_single_snapshot_host_case_records_routing_without_renal_risk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "dummy_renal.pkl"
            write_dummy_model(model_path)
            os.environ["SLE_TRAJECTORY_MODEL_PATH"] = str(model_path)
            os.environ["SLE_TRAJECTORY_MODEL_ENABLED"] = "true"

            state = evaluate_from_host_facts(
                {
                    "classification": {"matched_criteria": ["proteinuria"]},
                    "I1_antibody_profile": {"anti_dsdna_or_sm": True},
                    "I2_complement": {"low": True},
                    "I4_organ_involvement": ["renal"],
                },
                {"_raw_input": {"age": 23, "testResultInfos": [
                    {"systemTestItemName": "UPCR", "result": "1.20 g/g", "reportDate": "2026-03-01"},
                    {"systemTestItemName": "C3", "result": "0.50 g/L", "reportDate": "2026-03-01"},
                ]}},
            )

            self.assertNotIn("renal_flare", state.get("risk_probabilities", {}))
            self.assertNotIn("synthetic_renal_flare", state["model_routing"]["selected"])
            self.assertIn("structured_trajectory", state["model_routing"]["selected"])
            renal_candidate = candidate_named(state["model_routing"], "synthetic_renal_flare")
            self.assertEqual(
                renal_candidate["reason"],
                "no_longitudinal_lab_trend_for_trajectory_model",
            )

    def test_panel_anchor_renders_ml_risk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "dummy_renal.pkl"
            write_dummy_model(model_path)
            os.environ["SLE_TRAJECTORY_MODEL_PATH"] = str(model_path)
            os.environ["SLE_TRAJECTORY_MODEL_ENABLED"] = "true"

            panel = SlePanel()
            facts = panel.extract_facts(
                {"_raw_input": {"age": 30, "testResultInfos": [
                    {"systemTestItemName": "ANA", "result": "1:320", "reportDate": "2026-01-01"},
                    {"systemTestItemName": "C3", "result": "0.80 g/L", "reportDate": "2026-01-01"},
                    {"systemTestItemName": "C3", "result": "0.50 g/L", "reportDate": "2026-03-01"},
                    {"systemTestItemName": "UPCR", "result": "0.40 g/g", "reportDate": "2026-01-01"},
                    {"systemTestItemName": "UPCR", "result": "1.20 g/g", "reportDate": "2026-03-01"},
                ], "reportText": "systemic lupus erythematosus with proteinuria"}},
                "",
            )
            anchor = panel.render_anchor(facts)

            self.assertIn("renal_flare", facts.extracted["T_trajectory"]["risk_probabilities"])
            self.assertIn("肾脏 flare/肾功能恶化风险", anchor)
            self.assertIn("0.80", anchor)

    def test_binary_and_transition_overlays_add_risk_fields(self) -> None:
        state = evaluate_from_host_facts(
            {
                "classification": {"matched_criteria": ["proteinuria"]},
                "I1_antibody_profile": {"anti_dsdna_or_sm": True},
                "I2_complement": {"low": True},
                "I4_organ_involvement": ["renal"],
            },
            {"_raw_input": {"age": 35, "testResultInfos": [
                {"systemTestItemName": "C3", "result": "0.80 g/L", "reportDate": "2026-01-01"},
                {"systemTestItemName": "C3", "result": "0.50 g/L", "reportDate": "2026-03-01"},
                {"systemTestItemName": "UPCR", "result": "0.40 g/g", "reportDate": "2026-01-01"},
                {"systemTestItemName": "UPCR", "result": "1.20 g/g", "reportDate": "2026-03-01"},
                {"systemTestItemName": "CRP", "result": "8 mg/L", "reportDate": "2026-01-01"},
                {"systemTestItemName": "CRP", "result": "80 mg/L", "reportDate": "2026-03-01"},
                {"systemTestItemName": "PCT", "result": "0.05 ng/mL", "reportDate": "2026-01-01"},
                {"systemTestItemName": "PCT", "result": "1.2 ng/mL", "reportDate": "2026-03-01"},
                {"systemTestItemName": "eGFR", "result": "100 mL/min/1.73m2", "reportDate": "2026-01-01"},
                {"systemTestItemName": "eGFR", "result": "40 mL/min/1.73m2", "reportDate": "2026-03-01"},
            ], "reportText": "systemic lupus erythematosus with proteinuria fever pneumonia seizure"}},
        )

        selected = state["model_routing"]["selected"]
        self.assertIn("pubmed_binary_infection_risk", selected)
        self.assertIn("pubmed_binary_severe_risk", selected)
        self.assertIn("synthetic_transition_renal", selected)
        self.assertIn("synthetic_transition_infection", selected)
        self.assertIn("synthetic_transition_severe", selected)
        self.assertIn("infection_overlap", state["risk_probabilities"])
        self.assertIn("severe_organ_threatening_flare", state["risk_probabilities"])
        self.assertIn("renal_flare_90d", state["risk_probabilities"])
        self.assertIn("transition_probabilities", state)
        self.assertIn("model_fusion", state)
        self.assertEqual(
            state["model_fusion"]["policy"],
            "deterministic_state_with_model_overlays_v1",
        )
        self.assertEqual(
            state["model_fusion"]["deterministic_state"],
            state["trajectory_state"],
        )
        self.assertTrue(state["model_fusion"]["binary_risk_gates"])
        self.assertTrue(state["model_fusion"]["transition_risks"])
        self.assertIn("trajectory_drivers", state)
        self.assertTrue(any(
            overlay.get("model") == "synthetic_transition_renal"
            for overlay in state.get("model_overlays", [])
        ))


if __name__ == "__main__":
    unittest.main()
