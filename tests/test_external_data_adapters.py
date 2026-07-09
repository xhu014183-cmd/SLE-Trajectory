from __future__ import annotations

import json
import unittest

from src.sle_data_sources import SOURCES
from src.sle_gse65391_adapter import convert_prediction_rows
from src.sle_kaggle_adapters import age_group_from_age, build_autoimmune_mapping_rows, build_severity_baseline_rows
from src.sle_public_data_pipeline import build_feature_rows
from src.sle_synthetic_simulator import simulate_dataset
from src.sle_trajectory_outputs import (
    trajectory_from_flare_probability,
    trajectory_from_static_severity,
)


class ExternalDataAdapterTests(unittest.TestCase):
    def test_source_catalog_contains_expected_sources(self) -> None:
        self.assertIn("gse65391_flare_repo", SOURCES)
        self.assertIn("kaggle_sle_severity", SOURCES)
        self.assertIn("kaggle_autoimmune", SOURCES)

    def test_flare_probability_maps_to_trajectory_schema(self) -> None:
        state = trajectory_from_flare_probability(0.78)

        self.assertEqual(state["trajectory_state"], "non_renal_flare_likely")
        self.assertEqual(state["risk_probabilities"]["flare"], 0.78)
        self.assertEqual(state["source_population"]["age_group"], "pediatric")
        self.assertIn("do_not_say", state)

    def test_gse65391_prediction_rows_convert_to_t_trajectory(self) -> None:
        rows = convert_prediction_rows([
            {"patient_id": "p1", "visit_id": "v1", "flare_probability": "0.18"},
            {"patient_id": "p2", "visit_id": "v2", "flare_probability": "0.42"},
            {"patient_id": "p3", "visit_id": "v3", "flare_probability": "0.78"},
        ])

        self.assertEqual([row["trajectory_state"] for row in rows], [
            "remission_or_low_activity",
            "serologic_activity",
            "non_renal_flare_likely",
        ])
        payload = json.loads(rows[-1]["T_trajectory_json"])
        self.assertEqual(payload["risk_probabilities"]["flare"], 0.78)
        self.assertEqual(rows[-1]["source_age_group"], "pediatric")
        self.assertEqual(payload["source_population"]["age_group"], "pediatric")

    def test_static_kaggle_severity_adapter_marks_static_limitations(self) -> None:
        state = trajectory_from_static_severity("2")

        self.assertEqual(state["trajectory_state"], "severe_organ_threatening_flare")
        self.assertEqual(state["source_population"]["age_group"], "unknown")
        self.assertTrue(any("no longitudinal" in item for item in state["missing_evidence"]))

    def test_kaggle_severity_rows_build_baseline(self) -> None:
        rows = build_severity_baseline_rows([{
            "Anti_dsDNA": "180",
            "Complement_C3": "45",
            "Complement_C4": "8",
            "CRP": "20",
            "Platelets": "140",
            "UrineProtein": "1200",
            "Creatinine": "1.2",
            "eGFR": "75",
            "Severity": "2",
        }])

        self.assertEqual(rows[0]["static_trajectory_state"], "severe_organ_threatening_flare")
        self.assertEqual(rows[0]["source_age_group"], "unknown")

    def test_autoimmune_mapping_rows_include_age_group(self) -> None:
        rows = build_autoimmune_mapping_rows([{
            "Patient_ID": "p1",
            "Age": "16",
            "Diagnosis": "SLE",
            "Low-grade fever": "0",
            "Rashes and skin lesions": "1",
            "Stiffness in the joints": "0",
            "Joint pain": "1",
        }])

        self.assertEqual(rows[0]["age_group"], "pediatric")
        self.assertEqual(age_group_from_age("45"), "adult")

    def test_synthetic_simulator_outputs_pipeline_compatible_tables(self) -> None:
        lab_events, labels, states = simulate_dataset(patients=5, visits=4, seed=3)
        feature_rows = build_feature_rows(lab_events, labels)

        self.assertEqual(len(states), 20)
        self.assertEqual(len(feature_rows), 15)
        self.assertIn("age", labels[0])
        self.assertEqual(feature_rows[0]["age_group"], "adult")
        self.assertIn("trajectory_state", feature_rows[0])


if __name__ == "__main__":
    unittest.main()
