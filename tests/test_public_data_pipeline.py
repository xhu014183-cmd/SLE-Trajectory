from __future__ import annotations

import unittest
from pathlib import Path

from src.sle_public_data_pipeline import (
    auprc,
    auroc,
    build_feature_rows,
    brier_score,
    evaluate_scores,
    patient_split,
    read_csv_rows,
)


class PublicDataPipelineTests(unittest.TestCase):
    def test_demo_feature_rows_and_metrics(self) -> None:
        events = read_csv_rows(Path("examples/public_data_demo/lab_events.csv"))
        labels = read_csv_rows(Path("examples/public_data_demo/labels.csv"))

        rows = build_feature_rows(events, labels)

        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["trajectory_state"], "renal_flare_suspected")
        self.assertEqual(rows[1]["trajectory_state"], "infection_mimic_or_overlap")
        self.assertEqual(rows[0]["age_group"], "adult")
        self.assertEqual(patient_split("demo_001"), patient_split("demo_001"))

        metrics = evaluate_scores(rows, "target_renal_flare_90d", "weak_renal_flare_score")
        self.assertEqual(metrics["n"], 3)
        self.assertEqual(metrics["positives"], 1)
        self.assertIsNotNone(metrics["auroc"])
        self.assertIsNotNone(metrics["auprc"])
        self.assertIsNotNone(metrics["brier"])

    def test_metric_helpers(self) -> None:
        y = [1, 0, 1, 0]
        scores = [0.9, 0.1, 0.8, 0.2]

        self.assertEqual(auroc(y, scores), 1.0)
        self.assertEqual(auprc(y, scores), 1.0)
        self.assertAlmostEqual(brier_score(y, scores), 0.025)


if __name__ == "__main__":
    unittest.main()
