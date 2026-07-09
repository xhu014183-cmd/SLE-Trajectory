from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.sle_state_engine import evaluate_case


class SleStateEngineTests(unittest.TestCase):
    def test_renal_flare_example(self) -> None:
        case = json.loads(Path("examples/renal_flare_case.input.json").read_text(encoding="utf-8"))
        state = evaluate_case(case)

        self.assertEqual(state["trajectory_state"], "renal_flare_suspected")
        self.assertEqual(state["confidence"], "high")
        self.assertTrue(any(item["finding"] == "UPCR above threshold and rising" for item in state["evidence"]))
        self.assertIn("missing_evidence", state)

    def test_single_snapshot_lowers_confidence(self) -> None:
        state = evaluate_case({
            "known_conditions": ["systemic lupus erythematosus", "lupus nephritis"],
            "symptoms": {},
            "infection_evidence": {},
            "labs": {
                "UPCR": [{"date": "2026-03-01", "value": 1.2, "unit": "g/g"}],
                "PCT": [{"date": "2026-03-01", "value": 0.03, "unit": "ng/mL"}],
            },
        })

        self.assertEqual(state["trajectory_state"], "renal_flare_suspected")
        self.assertIn(state["confidence"], {"low", "moderate"})
        self.assertIn("no longitudinal lab trend was provided", state["missing_evidence"])


if __name__ == "__main__":
    unittest.main()
