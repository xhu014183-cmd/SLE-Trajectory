from __future__ import annotations

import unittest

from scripts.sle_pubmed_case_extractor import _extract_qualitative_evidence
from src.sle_state_engine_v2 import evaluate_case


class SleStateEngineV2Tests(unittest.TestCase):
    def test_short_pres_and_aps_tokens_do_not_match_inside_words(self) -> None:
        evidence = _extract_qualitative_evidence(
            "The patient presented with relapsing lupus nephritis and proteinuria."
        )

        self.assertFalse(evidence["neuropsychiatric"])
        self.assertFalse(evidence["thrombosis_aps"])
        self.assertTrue(evidence["proteinuria_present"])

    def test_renal_qualitative_evidence_beats_weak_topic_flags(self) -> None:
        state = evaluate_case({
            "known_conditions": ["systemic lupus erythematosus", "lupus nephritis"],
            "symptoms": {
                "fever": False,
                "rash_active": False,
                "arthritis_active": False,
                "serositis_active": False,
                "neurologic_signal": False,
                "pulmonary_hemorrhage_signal": False,
            },
            "infection_evidence": {
                "culture_positive": False,
                "pyuria": False,
                "localizing_infection": False,
            },
            "urine_sediment": {"active": True},
            "renal_context": {
                "known_lupus_nephritis": True,
                "biopsy_performed": True,
                "baseline_ckd": False,
                "nephrotic_syndrome": True,
            },
            "labs": {
                "UPCR": [{"date": "reported", "value": 1.4, "unit": "g/g"}],
                "C3": [{"date": "reported", "value": 0.4, "unit": "g/L"}],
                "C4": [],
                "anti_dsDNA": [],
                "creatinine": [],
                "eGFR": [],
                "PCT": [],
                "CRP": [],
                "platelet": [],
            },
            "pubmed_assist": {
                "pubmed_topic_flags": {
                    "case_report": True,
                    "lupus_nephritis": True,
                    "renal": True,
                    "infection": False,
                    "neuropsychiatric": True,
                    "thrombosis_aps": True,
                    "renal_transplant_or_esrd": False,
                    "treatment_response": False,
                }
            },
            "qualitative_evidence": {
                "anti_dsDNA_positive": False,
                "anti_dsDNA_rising": False,
                "hypocomplementemia": True,
                "complement_decreasing": False,
                "proteinuria_present": True,
                "proteinuria_worsening": True,
                "hematuria_present": True,
                "renal_biopsy_active_ln": True,
                "renal_function_worsening": False,
                "infection_described": False,
                "treatment_response": False,
                "remission_described": False,
                "thrombosis_aps": False,
                "neuropsychiatric": False,
                "renal_transplant_or_esrd": False,
            },
        })

        self.assertEqual(state["trajectory_state"], "renal_flare_suspected")
        self.assertGreater(state["state_scores"]["renal_flare_suspected"], state["state_scores"]["severe_organ_threatening_flare"])


if __name__ == "__main__":
    unittest.main()
