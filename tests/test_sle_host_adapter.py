from __future__ import annotations

import unittest

from src.sle_host_adapter import build_case_from_host_facts, evaluate_from_host_facts


class SleHostAdapterTests(unittest.TestCase):
    def test_multitime_labs_produce_renal_trajectory(self) -> None:
        extracted = {
            "classification": {"matched_criteria": ["joint_involvement", "proteinuria"]},
            "I1_antibody_profile": {"anti_dsdna_or_sm": True},
            "I2_complement": {"low": True},
            "I4_organ_involvement": ["肾脏", "关节肌肉"],
        }
        ctx = {"_raw_input": {"testResultInfos": [
            {"systemTestItemName": "anti-dsDNA", "result": "100 IU/mL", "reportDate": "2026-01-01"},
            {"systemTestItemName": "anti-dsDNA", "result": "180 IU/mL", "reportDate": "2026-03-01"},
            {"systemTestItemName": "C3", "result": "0.80 g/L", "reportDate": "2026-01-01"},
            {"systemTestItemName": "C3", "result": "0.50 g/L", "reportDate": "2026-03-01"},
            {"systemTestItemName": "C4", "result": "0.14 g/L", "reportDate": "2026-01-01"},
            {"systemTestItemName": "C4", "result": "0.07 g/L", "reportDate": "2026-03-01"},
            {"systemTestItemName": "UPCR", "result": "0.40 g/g", "reportDate": "2026-01-01"},
            {"systemTestItemName": "UPCR", "result": "1.20 g/g", "reportDate": "2026-03-01"},
            {"systemTestItemName": "creatinine", "result": "70 umol/L", "reportDate": "2026-01-01"},
            {"systemTestItemName": "creatinine", "result": "96 umol/L", "reportDate": "2026-03-01"},
            {"systemTestItemName": "eGFR", "result": "100 mL/min/1.73m2", "reportDate": "2026-01-01"},
            {"systemTestItemName": "eGFR", "result": "72 mL/min/1.73m2", "reportDate": "2026-03-01"},
        ], "reportText": "系统性红斑狼疮，狼疮肾炎，蛋白尿，关节痛"}}

        state = evaluate_from_host_facts(extracted, ctx)

        self.assertEqual(state["trajectory_state"], "renal_flare_suspected")
        self.assertEqual(state["confidence"], "high")
        self.assertTrue(state["evidence"])

    def test_infection_signal_takes_priority(self) -> None:
        extracted = {"I4_organ_involvement": ["肾脏"], "classification": {"matched_criteria": []}}
        ctx = {"_raw_input": {"testResultInfos": [
            {"systemTestItemName": "PCT", "result": "1.2 ng/mL", "reportDate": "2026-03-01"},
            {"systemTestItemName": "CRP", "result": "90 mg/L", "reportDate": "2026-03-01"},
        ], "reportText": "发热，肺炎，尿路感染"}}

        state = evaluate_from_host_facts(extracted, ctx)

        self.assertEqual(state["trajectory_state"], "infection_mimic_or_overlap")
        self.assertEqual(state["infection_overlap"]["status"], "likely")

    def test_negated_text_does_not_create_adapter_signals(self) -> None:
        extracted = {"I4_organ_involvement": [], "classification": {"matched_criteria": []}}
        ctx = {"_raw_input": {
            "reportText": "SLE随访，无发热、无血尿、无肺炎、无尿路感染，未提供尿蛋白趋势。",
            "clinicalInformation": {"symptoms": "无明显新发皮疹、关节痛、发热。"},
            "testResultInfos": [],
        }}

        case = build_case_from_host_facts(extracted, ctx)

        self.assertFalse(case["symptoms"]["fever"])
        self.assertFalse(case["symptoms"]["arthritis_active"])
        self.assertFalse(case["infection_evidence"]["localizing_infection"])
        self.assertFalse(case["urine_sediment"]["active"])
        self.assertEqual(case["known_conditions"], ["systemic lupus erythematosus"])

    def test_sle_disease_name_red_斑_does_not_create_active_rash(self) -> None:
        extracted = {"I4_organ_involvement": [], "classification": {"matched_criteria": []}}
        ctx = {"_raw_input": {
            "reportText": "系统性红斑狼疮随访，暂无新发皮疹。",
            "testResultInfos": [],
        }}

        case = build_case_from_host_facts(extracted, ctx)

        self.assertFalse(case["symptoms"]["rash_active"])


if __name__ == "__main__":
    unittest.main()
