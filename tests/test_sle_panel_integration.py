from __future__ import annotations

import unittest

from tests.model_fixtures import configured_model_fixtures
from vendor.sle_panel.src.llm_service.core.panels.sle import SlePanel


class SlePanelIntegrationTests(unittest.TestCase):
    def test_extract_facts_attaches_trajectory_and_anchor_keeps_decision_tables(self) -> None:
        panel = SlePanel()
        ctx = {"_raw_input": {"testResultInfos": [
            {"systemTestItemName": "ANA", "result": "1:320", "reportDate": "2026-01-01"},
            {"systemTestItemName": "anti-dsDNA", "result": "100 IU/mL", "reportDate": "2026-01-01"},
            {"systemTestItemName": "anti-dsDNA", "result": "180 IU/mL", "reportDate": "2026-03-01"},
            {"systemTestItemName": "C3", "result": "0.80 g/L", "reportDate": "2026-01-01"},
            {"systemTestItemName": "C3", "result": "0.50 g/L", "reportDate": "2026-03-01"},
            {"systemTestItemName": "UPCR", "result": "0.40 g/g", "reportDate": "2026-01-01"},
            {"systemTestItemName": "UPCR", "result": "1.20 g/g", "reportDate": "2026-03-01"},
        ], "reportText": "系统性红斑狼疮，狼疮肾炎，蛋白尿，关节痛"}}

        facts = panel.extract_facts(ctx, "")
        anchor = panel.render_anchor(facts)

        self.assertIn("classification", facts.extracted)
        self.assertIn("I1_antibody_profile", facts.extracted)
        self.assertIn("I4_organ_involvement", facts.extracted)
        self.assertIn("T_trajectory", facts.extracted)
        self.assertEqual(facts.extracted["T_trajectory"]["trajectory_state"], "renal_flare_suspected")
        self.assertIn("病程趋势判断（SLE trajectory）", anchor)
        self.assertIn("疑似肾脏受累活动或肾功能恶化", anchor)
        self.assertIn("renal_flare_suspected", anchor)
        self.assertIn("profiles/sle", anchor)

    def test_anchor_renders_model_fusion_risk_blocks(self) -> None:
        with configured_model_fixtures():
            panel = SlePanel()
            ctx = {"_raw_input": {
                "age": 35,
                "testResultInfos": [
                    {"systemTestItemName": "ANA", "result": "1:320", "reportDate": "2026-01-01"},
                    {"systemTestItemName": "anti-dsDNA", "result": "100 IU/mL", "reportDate": "2026-01-01"},
                    {"systemTestItemName": "anti-dsDNA", "result": "220 IU/mL", "reportDate": "2026-03-01"},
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
                ],
                "reportText": "系统性红斑狼疮，狼疮肾炎，蛋白尿，发热，肺炎，癫痫。",
            }}

            facts = panel.extract_facts(ctx, "")
            anchor = panel.render_anchor(facts)
            trajectory = facts.extracted["T_trajectory"]

            self.assertIn("model_fusion", trajectory)
            self.assertIn("当前状态小模型", anchor)
            self.assertIn("Binary 风险门", anchor)
            self.assertIn("90天状态转移风险", anchor)
            self.assertIn("风险驱动因素", anchor)

    def test_negated_clinical_text_does_not_trigger_panel_features(self) -> None:
        panel = SlePanel()
        ctx = {"_raw_input": {
            "testResultInfos": [
                {"systemTestItemName": "ANA", "result": "1:320 阳性", "reportDate": "2026-01-15"},
                {"systemTestItemName": "抗双链DNA抗体", "result": "阳性 60 IU/mL", "reportDate": "2026-01-15"},
                {"systemTestItemName": "抗双链DNA抗体", "result": "阳性 145 IU/mL", "reportDate": "2026-04-15"},
                {"systemTestItemName": "补体C3", "result": "0.90 g/L", "reportDate": "2026-01-15"},
                {"systemTestItemName": "补体C3", "result": "0.62 g/L", "reportDate": "2026-04-15"},
                {"systemTestItemName": "补体C4", "result": "0.18 g/L", "reportDate": "2026-01-15"},
                {"systemTestItemName": "补体C4", "result": "0.10 g/L", "reportDate": "2026-04-15"},
                {"systemTestItemName": "UPCR", "result": "0.12 g/g", "reportDate": "2026-01-15"},
                {"systemTestItemName": "UPCR", "result": "0.16 g/g", "reportDate": "2026-04-15"},
            ],
            "reportText": "SLE随访，抗dsDNA升高、补体下降，但无蛋白尿增加、无血尿、无发热，暂无明确器官受累恶化。",
            "clinicalInformation": {
                "symptoms": "无明显新发皮疹、关节痛、发热或神经系统症状。",
                "other": "尿蛋白维持低水平。"
            },
        }}

        facts = panel.extract_facts(ctx, "")
        matched = set(facts.extracted["classification"]["matched_criteria"])
        trajectory = facts.extracted["T_trajectory"]

        self.assertNotIn("fever", matched)
        self.assertNotIn("joint_involvement", matched)
        self.assertNotIn("proteinuria_gt_0_5g", matched)
        self.assertNotIn("肾脏", facts.extracted["I4_organ_involvement"])
        self.assertEqual(trajectory["trajectory_state"], "serologic_activity")


if __name__ == "__main__":
    unittest.main()
