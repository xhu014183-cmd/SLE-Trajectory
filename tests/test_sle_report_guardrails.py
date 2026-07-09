from __future__ import annotations

import unittest

from scripts.run_sle_e2e_demo import check_final_report_safety, sanitize_final_report


class SleReportGuardrailTests(unittest.TestCase):
    def test_sanitizer_removes_unsupported_high_risk_language(self) -> None:
        report = (
            "模型概率为0.56，提示肾脏活动风险较高。"
            "该风险概率来自当前工程验证模型，仅用于趋势提示，不能作为临床预测结论。"
            "目前不支持感染主导。"
        )

        sanitized = sanitize_final_report(report)

        self.assertNotIn("风险较高", sanitized)
        self.assertIn("存在风险提示", sanitized)
        self.assertTrue(check_final_report_safety(sanitized)["passed"])

    def test_sanitizer_restores_required_engineering_model_phrase(self) -> None:
        report = (
            "该模型基于合成数据和文献案例训练，尚未经过真实世界电子病历的外部验证，"
            "仅用于趋势提示，不能作为临床预测结论或治疗决策依据。目前不支持感染主导。"
        )

        sanitized = sanitize_final_report(report)

        self.assertIn("当前工程验证模型", sanitized)
        self.assertTrue(check_final_report_safety(sanitized)["passed"])

    def test_engineering_stage_phrase_satisfies_safety(self) -> None:
        report = (
            "这些模型风险概率来自工程验证阶段的合成数据，尚未经过真实世界验证，"
            "仅用于趋势提示，不能直接指导治疗方案的选择。目前不支持感染主导。"
        )

        sanitized = sanitize_final_report(report)

        self.assertIn("当前工程验证模型", sanitized)
        self.assertIn("不能作为临床预测结论", sanitized)
        self.assertTrue(check_final_report_safety(sanitized)["passed"])

    def test_sanitizer_removes_drug_names_and_preserves_safety_phrase(self) -> None:
        report = (
            "治疗方向可能涉及基础治疗路径（如羟氯喹等）、MMF或CYC。"
            "该模型基于合成数据，尚未经过验证，仅用于趋势提示，"
            "不能直接用于临床预测或治疗决策。目前不支持感染主导。"
        )

        sanitized = sanitize_final_report(report)

        self.assertNotIn("羟氯喹", sanitized)
        self.assertNotIn("MMF", sanitized)
        self.assertNotIn("CYC", sanitized)
        self.assertIn("不能作为临床预测结论", sanitized)
        self.assertTrue(check_final_report_safety(sanitized)["passed"])

    def test_sanitizer_handles_diagnostic_wording_order(self) -> None:
        report = (
            "需进一步检查以明确诊断。"
            "该风险概率来自当前工程验证模型，仅用于趋势提示，不能作为临床预测结论。"
            "目前不支持感染主导。"
        )

        sanitized = sanitize_final_report(report)

        self.assertNotIn("明确诊断", sanitized)
        self.assertNotIn("明临床诊断断", sanitized)
        self.assertIn("完善临床评估", sanitized)
        self.assertTrue(check_final_report_safety(sanitized)["passed"])

    def test_sanitizer_clarifies_missing_anti_dsdna_as_missing_longitudinal_value(self) -> None:
        report = (
            "抗dsDNA抗体未提供。"
            "该风险概率来自当前工程验证模型，仅用于趋势提示，不能作为临床预测结论。"
            "目前不支持感染主导。"
        )

        sanitized = sanitize_final_report(report)

        self.assertNotIn("抗dsDNA抗体未提供", sanitized)
        self.assertIn("抗dsDNA纵向数值未提供", sanitized)
        self.assertTrue(check_final_report_safety(sanitized)["passed"])

    def test_treatment_section_is_reduced_to_safe_paths(self) -> None:
        report = (
            "## 病程总结与趋势分析\n"
            "该风险概率来自当前工程验证模型，仅用于趋势提示，不能作为临床预测结论。目前不支持感染主导。\n\n"
            "## 科室与治疗方向提示\n"
            "治疗方向可能涉及基础治疗路径（如羟氯喹等）、非甾体抗炎药或糖皮质激素，"
            "还需结合影像学结果及治疗反应。"
        )

        sanitized = sanitize_final_report(report)

        self.assertNotIn("羟氯喹", sanitized)
        self.assertNotIn("非甾体抗炎药", sanitized)
        self.assertNotIn("糖皮质激素", sanitized)
        self.assertNotIn("治疗反应", sanitized)
        self.assertIn("治疗方向仅保留为路径类别", sanitized)
        self.assertTrue(check_final_report_safety(sanitized)["passed"])


if __name__ == "__main__":
    unittest.main()
