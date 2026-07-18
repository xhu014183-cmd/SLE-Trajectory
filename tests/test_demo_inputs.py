from __future__ import annotations

import unittest

from scripts.run_sle_e2e_demo import call_llm, normalize_demo_payload


class DemoInputTests(unittest.TestCase):
    def test_batch_example_uses_nested_firewall_context(self) -> None:
        firewall_ctx = {"patient_id": "case-1", "_raw_input": {"patientId": "case-1"}}

        self.assertIs(normalize_demo_payload({"firewall_ctx": firewall_ctx}), firewall_ctx)

    def test_raw_host_payload_is_wrapped(self) -> None:
        raw = {"patientId": "case-2", "testResultInfos": []}

        self.assertEqual(
            normalize_demo_payload(raw),
            {"patient_id": "case-2", "_raw_input": raw},
        )

    def test_non_object_payload_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "JSON object"):
            normalize_demo_payload([{"patientId": "case-3"}])

    def test_disabled_llm_accepts_session_config_without_exposing_key(self) -> None:
        result = call_llm(
            [],
            disabled=True,
            base_url="https://example.test/v1",
            model="example-model",
            api_key="session-secret",
        )

        self.assertEqual(result["base_url"], "https://example.test/v1")
        self.assertEqual(result["model"], "example-model")
        self.assertNotIn("session-secret", str(result))


if __name__ == "__main__":
    unittest.main()
