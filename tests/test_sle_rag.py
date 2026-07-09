from __future__ import annotations

import os
import unittest
from pathlib import Path

from src.sle_rag import load_guideline_chunks
from src.sle_rag_adapter import apply_guideline_rag_overlay, build_guideline_query


class SleRagTests(unittest.TestCase):
    def test_guideline_markdown_chunks_are_available(self) -> None:
        guideline_dir = Path("data/rag/sle_guidelines")
        if not any(guideline_dir.glob("*.md")):
            self.skipTest("local guideline markdown files are not present")
        chunks = load_guideline_chunks(guideline_dir, chunk_chars=1000, overlap_chars=120)

        self.assertGreater(len(chunks), 100)
        self.assertTrue(any("lupus" in chunk.text.lower() or "狼疮" in chunk.text for chunk in chunks))
        self.assertTrue(any("nephritis" in chunk.text.lower() or "肾炎" in chunk.text for chunk in chunks))

    def test_renal_trajectory_query_contains_guideline_terms(self) -> None:
        query = build_guideline_query(
            {
                "trajectory_state": "renal_flare_suspected",
                "evidence": [{"finding": "UPCR above threshold and rising"}],
                "next_gate": ["repeat UPCR", "urine sediment microscopy"],
                "infection_overlap": {"status": "unknown"},
            },
            {"I4_organ_involvement": ["renal"]},
        )

        self.assertIn("狼疮肾炎", query)
        self.assertIn("UPCR", query)
        self.assertIn("anti-dsDNA", query)

    def test_rag_overlay_is_disabled_by_default(self) -> None:
        old = os.environ.pop("SLE_RAG_ENABLED", None)
        try:
            state = {"trajectory_state": "renal_flare_suspected"}
            self.assertEqual(apply_guideline_rag_overlay(state, {}, {}), state)
        finally:
            if old is not None:
                os.environ["SLE_RAG_ENABLED"] = old


if __name__ == "__main__":
    unittest.main()
