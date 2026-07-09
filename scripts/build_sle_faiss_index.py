from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sle_rag import DEFAULT_EMBEDDING_MODEL_DIR, DEFAULT_GUIDELINE_DIR, DEFAULT_INDEX_DIR, build_faiss_index


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a BGE-M3 FAISS index for SLE guideline markdown.")
    parser.add_argument("--guideline-dir", type=Path, default=DEFAULT_GUIDELINE_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--embedding-model-dir", type=Path, default=DEFAULT_EMBEDDING_MODEL_DIR)
    parser.add_argument("--chunk-chars", type=int, default=1200)
    parser.add_argument("--overlap-chars", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    manifest = build_faiss_index(
        guideline_dir=args.guideline_dir,
        index_dir=args.index_dir,
        embedding_model_dir=args.embedding_model_dir,
        chunk_chars=args.chunk_chars,
        overlap_chars=args.overlap_chars,
        batch_size=args.batch_size,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
