from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sle_rag import (
    DEFAULT_EMBEDDING_MODEL_DIR,
    DEFAULT_INDEX_DIR,
    DEFAULT_RERANKER_MODEL_DIR,
    format_hit,
    query_sle_rag,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Query the local SLE guideline RAG index.")
    parser.add_argument("query", nargs="?", default="SLE lupus nephritis flare UPCR complement anti-dsDNA management")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--embedding-model-dir", type=Path, default=DEFAULT_EMBEDDING_MODEL_DIR)
    parser.add_argument("--reranker-model-dir", type=Path, default=DEFAULT_RERANKER_MODEL_DIR)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--retrieve-k", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    hits = query_sle_rag(
        args.query,
        index_dir=args.index_dir,
        embedding_model_dir=args.embedding_model_dir,
        reranker_model_dir=None if args.no_rerank else args.reranker_model_dir,
        retrieve_k=args.retrieve_k,
        top_k=args.top_k,
    )
    for idx, hit in enumerate(hits, start=1):
        print(format_hit(hit, idx))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
