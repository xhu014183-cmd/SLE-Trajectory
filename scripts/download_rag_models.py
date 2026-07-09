from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local RAG models for the SLE guideline index.")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--embedding-out", default="bge-m3")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--reranker-out", default="bge-reranker-v2-m3")
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", ""))
    parser.add_argument("--skip-reranker", action="store_true")
    args = parser.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    from sentence_transformers import CrossEncoder, SentenceTransformer

    args.models_dir.mkdir(parents=True, exist_ok=True)

    embedding_path = args.models_dir / args.embedding_out
    if embedding_path.exists():
        print(f"Embedding model already exists: {embedding_path}")
    else:
        print(f"Downloading embedding model {args.embedding_model} -> {embedding_path}")
        model = SentenceTransformer(args.embedding_model, trust_remote_code=True)
        model.save(str(embedding_path))

    if not args.skip_reranker:
        reranker_path = args.models_dir / args.reranker_out
        if reranker_path.exists():
            print(f"Reranker model already exists: {reranker_path}")
        else:
            print(f"Downloading reranker model {args.reranker_model} -> {reranker_path}")
            reranker = CrossEncoder(args.reranker_model, trust_remote_code=True)
            reranker.save(str(reranker_path))

    print("RAG model download step completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
