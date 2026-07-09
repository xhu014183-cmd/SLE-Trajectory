from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_GUIDELINE_DIR = Path("data/rag/sle_guidelines")
DEFAULT_INDEX_DIR = Path("data/rag/faiss_index_sle_bge_m3")
DEFAULT_EMBEDDING_MODEL_DIR = Path("models/bge-m3")
DEFAULT_RERANKER_MODEL_DIR = Path("models/bge-reranker-v2-m3")


@dataclass(frozen=True)
class RagChunk:
    chunk_id: str
    source: str
    title: str
    section: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "title": self.title,
            "section": self.section,
            "text": self.text,
        }


def load_guideline_chunks(
    guideline_dir: Path,
    *,
    chunk_chars: int = 1200,
    overlap_chars: int = 180,
) -> list[RagChunk]:
    chunks: list[RagChunk] = []
    for path in sorted(guideline_dir.glob("*.md")):
        text = normalize_markdown(path.read_text(encoding="utf-8-sig"))
        title = extract_title(text, fallback=path.stem)
        for idx, chunk in enumerate(chunk_markdown(text, chunk_chars=chunk_chars, overlap_chars=overlap_chars)):
            if not is_meaningful_chunk(chunk["text"]):
                continue
            chunks.append(
                RagChunk(
                    chunk_id=f"{path.stem}::{idx:04d}",
                    source=path.name,
                    title=title,
                    section=chunk["section"],
                    text=chunk["text"],
                )
            )
    return chunks


def is_meaningful_chunk(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    letters = re.findall(r"[\w\u4e00-\u9fff]", compact, flags=re.UNICODE)
    return len(letters) >= 80


def normalize_markdown(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("&&", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or fallback
    return fallback


def chunk_markdown(
    text: str,
    *,
    chunk_chars: int = 1200,
    overlap_chars: int = 180,
) -> list[dict[str, str]]:
    blocks = split_markdown_blocks(text)
    chunks: list[dict[str, str]] = []
    current: list[str] = []
    current_section = ""

    for block in blocks:
        if block.startswith("#"):
            current_section = block.lstrip("#").strip()[:160]
        candidate = "\n\n".join(current + [block]).strip()
        if current and len(candidate) > chunk_chars:
            chunks.extend(split_large_chunk("\n\n".join(current), current_section, chunk_chars, overlap_chars))
            if overlap_chars > 0:
                tail = "\n\n".join(current)[-overlap_chars:].strip()
                current = [tail, block] if tail else [block]
            else:
                current = [block]
        else:
            current.append(block)

    if current:
        chunks.extend(split_large_chunk("\n\n".join(current), current_section, chunk_chars, overlap_chars))
    return chunks


def split_markdown_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    for raw in re.split(r"\n\s*\n", text):
        block = raw.strip()
        if block:
            blocks.append(block)
    return blocks


def split_large_chunk(text: str, section: str, chunk_chars: int, overlap_chars: int) -> list[dict[str, str]]:
    if len(text) <= chunk_chars:
        return [{"section": section, "text": text.strip()}]
    out: list[dict[str, str]] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_chars)
        out.append({"section": section, "text": text[start:end].strip()})
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return out


def build_faiss_index(
    guideline_dir: Path = DEFAULT_GUIDELINE_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    embedding_model_dir: Path = DEFAULT_EMBEDDING_MODEL_DIR,
    *,
    chunk_chars: int = 1200,
    overlap_chars: int = 180,
    batch_size: int = 16,
) -> dict[str, Any]:
    import faiss
    from sentence_transformers import SentenceTransformer

    chunks = load_guideline_chunks(
        guideline_dir,
        chunk_chars=chunk_chars,
        overlap_chars=overlap_chars,
    )
    if not chunks:
        raise ValueError(f"no markdown chunks found under {guideline_dir}")
    if not embedding_model_dir.exists():
        raise FileNotFoundError(f"embedding model not found: {embedding_model_dir}")

    model = SentenceTransformer(str(embedding_model_dir), trust_remote_code=True)
    texts = [chunk.text for chunk in chunks]
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "index.faiss"))
    with (index_dir / "metadata.pkl").open("wb") as fh:
        pickle.dump([chunk.to_dict() for chunk in chunks], fh)
    manifest = {
        "index_type": "faiss.IndexFlatIP",
        "embedding_model": str(embedding_model_dir),
        "guideline_dir": str(guideline_dir),
        "n_chunks": len(chunks),
        "dim": dim,
        "chunk_chars": chunk_chars,
        "overlap_chars": overlap_chars,
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def query_sle_rag(
    query: str,
    *,
    index_dir: Path = DEFAULT_INDEX_DIR,
    embedding_model_dir: Path = DEFAULT_EMBEDDING_MODEL_DIR,
    reranker_model_dir: Path | None = DEFAULT_RERANKER_MODEL_DIR,
    top_k: int = 5,
    retrieve_k: int = 30,
) -> list[dict[str, Any]]:
    import faiss
    from sentence_transformers import CrossEncoder, SentenceTransformer

    if not index_dir.exists():
        raise FileNotFoundError(f"FAISS index directory not found: {index_dir}")
    if not embedding_model_dir.exists():
        raise FileNotFoundError(f"embedding model not found: {embedding_model_dir}")

    index = faiss.read_index(str(index_dir / "index.faiss"))
    with (index_dir / "metadata.pkl").open("rb") as fh:
        metadata: list[dict[str, str]] = pickle.load(fh)

    embedder = SentenceTransformer(str(embedding_model_dir), trust_remote_code=True)
    query_embedding = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(query_embedding, min(retrieve_k, len(metadata)))
    candidates: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        row = dict(metadata[int(idx)])
        row["vector_score"] = float(score)
        candidates.append(row)

    if reranker_model_dir and reranker_model_dir.exists() and candidates:
        reranker = CrossEncoder(str(reranker_model_dir), trust_remote_code=True)
        pairs = [(query, item["text"]) for item in candidates]
        rerank_scores = reranker.predict(pairs)
        for item, rerank_score in zip(candidates, rerank_scores):
            item["rerank_score"] = float(rerank_score)
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    else:
        candidates.sort(key=lambda x: x["vector_score"], reverse=True)

    return candidates[:top_k]


def format_hit(hit: dict[str, Any], index: int) -> str:
    score = hit.get("rerank_score", hit.get("vector_score"))
    snippet = re.sub(r"\s+", " ", hit["text"]).strip()
    if len(snippet) > 420:
        snippet = snippet[:420].rstrip() + "..."
    return (
        f"[{index}] {hit['source']} | {hit.get('section') or hit.get('title')} | score={score:.4f}\n"
        f"{snippet}"
    )
