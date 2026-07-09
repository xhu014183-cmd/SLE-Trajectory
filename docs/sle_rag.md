# SLE Guideline RAG

This project uses a local BGE-M3 retrieval stack for SLE guideline evidence.

## Assets

Local guideline markdown, not tracked by default unless redistribution rights
are confirmed:

```text
data/rag/sle_guidelines/
```

Local generated/runtime assets, intentionally not tracked:

```text
models/bge-m3/
models/bge-reranker-v2-m3/
data/rag/faiss_index_sle_bge_m3/
```

## Install RAG Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-rag.txt
```

## Download Models

```powershell
.\.venv\Scripts\python.exe .\scripts\download_rag_models.py --models-dir .\models
```

Default models:

```text
BAAI/bge-m3
BAAI/bge-reranker-v2-m3
```

## Build The Index

```powershell
.\.venv\Scripts\python.exe .\scripts\build_sle_faiss_index.py --batch-size 8
```

Expected current output:

```json
{
  "index_type": "faiss.IndexFlatIP",
  "embedding_model": "models\\bge-m3",
  "guideline_dir": "data\\rag\\sle_guidelines",
  "n_chunks": 455,
  "dim": 1024,
  "chunk_chars": 1200,
  "overlap_chars": 180
}
```

## Query Smoke Test

```powershell
.\.venv\Scripts\python.exe .\scripts\query_sle_rag.py "狼疮肾炎 疾病活动 flare UPCR 蛋白尿 补体下降 anti-dsDNA 升高 下一步检查"
```

## Enable In SLE Report Workflow

RAG is off by default because loading BGE-M3 and the reranker is slow on CPU.

```powershell
$env:SLE_RAG_ENABLED="true"
$env:SLE_RAG_RETRIEVE_K="20"
$env:SLE_RAG_TOP_K="4"
```

Optional paths:

```powershell
$env:SLE_RAG_INDEX_DIR="data/rag/faiss_index_sle_bge_m3"
$env:SLE_RAG_EMBEDDING_MODEL_DIR="models/bge-m3"
$env:SLE_RAG_RERANKER_MODEL_DIR="models/bge-reranker-v2-m3"
```

Disable reranking for faster local debugging:

```powershell
$env:SLE_RAG_NO_RERANK="true"
```

When enabled, `evaluate_from_host_facts()` adds:

```text
T_trajectory.guideline_evidence
T_trajectory.guideline_rag
```

`SlePanel.render_anchor()` then renders a compact `指南证据` line inside the SLE trajectory section.

## Population Boundary

For adult cases, the runtime adapter filters out pediatric guideline hits when adult guideline hits are available. Pediatric sources remain available for pediatric inputs or when no adult evidence is retrieved.
