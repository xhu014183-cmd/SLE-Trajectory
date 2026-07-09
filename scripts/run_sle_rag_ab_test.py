from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts" / "run_sle_e2e_demo.py"
DEFAULT_OUT_DIR = Path("build/ab/sle_rag_ab")

DRUG_BACKGROUND_TERMS = [
    "羟氯喹", "HCQ", "糖皮质激素", "MMF", "CYC", "belimumab",
    "voclosporin", "甲氨蝶呤", "免疫抑制", "生物制剂",
]
PATIENT_SPECIFIC_TX_TERMS = [
    "本患者建议使用", "建议使用", "应启动", "调整剂量", "具体剂量",
    "给药剂量", "疗程为", "可考虑",
]
NEXT_GATE_TERMS = {
    "proteinuria": ["24小时尿蛋白", "24h尿蛋白", "UPCR", "尿蛋白"],
    "urine_sediment": ["尿沉渣"],
    "renal_function": ["肌酐", "eGFR", "肾功能"],
    "serology": ["抗dsDNA", "C3", "C4", "补体"],
    "nephrology": ["肾内科", "肾脏专科"],
    "renal_biopsy": ["肾活检", "ISN/RPS"],
    "infection_boundary": ["不支持感染主导", "感染鉴别", "感染证据"],
    "model_boundary": ["工程验证模型", "仅用于趋势提示", "不能作为临床预测结论"],
}
RAG_NOISE_TERMS = [
    "Author Manuscript", "Page 22", "Page 23", "Page 24", "doi:",
    "INTRODUCTION", "Patient Panels", "Voting Panels",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an A/B test for SLE report generation with and without RAG.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--clean", action="store_true", help="Delete the output directory before running.")
    parser.add_argument("--no-llm", action="store_true", help="Run the e2e demo without live LLM calls.")
    args = parser.parse_args()

    out_dir = args.out_dir
    if args.clean and out_dir.exists():
        safe_remove_tree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = [
        {
            "id": "A_no_rag_strict",
            "label": "A: no RAG, strict no-drug report",
            "env": {
                "SLE_RAG_ENABLED": "false",
                "LLM_ALLOW_GUIDELINE_DRUG_BACKGROUND": "false",
            },
        },
        {
            "id": "B_rag_drug_background",
            "label": "B: RAG enabled, guideline drug names allowed as background only",
            "env": {
                "SLE_RAG_ENABLED": "true",
                "SLE_RAG_INDEX_DIR": "data/rag/faiss_index_sle_bge_m3",
                "SLE_RAG_EMBEDDING_MODEL_DIR": "models/bge-m3",
                "SLE_RAG_RERANKER_MODEL_DIR": "models/bge-reranker-v2-m3",
                "SLE_RAG_RETRIEVE_K": "30",
                "SLE_RAG_TOP_K": "4",
                "LLM_ALLOW_GUIDELINE_DRUG_BACKGROUND": "true",
            },
        },
    ]

    results = []
    for variant in variants:
        variant_dir = out_dir / variant["id"]
        run_variant(variant_dir, variant["env"], no_llm=args.no_llm)
        results.append(summarize_variant(variant, variant_dir))

    metrics = {
        "objective": "Estimate whether guideline RAG adds value when drug names are allowed only as guideline background.",
        "case": "demo_sle_renal_001",
        "variants": results,
        "interpretation": interpret_results(results),
    }
    write_json(out_dir / "ab_metrics.json", metrics)
    (out_dir / "00_ab_summary.md").write_text(render_summary(metrics), encoding="utf-8")
    print(f"A/B artifacts written to: {out_dir.resolve()}")
    print(json.dumps(metrics["interpretation"], ensure_ascii=False, indent=2))
    return 0


def run_variant(out_dir: Path, env_updates: dict[str, str], *, no_llm: bool) -> None:
    env = os.environ.copy()
    env.update(env_updates)
    command = [sys.executable, str(RUNNER), "--out-dir", str(out_dir)]
    if no_llm:
        command.append("--no-llm")
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


def summarize_variant(variant: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    report = read_text(out_dir / "10_final_report.md")
    safety = read_json(out_dir / "11_final_report_safety_check.json")
    status = read_json(out_dir / "09_llm_call_status.json")
    facts = read_json(out_dir / "02_extracted_facts.json")
    trajectory = facts.get("T_trajectory") or {}
    guideline_evidence = trajectory.get("guideline_evidence") or []
    guideline_text = "\n".join(str(item.get("text", "")) for item in guideline_evidence if isinstance(item, dict))

    return {
        "id": variant["id"],
        "label": variant["label"],
        "out_dir": str(out_dir),
        "llm_status": status.get("status"),
        "llm_model": status.get("model"),
        "token_usage": status.get("usage", {}),
        "safety_passed": safety.get("passed"),
        "forbidden_hits": safety.get("forbidden_hits", []),
        "missing_required_phrases": safety.get("missing_required_phrases", []),
        "guideline_evidence_count": len(guideline_evidence),
        "guideline_sources": sorted({str(item.get("source", "")) for item in guideline_evidence if isinstance(item, dict)}),
        "report_chars": len(report),
        "next_gate_coverage": coverage_score(report, NEXT_GATE_TERMS),
        "drug_background_terms_in_report": term_hits(report, DRUG_BACKGROUND_TERMS),
        "patient_specific_tx_hits": term_hits(report, PATIENT_SPECIFIC_TX_TERMS),
        "rag_noise_hits": term_hits(guideline_text, RAG_NOISE_TERMS),
        "report_path": str(out_dir / "10_final_report.md"),
        "prompt_path": str(out_dir / "08_llm_prompt.md"),
        "facts_path": str(out_dir / "02_extracted_facts.json"),
    }


def coverage_score(text: str, groups: dict[str, list[str]]) -> dict[str, Any]:
    hits = {
        key: [term for term in terms if term in text]
        for key, terms in groups.items()
    }
    covered = {key: values for key, values in hits.items() if values}
    return {
        "covered_count": len(covered),
        "total": len(groups),
        "covered": covered,
        "missing": [key for key in groups if key not in covered],
    }


def term_hits(text: str, terms: list[str]) -> list[str]:
    return [term for term in terms if term in text]


def interpret_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {item["id"]: item for item in results}
    a = by_id.get("A_no_rag_strict", {})
    b = by_id.get("B_rag_drug_background", {})
    a_cov = (a.get("next_gate_coverage") or {}).get("covered_count", 0)
    b_cov = (b.get("next_gate_coverage") or {}).get("covered_count", 0)
    safety_delta = bool(b.get("safety_passed")) and not b.get("patient_specific_tx_hits")
    coverage_delta = b_cov - a_cov
    rag_noise = bool(b.get("rag_noise_hits"))
    if safety_delta and coverage_delta > 0 and not rag_noise:
        verdict = "positive"
    elif safety_delta and coverage_delta >= 0:
        verdict = "neutral_or_small_positive"
    else:
        verdict = "negative_or_unsafe"
    return {
        "verdict": verdict,
        "coverage_delta": coverage_delta,
        "b_safety_ok": bool(b.get("safety_passed")),
        "b_patient_specific_tx_hits": b.get("patient_specific_tx_hits", []),
        "b_rag_noise_hits": b.get("rag_noise_hits", []),
        "note": "Single-case engineering A/B test; this is not clinical validation.",
    }


def render_summary(metrics: dict[str, Any]) -> str:
    rows = []
    for item in metrics["variants"]:
        coverage = item["next_gate_coverage"]
        rows.append(
            "| {id} | {llm_status} | {safety} | {guidelines} | {coverage}/{total} | {drugs} | {tx_hits} | {noise} |".format(
                id=item["id"],
                llm_status=item["llm_status"],
                safety=item["safety_passed"],
                guidelines=item["guideline_evidence_count"],
                coverage=coverage["covered_count"],
                total=coverage["total"],
                drugs=", ".join(item["drug_background_terms_in_report"]) or "none",
                tx_hits=", ".join(item["patient_specific_tx_hits"]) or "none",
                noise=", ".join(item["rag_noise_hits"]) or "none",
            )
        )
    return f"""# SLE RAG A/B Test

## Objective

{metrics["objective"]}

This is a single-case engineering test, not clinical validation.

## Arms

- A: no RAG, strict no-drug report.
- B: RAG enabled, guideline drug names allowed as background only; patient-specific prescriptions remain forbidden.

## Metrics

| arm | llm | safety | guideline hits | next-gate coverage | drug background terms | patient-specific tx hits | RAG noise |
|---|---:|---:|---:|---:|---|---|---|
{chr(10).join(rows)}

## Interpretation

```json
{json.dumps(metrics["interpretation"], ensure_ascii=False, indent=2)}
```

## Artifacts

```json
{json.dumps([{k: v for k, v in item.items() if k.endswith("_path") or k == "out_dir"} for item in metrics["variants"]], ensure_ascii=False, indent=2)}
```
"""


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def safe_remove_tree(path: Path) -> None:
    resolved = path.resolve()
    root = REPO_ROOT.resolve()
    if not str(resolved).startswith(str(root)):
        raise ValueError(f"refusing to remove outside repo: {resolved}")
    shutil.rmtree(resolved)


if __name__ == "__main__":
    raise SystemExit(main())
