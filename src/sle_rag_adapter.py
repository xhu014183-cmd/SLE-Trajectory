from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

from .sle_rag import DEFAULT_EMBEDDING_MODEL_DIR, DEFAULT_INDEX_DIR, DEFAULT_RERANKER_MODEL_DIR, query_sle_rag


RAG_EVIDENCE_TERMS = (
    "蛋白尿", "尿蛋白", "UPCR", "尿沉渣", "血尿", "管型", "肌酐", "eGFR",
    "补体", "C3", "C4", "anti-dsDNA", "抗dsDNA", "肾活检", "病理", "ISN",
    "RPS", "活动性", "慢性指数", "分类标准", "诊断", "评估", "监测", "复查",
    "感染", "CRP", "PCT",
)

RAG_TREATMENT_TERMS = (
    "治疗方案", "诱导治疗", "维持期", "建议使用", "可考虑", "剂量", "联合",
    "激素", "糖皮质", "免疫抑制", "生物制剂", "羟氯喹", "MMF", "CYC", "CTX",
    "belimumab", "voclosporin", "贝利尤单抗", "阿尼鲁单抗", "依库珠单抗",
    "利妥昔单抗", "他克莫司", "环磷酰胺", "吗替麦考酚酯", "甲氨蝶呤",
)

RAG_TREATMENT_CUTOFF_TERMS = (
    "#### 2025 版指南极为重视肾脏病变活动性对治疗",
    "肾脏病变活动性对治疗", "治疗方案", "治疗 方案", "诱导治疗", "维持期", "建议使用", "可考虑", "对于Ⅱ型LN",
    "对于活动性Ⅲ型", "对单纯Ⅴ型LN", "For active lupus nephritis",
    "GC, mycophenolate", "MMF", "CYC", "belimumab", "voclosporin",
    "贝利尤单抗", "阿尼鲁单抗", "依库珠单抗", "利妥昔单抗",
)

RAG_LOW_VALUE_SOURCE_TERMS = (
    "patient-values",
)

RAG_LOW_VALUE_TEXT_TERMS = (
    "INTRODUCTION Systemic lupus erythematosus",
    "Author Manuscript Author Manuscript",
    "doi:",
    "Voting Panels",
    "Patient Panels",
)


def apply_guideline_rag_overlay(
    state: dict[str, Any],
    extracted: dict[str, Any],
    firewall_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach guideline snippets to T_trajectory when local SLE RAG is enabled."""
    if not rag_enabled():
        return state

    query = build_guideline_query(state, extracted, firewall_ctx or {})
    try:
        top_k = int(os.environ.get("SLE_RAG_TOP_K", "4"))
        hits = query_sle_rag(
            query,
            index_dir=Path(os.environ.get("SLE_RAG_INDEX_DIR") or DEFAULT_INDEX_DIR),
            embedding_model_dir=Path(os.environ.get("SLE_RAG_EMBEDDING_MODEL_DIR") or DEFAULT_EMBEDDING_MODEL_DIR),
            reranker_model_dir=_reranker_path(),
            retrieve_k=int(os.environ.get("SLE_RAG_RETRIEVE_K", "20")),
            top_k=max(top_k * 3, top_k),
        )
    except FileNotFoundError as exc:
        out = copy.deepcopy(state)
        out.setdefault("missing_evidence", []).append(f"SLE guideline RAG unavailable: {exc}")
        return out
    except Exception as exc:
        out = copy.deepcopy(state)
        out.setdefault("missing_evidence", []).append(f"SLE guideline RAG failed: {exc}")
        return out

    hits = select_population_appropriate_hits(hits, firewall_ctx or {}, top_k=top_k)
    out = copy.deepcopy(state)
    out["guideline_evidence"] = [format_guideline_hit(hit) for hit in hits]
    out["guideline_rag"] = {
        "enabled": True,
        "index_dir": os.environ.get("SLE_RAG_INDEX_DIR") or str(DEFAULT_INDEX_DIR),
        "embedding_model_dir": os.environ.get("SLE_RAG_EMBEDDING_MODEL_DIR") or str(DEFAULT_EMBEDDING_MODEL_DIR),
        "reranker_model_dir": str(_reranker_path()) if _reranker_path() else "",
        "query": query,
        "n_hits": len(hits),
    }
    return out


def rag_enabled() -> bool:
    flag = os.environ.get("SLE_RAG_ENABLED", "false").strip().lower()
    return flag in {"1", "true", "yes", "on"}


def build_guideline_query(
    state: dict[str, Any],
    extracted: dict[str, Any],
    firewall_ctx: dict[str, Any] | None = None,
) -> str:
    trajectory_state = state.get("trajectory_state") or "unknown"
    organs = " ".join(str(item) for item in extracted.get("I4_organ_involvement", []))
    findings = " ".join(
        str(item.get("finding") or item.get("clinical_meaning") or "")
        for item in state.get("evidence", [])[:8]
        if isinstance(item, dict)
    )
    next_gate = " ".join(str(item) for item in state.get("next_gate", [])[:8])
    infection = (state.get("infection_overlap") or {}).get("status", "")
    age_group = _age_group_from_ctx(firewall_ctx or {})
    population_terms = {
        "adult": "adult adult-onset 成人 成年",
        "pediatric": "pediatric child children 儿童 青少年",
    }.get(age_group, "")

    state_terms = {
        "renal_flare_suspected": (
            "SLE lupus nephritis LN renal flare disease activity proteinuria UPCR "
            "urine sediment hematuria casts creatinine eGFR low complement C3 C4 "
            "anti-dsDNA renal biopsy pathology ISN/RPS monitoring assessment infection differential "
            "狼疮肾炎 肾脏受累 疾病活动 蛋白尿 尿沉渣 肌酐 补体下降 肾活检 复查 监测 感染鉴别"
        ),
        "infection_mimic_or_overlap": "SLE 感染 鉴别 发热 CRP PCT 感染重叠",
        "severe_organ_threatening_flare": "SLE 重症 器官威胁 神经精神 肺出血 血液系统 评估 监测",
        "non_renal_flare_likely": "SLE disease activity 皮肤 关节 浆膜炎 补体 anti-dsDNA",
        "serologic_activity": "SLE 血清学活动 补体下降 anti-dsDNA 升高 监测 复查",
    }
    base = state_terms.get(trajectory_state, "SLE disease activity guideline diagnosis management")
    return " ".join(
        part for part in [base, population_terms, organs, findings, next_gate, f"infection={infection}"] if part
    ).strip()


def select_population_appropriate_hits(
    hits: list[dict[str, Any]],
    firewall_ctx: dict[str, Any],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    age_group = _age_group_from_ctx(firewall_ctx)
    if age_group == "adult":
        filtered = [
            hit for hit in hits
            if "pediatric" not in str(hit.get("source", "")).lower()
            and "children" not in str(hit.get("source", "")).lower()
        ]
        if filtered:
            return select_report_relevant_hits(filtered, top_k=top_k)
    return select_report_relevant_hits(hits, top_k=top_k)


def select_report_relevant_hits(hits: list[dict[str, Any]], *, top_k: int) -> list[dict[str, Any]]:
    scored: list[tuple[float, dict[str, Any]]] = []
    for hit in hits:
        text = _hit_text(hit)
        if _is_low_value_hit(hit, text):
            continue
        evidence_score = _term_count(text, RAG_EVIDENCE_TERMS)
        treatment_score = _term_count(text, RAG_TREATMENT_TERMS)
        treatment_idx = _first_term_index(text, RAG_TREATMENT_CUTOFF_TERMS)
        evidence_idx = _first_term_index(text, RAG_EVIDENCE_TERMS)

        if evidence_score == 0:
            continue

        # The report needs assessment/monitoring evidence, not treatment instructions.
        # Keep treatment-adjacent chunks only when evidence content appears first.
        if treatment_score >= 2 and not (evidence_idx >= 0 and (treatment_idx < 0 or evidence_idx < treatment_idx)):
            continue

        base_score = float(hit.get("rerank_score", hit.get("vector_score", 0.0)) or 0.0)
        report_score = base_score + (0.03 * evidence_score) - (0.05 * treatment_score)
        copied = dict(hit)
        copied["_report_score"] = report_score
        copied["_evidence_score"] = evidence_score
        copied["_treatment_score"] = treatment_score
        scored.append((report_score, copied))

    if not scored:
        return hits[:top_k]
    return [hit for _, hit in sorted(scored, key=lambda item: item[0], reverse=True)[:top_k]]


def format_guideline_hit(hit: dict[str, Any]) -> dict[str, Any]:
    text = sanitize_guideline_text(str(hit.get("text", "")))
    if len(text) > 520:
        text = text[:520].rstrip() + "..."
    return {
        "source": hit.get("source", ""),
        "section": hit.get("section") or hit.get("title") or "",
        "score": float(hit.get("rerank_score", hit.get("vector_score", 0.0))),
        "text": text,
    }


def sanitize_guideline_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"####\s*", "", text)
    text = _cut_after_evidence_before_noise(text)
    cutoff = _first_term_index(text, RAG_TREATMENT_CUTOFF_TERMS)
    if cutoff > 120:
        text = text[:cutoff].rstrip(" ，,;；。")
    return text


def _cut_after_evidence_before_noise(text: str) -> str:
    noise_terms = ("Author Manuscript", "Aringer et al. Page", "Page 22", "Page 23", "Page 24")
    cutoff = _first_term_index(text, noise_terms)
    if cutoff > 80:
        return text[:cutoff].rstrip(" ，,;；。")
    return text


def _hit_text(hit: dict[str, Any]) -> str:
    return " ".join(str(hit.get(key, "")) for key in ("source", "section", "title", "text"))


def _is_low_value_hit(hit: dict[str, Any], text: str) -> bool:
    source = str(hit.get("source", "")).lower()
    lower = text.lower()
    if any(term in source for term in RAG_LOW_VALUE_SOURCE_TERMS):
        return True
    if "author manuscript" in lower and "renal biopsy" not in lower and "isn/rps" not in lower:
        return True
    return any(term.lower() in lower for term in RAG_LOW_VALUE_TEXT_TERMS)


def _term_count(text: str, terms: tuple[str, ...]) -> int:
    lower = text.lower()
    return sum(1 for term in terms if term.lower() in lower)


def _first_term_index(text: str, terms: tuple[str, ...]) -> int:
    lower = text.lower()
    indexes = [lower.find(term.lower()) for term in terms if lower.find(term.lower()) >= 0]
    return min(indexes) if indexes else -1


def _age_group_from_ctx(firewall_ctx: dict[str, Any]) -> str:
    raw = firewall_ctx.get("_raw_input") or {}
    for value in (
        raw.get("age"),
        raw.get("patientAge"),
        (raw.get("demographics") or {}).get("age") if isinstance(raw.get("demographics"), dict) else None,
        (raw.get("clinicalInformation") or {}).get("age") if isinstance(raw.get("clinicalInformation"), dict) else None,
        firewall_ctx.get("age"),
        firewall_ctx.get("patientAge"),
    ):
        try:
            age = float(value)
        except (TypeError, ValueError):
            continue
        return "pediatric" if age < 18 else "adult"
    return "unknown"


def _reranker_path() -> Path | None:
    if os.environ.get("SLE_RAG_NO_RERANK", "false").strip().lower() in {"1", "true", "yes", "on"}:
        return None
    return Path(os.environ.get("SLE_RAG_RERANKER_MODEL_DIR") or DEFAULT_RERANKER_MODEL_DIR)
