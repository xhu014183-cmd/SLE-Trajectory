from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sle_state_engine import evaluate_case as evaluate_case_v1  # noqa: E402
from src.sle_state_engine_v2 import evaluate_case as evaluate_case_v2  # noqa: E402


SCHEMA_VERSION = "SLECaseInput.v0.1"
EXTRACTOR_VERSION = "sle_pubmed_case_extractor_v0.1"
EXTRACTOR_VERSION_V2 = "sle_pubmed_case_extractor_v0.2"

LAB_KEYS = (
    "anti_dsDNA",
    "C3",
    "C4",
    "UPCR",
    "urine_protein_24h",
    "creatinine",
    "eGFR",
    "CRP",
    "PCT",
    "platelet",
    "albumin",
    "ESR",
    "ANA_titer",
    "anti_Sm",
    "anti_C1q",
    "Hb",
    "WBC",
    "lymphocyte",
)

REQUIRED_LABS = (
    "anti_dsDNA",
    "C3",
    "C4",
    "UPCR",
    "urine_protein_24h",
    "creatinine",
    "eGFR",
    "CRP",
    "PCT",
    "platelet",
)


LAB_PATTERNS: dict[str, list[tuple[str, str]]] = {
    "anti_dsDNA": [
        (r"(?:anti[-\s]?ds[-\s]?DNA|anti-double stranded DNA|double-stranded DNA)[^.;,\n]{0,80}?(\d+(?:\.\d+)?)\s*(IU/mL|U/mL|IU|U)\b", "IU/mL"),
    ],
    "C3": [
        (r"\bC3\b[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(mg/dL|g/L|mg/L)\b", ""),
        (r"complement C3[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(mg/dL|g/L|mg/L)\b", ""),
    ],
    "C4": [
        (r"\bC4\b[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(mg/dL|g/L|mg/L)\b", ""),
        (r"complement C4[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(mg/dL|g/L|mg/L)\b", ""),
    ],
    "UPCR": [
        (r"(?:UPCR|urine protein[-\s]?creatinine ratio|urinary protein[-\s]?creatinine ratio|protein-to-creatinine ratio)[^.;,\n]{0,80}?(\d+(?:\.\d+)?)\s*(g/g|mg/mg|mg/mmol)?\b", "g/g"),
    ],
    "urine_protein_24h": [
        (r"(?:24[-\s]?h(?:our)? urine protein|24[-\s]?hour proteinuria|urinary protein excretion|proteinuria)[^.;,\n]{0,100}?(\d+(?:\.\d+)?)\s*(g/day|g/24 h|g/24h|mg/day|mg/24 h|mg/24h)\b", ""),
        (r"(\d+(?:\.\d+)?)\s*(g/day|g/24 h|g/24h|mg/day|mg/24 h|mg/24h)[^.;,\n]{0,60}?(?:proteinuria|urine protein|urinary protein)", ""),
    ],
    "creatinine": [
        (r"(?:serum creatinine|creatinine|Scr)\s*(?:was|of|:|=)?\s*(\d+(?:\.\d+)?)\s*(mg/dL|umol/L|micromol/L|µmol/L)\b", ""),
    ],
    "eGFR": [
        (r"(?:eGFR|estimated glomerular filtration rate)[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(mL/min/1\.73m2|mL/min/1\.73 m2|mL/min/1\.73 m\^2|mL/min)?\b", "mL/min/1.73m2"),
    ],
    "CRP": [
        (r"(?:CRP|C-reactive protein)[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(mg/L|mg/dL)\b", ""),
    ],
    "PCT": [
        (r"(?:PCT|procalcitonin)[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(ng/mL|µg/L|ug/L)\b", ""),
    ],
    "platelet": [
        (r"(?:platelet(?: count)?|PLT)[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(?:x\s*)?10\^?9/L\b", "10^9/L"),
    ],
    "albumin": [
        (r"(?:serum albumin|albumin)[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(g/dL|g/L)\b", ""),
    ],
    "ESR": [
        (r"(?:ESR|erythrocyte sedimentation rate)[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(mm/h|mm/hr)?\b", "mm/h"),
    ],
    "ANA_titer": [
        (r"(?:ANA|antinuclear antibody)[^.;,\n]{0,50}?(1:\d+)", ""),
    ],
    "Hb": [
        (r"(?:hemoglobin|haemoglobin|Hb)[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(g/dL|g/L)\b", ""),
    ],
    "WBC": [
        (r"(?:white blood cell count|WBC)[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(?:x\s*)?10\^?9/L\b", "10^9/L"),
    ],
    "lymphocyte": [
        (r"(?:lymphocyte(?: count)?)[^.;,\n]{0,50}?(\d+(?:\.\d+)?)\s*(?:x\s*)?10\^?9/L\b", "10^9/L"),
    ],
}


TREATMENT_KEYWORDS: list[tuple[str, str]] = [
    ("methylprednisolone", "glucocorticoid"),
    ("prednisone", "glucocorticoid"),
    ("prednisolone", "glucocorticoid"),
    ("corticosteroid", "glucocorticoid"),
    ("glucocorticoid", "glucocorticoid"),
    ("hydroxychloroquine", "hydroxychloroquine"),
    ("mycophenolate", "immunosuppressant"),
    ("mycophenolate mofetil", "immunosuppressant"),
    ("cyclophosphamide", "immunosuppressant"),
    ("azathioprine", "immunosuppressant"),
    ("tacrolimus", "immunosuppressant"),
    ("voclosporin", "immunosuppressant"),
    ("cyclosporine", "immunosuppressant"),
    ("rituximab", "biologic"),
    ("belimumab", "biologic"),
    ("anifrolumab", "biologic"),
    ("antibiotic", "antibiotic"),
    ("hemodialysis", "renal_replacement"),
    ("haemodialysis", "renal_replacement"),
    ("dialysis", "renal_replacement"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract PubMed SLE raw texts into SLECaseInput JSON files.")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory containing PMID_*.txt and optional PMID_*.meta.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for SLECaseInput JSON files")
    parser.add_argument("--states-out", type=Path, help="Optional output directory for SLE trajectory state JSON files")
    parser.add_argument("--target-pattern", default="sle_lupus_nephritis_flare")
    parser.add_argument("--engine", choices=("v1", "v2"), default="v1", help="State engine and extraction enrichment mode")
    parser.add_argument("--pubmed-api-assist", action="store_true", help="Fetch PubMed metadata for MeSH/publication type assist")
    parser.add_argument("--pubmed-email", default="", help="Optional email passed to NCBI E-utilities")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of raw text files to process")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.states_out:
        args.states_out.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(args.raw_dir.glob("PMID_*.txt"))
    if args.limit > 0:
        raw_files = raw_files[: args.limit]
    if not raw_files:
        raise SystemExit(f"No PMID_*.txt files found under {args.raw_dir}")

    crawl_ranks = _load_crawl_ranks(args.raw_dir)
    pubmed_records: dict[str, dict[str, Any]] = {}
    if args.pubmed_api_assist:
        pubmed_records = _fetch_pubmed_records([_pmid_from_path(path) for path in raw_files], args.pubmed_email)

    results: list[dict[str, Any]] = []
    for raw_file in raw_files:
        pmid = _pmid_from_path(raw_file)
        case = extract_case(
            raw_file,
            args.target_pattern,
            engine=args.engine,
            retrieval_rank=crawl_ranks.get(pmid),
            pubmed_record=pubmed_records.get(pmid, {}),
        )
        issues = validate_case(case)
        state: dict[str, Any] | None = None
        if not issues:
            if args.engine == "v2":
                state = evaluate_case_v2(case)
            else:
                state = evaluate_case_v1(_engine_case(case))

        out_file = args.out_dir / f"{case['patient_id']}.json"
        out_file.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        state_file = ""
        if args.states_out and state is not None:
            sp = args.states_out / f"{case['patient_id']}.state.json"
            sp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            state_file = str(sp)

        results.append({
            "patient_id": case["patient_id"],
            "pmid": case["_source"].get("pmid", ""),
            "case_file": str(out_file),
            "state_file": state_file,
            "validation_issues": issues,
            "trajectory_state": state.get("trajectory_state") if state else "",
            "confidence": state.get("confidence") if state else "",
            "state_scores": state.get("state_scores", {}) if state else {},
            "lab_observations": sum(len(v) for v in case["labs"].values()),
            "qualitative_true": sum(1 for v in case.get("qualitative_evidence", {}).values() if v is True),
            "missing_fields": case["extraction"]["missing_fields"],
        })

    manifest = {
        "run_id": datetime.now(timezone.utc).strftime("sle_pubmed_extract_%Y%m%d_%H%M%S_utc"),
        "extractor": EXTRACTOR_VERSION_V2 if args.engine == "v2" else EXTRACTOR_VERSION,
        "engine": args.engine,
        "schema": SCHEMA_VERSION,
        "raw_dir": str(args.raw_dir),
        "out_dir": str(args.out_dir),
        "states_out": str(args.states_out) if args.states_out else "",
        "target_pattern": args.target_pattern,
        "pubmed_api_assist": bool(args.pubmed_api_assist),
        "input_files": len(raw_files),
        "ok": sum(1 for item in results if not item["validation_issues"]),
        "failed": sum(1 for item in results if item["validation_issues"]),
        "results": results,
    }
    manifest_path = args.out_dir / "extraction_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[extract] input={len(raw_files)} ok={manifest['ok']} failed={manifest['failed']}")
    print(f"[manifest] {manifest_path}")
    return 0 if manifest["failed"] == 0 else 1


def extract_case(
    raw_file: Path,
    target_pattern: str,
    *,
    engine: str = "v1",
    retrieval_rank: int | None = None,
    pubmed_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    text = raw_file.read_text(encoding="utf-8", errors="replace")
    clean = _clean_text(text)
    meta = _load_meta(raw_file)
    if pubmed_record:
        meta = {**meta, **{k: v for k, v in pubmed_record.items() if v}}
    pmid = meta.get("pmid") or _pmid_from_path(raw_file)

    title = unescape(meta.get("title") or _extract_title(clean))
    known_conditions = ["systemic lupus erythematosus"]
    if _contains(clean, "lupus nephritis", "renal lupus", "LN "):
        known_conditions.append("lupus nephritis")

    biopsy_class = _extract_biopsy_class(clean)
    if biopsy_class:
        known_conditions.append(f"biopsy-proven lupus nephritis {biopsy_class}")

    labs = {key: [] for key in LAB_KEYS}
    for marker, patterns in LAB_PATTERNS.items():
        labs[marker] = _extract_labs(clean, patterns)

    symptoms = {
        "fever": _bool_from_keywords(clean, ("fever", "febrile", "pyrexia")),
        "rash_active": _bool_from_keywords(clean, ("rash", "malar rash", "cutaneous", "mucocutaneous")),
        "arthritis_active": _bool_from_keywords(clean, ("arthritis", "arthralgia", "joint pain", "synovitis")),
        "serositis_active": _bool_from_keywords(clean, ("serositis", "pleuritis", "pleural effusion", "pericarditis", "pericardial effusion")),
        "neurologic_signal": _bool_from_keywords(clean, ("seizure", "psychosis", "neuropsychiatric", "intracerebral hemorrhage", "stroke", "encephalitis")),
        "pulmonary_hemorrhage_signal": _bool_from_keywords(clean, ("pulmonary hemorrhage", "pulmonary haemorrhage", "diffuse alveolar hemorrhage", "alveolar haemorrhage")),
    }

    infection_evidence = {
        "culture_positive": _bool_from_keywords(clean, ("culture positive", "positive culture", "blood culture grew", "urine culture grew")),
        "pyuria": _bool_from_keywords(clean, ("pyuria", "pus cells in urine")),
        "localizing_infection": _bool_from_keywords(clean, ("pneumonia", "urinary tract infection", "sepsis", "cellulitis", "abscess", "meningitis", "lemierre")),
    }

    urine_sediment = {
        "active": _bool_from_keywords(clean, ("active urine sediment", "rbc cast", "red blood cell cast", "cellular cast", "microscopic hematuria", "haematuria", "hematuria")),
        "hematuria": _bool_from_keywords(clean, ("hematuria", "haematuria", "microscopic hematuria")),
        "rbc_casts": _bool_from_keywords(clean, ("rbc cast", "red blood cell cast")),
        "wbc_casts": _bool_from_keywords(clean, ("wbc cast", "white blood cell cast")),
    }

    renal_context = {
        "known_lupus_nephritis": _bool_from_keywords(clean, ("lupus nephritis",)),
        "biopsy_performed": _bool_from_keywords(clean, ("renal biopsy", "kidney biopsy", "biopsy revealed", "biopsy showed")),
        "biopsy_class": biopsy_class,
        "baseline_ckd": _bool_from_keywords(clean, ("chronic kidney disease", "CKD", "end-stage renal disease", "ESRD")),
        "nephrotic_syndrome": _bool_from_keywords(clean, ("nephrotic syndrome", "nephrotic-range proteinuria")),
    }

    extractor_version = EXTRACTOR_VERSION_V2 if engine == "v2" else EXTRACTOR_VERSION
    qualitative_evidence = _extract_qualitative_evidence(clean)
    pubmed_assist = _extract_pubmed_assist(clean, meta, target_pattern, retrieval_rank)

    case = {
        "_schema": SCHEMA_VERSION,
        "_source": {
            "source_type": "pubmed",
            "pmid": pmid,
            "pmc_id": "",
            "doi": meta.get("doi", ""),
            "title": title,
            "journal": "",
            "publication_year": _extract_publication_year(clean),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
            "target_pattern": target_pattern,
            "raw_text_file": str(raw_file),
            "full_text_tier": meta.get("tier", "unknown") if meta.get("tier") in {"abstract", "pmc"} else "unknown",
        },
        "patient_id": f"PMID_{pmid}" if pmid else raw_file.stem,
        "age": _extract_age(clean),
        "sex": _extract_sex(clean),
        "race": "",
        "known_conditions": _dedupe(known_conditions),
        "symptoms": symptoms,
        "infection_evidence": infection_evidence,
        "urine_sediment": urine_sediment,
        "renal_context": renal_context,
        "labs": labs,
        "treatments": _extract_treatments(clean),
        "outcomes": {
            "renal_flare": _outcome_bool(clean, ("renal flare", "lupus nephritis flare", "relapse of lupus nephritis")),
            "non_renal_flare": _outcome_bool(clean, ("SLE flare", "lupus flare")),
            "infection_overlap": infection_evidence["localizing_infection"] or infection_evidence["culture_positive"],
            "severe_organ_involvement": symptoms["neurologic_signal"] or symptoms["pulmonary_hemorrhage_signal"],
            "dialysis": _bool_from_keywords(clean, ("dialysis", "hemodialysis", "haemodialysis")),
            "death": _outcome_bool(clean, ("died", "death", "fatal")),
            "followup_summary": _followup_summary(clean),
        },
        "extraction": {
            "extractor": extractor_version,
            "extracted_at": datetime.now(timezone.utc).isoformat(),
            "confidence": _confidence(clean, labs),
            "missing_fields": _missing_fields(labs, symptoms, infection_evidence, urine_sediment, renal_context),
            "source_sentences": _source_sentences(clean),
            "notes": [
                "Rule-based extraction from PubMed/PMC text; review before clinical use.",
                "Missing numeric labs are left empty rather than inferred from qualitative text.",
            ],
        },
    }
    if engine == "v2":
        case["pubmed_assist"] = pubmed_assist
        case["qualitative_evidence"] = qualitative_evidence
        case["extraction"]["notes"].append(
            "v2 adds PubMed/topic assist and qualitative evidence flags for trajectory scoring."
        )
    return case


def validate_case(case: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    for field in ("_schema", "_source", "patient_id", "known_conditions", "symptoms", "infection_evidence", "urine_sediment", "labs", "extraction"):
        if field not in case:
            issues.append(f"missing required field: {field}")
    if case.get("_schema") != SCHEMA_VERSION:
        issues.append("wrong _schema")
    for field in ("source_type",):
        if field not in case.get("_source", {}):
            issues.append(f"missing _source.{field}")
    for field in ("fever", "rash_active", "arthritis_active", "serositis_active", "neurologic_signal", "pulmonary_hemorrhage_signal"):
        if field not in case.get("symptoms", {}):
            issues.append(f"missing symptoms.{field}")
    for field in ("culture_positive", "pyuria", "localizing_infection"):
        if field not in case.get("infection_evidence", {}):
            issues.append(f"missing infection_evidence.{field}")
    if "active" not in case.get("urine_sediment", {}):
        issues.append("missing urine_sediment.active")
    for key in REQUIRED_LABS:
        if key not in case.get("labs", {}):
            issues.append(f"missing labs.{key}")
    for key, series in case.get("labs", {}).items():
        if not isinstance(series, list):
            issues.append(f"labs.{key} is not a list")
            continue
        for idx, item in enumerate(series):
            for field in ("date", "value", "unit"):
                if field not in item:
                    issues.append(f"labs.{key}[{idx}] missing {field}")
            if "value" in item and not isinstance(item["value"], (int, float)):
                issues.append(f"labs.{key}[{idx}].value is not numeric")
    return issues


def _engine_case(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "patient_id": case["patient_id"],
        "known_conditions": case["known_conditions"],
        "symptoms": {k: bool(v) for k, v in case["symptoms"].items()},
        "infection_evidence": {k: bool(v) for k, v in case["infection_evidence"].items()},
        "urine_sediment": {"active": bool(case["urine_sediment"].get("active"))},
        "labs": case["labs"],
        "age": case.get("age"),
    }


def _load_meta(raw_file: Path) -> dict[str, Any]:
    meta_file = raw_file.with_suffix(".meta.json")
    if not meta_file.exists():
        return {}
    try:
        return json.loads(meta_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _load_crawl_ranks(raw_dir: Path) -> dict[str, int]:
    manifest_file = raw_dir / "crawl_manifest.json"
    if not manifest_file.exists():
        return {}
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    ranks: dict[str, int] = {}
    for idx, item in enumerate(manifest.get("results", []), start=1):
        pmid = str(item.get("pmid", ""))
        if pmid:
            ranks[pmid] = idx
    return ranks


def _fetch_pubmed_records(pmids: list[str], email: str = "") -> dict[str, dict[str, Any]]:
    clean_pmids = [pmid for pmid in pmids if pmid]
    if not clean_pmids:
        return {}

    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    out: dict[str, dict[str, Any]] = {}
    for start in range(0, len(clean_pmids), 100):
        batch = clean_pmids[start:start + 100]
        params = {
            "db": "pubmed",
            "id": ",".join(batch),
            "retmode": "xml",
            "tool": "sle_pubmed_case_extractor",
        }
        if email:
            params["email"] = email
        url = f"{base}?{urllib.parse.urlencode(params)}"
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                payload = response.read()
        except OSError as exc:
            print(f"[pubmed-assist] metadata fetch failed for batch {start // 100 + 1}: {exc}", file=sys.stderr)
            continue

        try:
            root = ET.fromstring(payload)
        except ET.ParseError as exc:
            print(f"[pubmed-assist] metadata XML parse failed for batch {start // 100 + 1}: {exc}", file=sys.stderr)
            continue

        for article in root.findall(".//PubmedArticle"):
            record = _parse_pubmed_article(article)
            pmid = record.get("pmid", "")
            if pmid:
                out[pmid] = record
        time.sleep(0.35)
    return out


def _parse_pubmed_article(article: ET.Element) -> dict[str, Any]:
    pmid = _first_text(article, ".//MedlineCitation/PMID")
    title = " ".join(text.strip() for text in article.findall(".//ArticleTitle")[0].itertext()) if article.findall(".//ArticleTitle") else ""
    year = _first_text(article, ".//Article/Journal/JournalIssue/PubDate/Year")
    doi = ""
    for item in article.findall(".//ArticleId"):
        if item.attrib.get("IdType") == "doi" and item.text:
            doi = item.text.strip()
            break
    mesh_terms = []
    for heading in article.findall(".//MeshHeading"):
        descriptor = _first_text(heading, "DescriptorName")
        qualifiers = [q.text.strip() for q in heading.findall("QualifierName") if q.text]
        if descriptor:
            mesh_terms.append(f"{descriptor}/{','.join(qualifiers)}" if qualifiers else descriptor)
    publication_types = [
        item.text.strip()
        for item in article.findall(".//PublicationType")
        if item.text and item.text.strip()
    ]
    keywords = [
        item.text.strip()
        for item in article.findall(".//Keyword")
        if item.text and item.text.strip()
    ]
    substances = [
        _first_text(item, "NameOfSubstance")
        for item in article.findall(".//Chemical")
    ]
    return {
        "pmid": pmid,
        "title": unescape(title),
        "publication_year": year,
        "doi": doi,
        "mesh_terms": _dedupe(mesh_terms),
        "publication_types": _dedupe(publication_types),
        "keywords": _dedupe(keywords),
        "substances": _dedupe([item for item in substances if item]),
    }


def _first_text(element: ET.Element, path: str) -> str:
    found = element.find(path)
    return found.text.strip() if found is not None and found.text else ""


def _pmid_from_path(path: Path) -> str:
    match = re.search(r"PMID_(\d+)", path.stem)
    return match.group(1) if match else ""


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _extract_title(text: str) -> str:
    first = text.split("\n", 1)[0].strip()
    if ":" in first:
        first = first.split(":", 1)[1].strip()
    return first


def _contains(text: str, *needles: str) -> bool:
    lower = text.lower()
    return any(needle.lower() in lower for needle in needles)


def _bool_from_keywords(text: str, keywords: tuple[str, ...]) -> bool:
    return _contains(text, *keywords)


def _extract_pubmed_assist(
    text: str,
    meta: dict[str, Any],
    target_pattern: str,
    retrieval_rank: int | None,
) -> dict[str, Any]:
    terms = " ".join(
        str(item)
        for item in [
            meta.get("title", ""),
            " ".join(meta.get("mesh_terms", [])),
            " ".join(meta.get("publication_types", [])),
            " ".join(meta.get("keywords", [])),
            " ".join(meta.get("substances", [])),
            text[:4000],
        ]
    )
    lower = terms.lower()
    title = str(meta.get("title", "")).lower()
    publication_types = _dedupe([str(item) for item in meta.get("publication_types", []) if item])
    mesh_terms = _dedupe([str(item) for item in meta.get("mesh_terms", []) if item])
    keywords = _dedupe([str(item) for item in meta.get("keywords", []) if item] + _topic_keywords(text, meta))
    substances = _dedupe([str(item) for item in meta.get("substances", []) if item])

    flags = {
        "case_report": "case report" in lower or any("case report" in item.lower() for item in publication_types),
        "lupus_nephritis": _contains(lower, "lupus nephritis", "renal lupus"),
        "renal": _contains(lower, "kidney", "renal", "nephritis", "proteinuria", "glomerul"),
        "infection": _contains(lower, "infection", "sepsis", "pneumonia", "meningitis", "bacteremia", "covid"),
        "neuropsychiatric": _contains(lower, "neuropsychiatric", "seizure", "psychosis", "encephalopathy", "posterior reversible encephalopathy", "stroke") or bool(re.search(r"\bpres\b", lower)),
        "thrombosis_aps": _contains(lower, "antiphospholipid", "thrombosis", "embolism", "deep vein thrombosis") or bool(re.search(r"\baps\b", lower)),
        "renal_transplant_or_esrd": _contains(lower, "renal transplant", "kidney transplant", "end-stage renal", "esrd", "dialysis", "hemodialysis", "haemodialysis"),
        "treatment_response": _contains(lower, "remission", "response", "improved", "improvement", "recovered", "withdrawn from hemodialysis"),
    }
    if "case" in title and "report" in title:
        flags["case_report"] = True

    return {
        "mesh_terms": mesh_terms,
        "publication_types": publication_types,
        "keywords": keywords,
        "substances": substances,
        "pubmed_topic_flags": flags,
        "retrieval_pattern": target_pattern,
        "retrieval_rank": retrieval_rank,
    }


def _topic_keywords(text: str, meta: dict[str, Any]) -> list[str]:
    lower = f"{meta.get('title', '')}\n{text}".lower()
    topics = {
        "case report": ("case report",),
        "lupus nephritis": ("lupus nephritis", "renal lupus"),
        "proteinuria": ("proteinuria", "urine protein", "nephrotic"),
        "hematuria": ("hematuria", "haematuria", "rbc cast"),
        "hypocomplementemia": ("hypocomplementemia", "low complement", "decreased c3", "decreased c4"),
        "anti-dsDNA": ("anti-dsdna", "anti-double stranded dna", "double-stranded dna"),
        "infection": ("infection", "sepsis", "pneumonia", "meningitis", "bacteremia", "covid"),
        "neuropsychiatric": ("neuropsychiatric", "seizure", "psychosis", "encephalopathy", "posterior reversible encephalopathy", "stroke"),
        "thrombosis/APS": ("antiphospholipid", "thrombosis", "embolism", "deep vein thrombosis"),
        "dialysis/ESRD": ("dialysis", "hemodialysis", "haemodialysis", "end-stage renal", "esrd"),
        "treatment response": ("remission", "improved", "response", "recovered"),
    }
    return [label for label, needles in topics.items() if any(needle in lower for needle in needles)]


def _extract_qualitative_evidence(text: str) -> dict[str, bool | None]:
    lower = text.lower()
    return {
        "anti_dsDNA_positive": _regex_bool(lower, (
            r"anti[-\s]?ds[-\s]?dna[^.\n]{0,80}(positive|elevated|high|increased|strongly positive)",
            r"(positive|elevated|high|increased|strongly positive)[^.\n]{0,80}anti[-\s]?ds[-\s]?dna",
            r"double[-\s]?stranded dna[^.\n]{0,80}(positive|elevated|high|increased)",
        )),
        "anti_dsDNA_rising": _regex_bool(lower, (
            r"anti[-\s]?ds[-\s]?dna[^.\n]{0,80}(rising|rose|increased|increasing|elevated)",
            r"(rising|rose|increased|increasing)[^.\n]{0,80}anti[-\s]?ds[-\s]?dna",
        )),
        "hypocomplementemia": _regex_bool(lower, (
            r"(hypocomplementemia|hypocomplementaemia)",
            r"(low|decreased|reduced)[^.\n]{0,40}(complement|c3|c4)",
            r"(c3|c4|complement)[^.\n]{0,40}(low|decreased|reduced)",
        )),
        "complement_decreasing": _regex_bool(lower, (
            r"(c3|c4|complement)[^.\n]{0,60}(decreasing|falling|dropped|declined|reduced)",
            r"(decreasing|falling|dropped|declined|reduced)[^.\n]{0,60}(c3|c4|complement)",
        )),
        "proteinuria_present": _contains(lower, "proteinuria", "urine protein", "urinary protein", "albuminuria", "nephrotic-range"),
        "proteinuria_worsening": _regex_bool(lower, (
            r"(worsening|increased|increasing|progressive|massive|severe|marked)[^.\n]{0,60}proteinuria",
            r"proteinuria[^.\n]{0,60}(worsening|increased|increasing|progressive|massive|severe|marked)",
        )),
        "hematuria_present": _contains(lower, "hematuria", "haematuria", "red blood cell cast", "rbc cast"),
        "renal_biopsy_active_ln": _regex_bool(lower, (
            r"(renal|kidney)[^.\n]{0,20}biopsy[^.\n]{0,120}(lupus nephritis|active|proliferative|crescent|wire loop|immune complex)",
            r"biopsy[^.\n]{0,80}(class|type)\s*(iii|iv|v|vi|3|4|5|6)",
        )),
        "renal_function_worsening": _regex_bool(lower, (
            r"(acute kidney injury|aki|acute renal failure|renal failure|kidney failure|renal impairment)",
            r"(creatinine|scr|egfr)[^.\n]{0,80}(increased|rising|worsening|deteriorated|decreased|declined)",
            r"(increased|rising|worsening|deteriorated|declined)[^.\n]{0,80}(creatinine|scr|egfr|renal function|kidney function)",
        )),
        "infection_described": _case_focused_bool(lower, (
            "sepsis", "pneumonia", "meningitis", "bacteremia", "septicaemia", "septicemia",
            "urinary tract infection", "cellulitis", "abscess", "covid-19", "sars-cov-2",
            "positive culture", "culture grew", "listeria", "parvovirus", "cytomegalovirus",
        )),
        "treatment_response": _case_focused_bool(lower, (
            "good response", "responded", "improved", "improvement", "recovered",
            "withdrawn from hemodialysis", "proteinuria decreased", "proteinuria improved",
        )),
        "remission_described": _case_focused_bool(lower, (
            "complete remission", "partial remission", "remission", "clinical remission", "renal remission",
        )),
        "thrombosis_aps": _contains(lower, "antiphospholipid syndrome", "antiphospholipid antibody", "thrombosis", "embolism", "deep vein thrombosis", "dvt") or bool(re.search(r"\baps\b", lower)),
        "neuropsychiatric": _contains(lower, "neuropsychiatric", "seizure", "psychosis", "encephalopathy", "posterior reversible encephalopathy", "stroke") or bool(re.search(r"\bpres\b", lower)),
        "renal_transplant_or_esrd": _contains(lower, "renal transplant", "kidney transplant", "end-stage renal disease", "esrd", "dialysis", "hemodialysis", "haemodialysis"),
    }


def _regex_bool(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _case_focused_bool(text: str, keywords: tuple[str, ...]) -> bool:
    for keyword in keywords:
        start = 0
        while True:
            idx = text.find(keyword.lower(), start)
            if idx < 0:
                break
            sentence = _sentence_around(text, idx).lower()
            start = idx + len(keyword)
            if not sentence:
                continue
            if any(blocker in sentence for blocker in (
                "risk of",
                "can lead to",
                "may include",
                "literature",
                "review",
                "reported in the literature",
                "adverse events include",
            )):
                continue
            if any(context in sentence for context in (
                "patient",
                "he ",
                "she ",
                "his ",
                "her ",
                "presented",
                "admitted",
                "diagnosed",
                "developed",
                "treated",
                "therapy",
                "after",
                "follow-up",
                "follow up",
            )):
                return True
    return False


def _extract_age(text: str) -> int | None:
    patterns = [
        r"(\d{1,3})[-\s]?year[-\s]?old",
        r"aged (\d{1,3}) years",
        r"age(?:d)?[:\s]+(\d{1,3})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            age = int(match.group(1))
            if 0 <= age <= 120:
                return age
    return None


def _extract_sex(text: str) -> str:
    lower = text.lower()
    patterns = [
        (r"\b(?:woman|female|girl)\b", "F"),
        (r"\b(?:man|male|boy)\b", "M"),
    ]
    for pattern, value in patterns:
        if re.search(pattern, lower):
            return value
    return ""


def _extract_biopsy_class(text: str) -> str:
    patterns = [
        r"(?:ISN/RPS\s*)?(?:class|type)\s*([IVX]+(?:\s*[+/]\s*[IVX]+)?)\b",
        r"LN\s*\((?:ISN\s*)?([IVX]+)\)",
        r"lupus nephritis\s*(?:class|type)?\s*([IVX]+(?:\s*[+/]\s*[IVX]+)?)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return f"class {match.group(1).replace(' ', '').upper()}"
    return ""


def _extract_publication_year(text: str) -> str:
    match = re.search(r"\b(20[1-3]\d|19\d\d)\b", text)
    return match.group(1) if match else ""


def _extract_labs(text: str, patterns: list[tuple[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, float, str]] = set()
    for pattern, default_unit in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            raw_value = match.group(1)
            value = _parse_numeric(raw_value)
            if value is None:
                continue
            unit = ""
            if len(match.groups()) >= 2 and match.group(2):
                unit = match.group(2).replace(" ", "")
            unit = unit or default_unit
            sentence = _sentence_around(text, match.start())
            key = ("reported", value, unit)
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "date": f"reported_{len(out) + 1:02d}",
                "value": value,
                "unit": unit,
                "raw": match.group(0).strip(),
                "source_sentence": sentence,
            })
    return out[:5]


def _parse_numeric(value: str) -> float | None:
    value = value.strip()
    if value.startswith("1:"):
        try:
            return float(value.split(":", 1)[1])
        except ValueError:
            return None
    try:
        return float(value)
    except ValueError:
        return None


def _sentence_around(text: str, pos: int) -> str:
    start = max(text.rfind(".", 0, pos), text.rfind("\n", 0, pos))
    end_dot = text.find(".", pos)
    end_newline = text.find("\n", pos)
    ends = [x for x in (end_dot, end_newline) if x != -1]
    end = min(ends) if ends else min(len(text), pos + 240)
    sentence = text[start + 1:end + 1].strip()
    return re.sub(r"\s+", " ", sentence)[:500]


def _extract_treatments(text: str) -> list[dict[str, str]]:
    lower = text.lower()
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for name, category in sorted(TREATMENT_KEYWORDS, key=lambda item: len(item[0]), reverse=True):
        if name in lower and name not in seen:
            if any(name in existing or existing in name for existing in seen):
                continue
            seen.add(name)
            idx = lower.find(name)
            out.append({
                "date": "reported",
                "name": name,
                "category": category,
                "status": "reported",
                "dose": "",
                "raw": _sentence_around(text, idx),
            })
    return out


def _outcome_bool(text: str, keywords: tuple[str, ...]) -> bool | None:
    return True if _contains(text, *keywords) else None


def _followup_summary(text: str) -> str:
    for keyword in ("remission", "improved", "improvement", "recovered", "relapse", "died", "death"):
        idx = text.lower().find(keyword)
        if idx >= 0:
            return _sentence_around(text, idx)
    return ""


def _confidence(text: str, labs: dict[str, list[dict[str, Any]]]) -> str:
    lab_count = sum(len(v) for v in labs.values())
    if lab_count >= 4 and len(text) >= 5000:
        return "high"
    if lab_count >= 2 or len(text) >= 1500:
        return "moderate"
    return "low"


def _missing_fields(
    labs: dict[str, list[dict[str, Any]]],
    symptoms: dict[str, bool],
    infection: dict[str, bool],
    urine_sediment: dict[str, bool],
    renal_context: dict[str, Any],
) -> list[str]:
    missing: list[str] = []
    for key in REQUIRED_LABS:
        if not labs.get(key):
            missing.append(f"numeric {key} not extracted")
    if not any(symptoms.values()):
        missing.append("no active symptom keywords extracted")
    if not any(infection.values()):
        missing.append("no infection evidence keywords extracted")
    if not urine_sediment.get("active"):
        missing.append("active urine sediment not extracted")
    if not renal_context.get("biopsy_class"):
        missing.append("biopsy class not extracted")
    return missing


def _source_sentences(text: str) -> list[str]:
    keywords = (
        "lupus nephritis",
        "systemic lupus erythematosus",
        "proteinuria",
        "anti-ds",
        "complement",
        "renal biopsy",
        "infection",
        "remission",
    )
    out: list[str] = []
    lower = text.lower()
    for keyword in keywords:
        idx = lower.find(keyword)
        if idx >= 0:
            sentence = _sentence_around(text, idx)
            if sentence and sentence not in out:
                out.append(sentence)
    return out[:8]


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
