from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


BUCKETS: dict[str, dict[str, Any]] = {
    "renal_flare": {
        "target": 80,
        "query": (
            '("systemic lupus erythematosus"[Title/Abstract] OR SLE[Title/Abstract]) '
            'AND ("lupus nephritis"[Title/Abstract] OR "renal flare"[Title/Abstract] '
            'OR proteinuria[Title/Abstract] OR "kidney biopsy"[Title/Abstract] '
            'OR glomerulonephritis[Title/Abstract]) '
            'AND ("Case Reports"[Publication Type] OR "case report"[Title/Abstract])'
        ),
    },
    "severe_organ_threatening_flare": {
        "target": 70,
        "query": (
            '("systemic lupus erythematosus"[Title/Abstract] OR SLE[Title/Abstract]) '
            'AND (neuropsychiatric[Title/Abstract] OR seizure[Title/Abstract] '
            'OR psychosis[Title/Abstract] OR "diffuse alveolar hemorrhage"[Title/Abstract] '
            'OR "pulmonary hemorrhage"[Title/Abstract] OR myocarditis[Title/Abstract] '
            'OR "cardiac tamponade"[Title/Abstract] OR thrombosis[Title/Abstract] '
            'OR antiphospholipid[Title/Abstract] OR "macrophage activation syndrome"[Title/Abstract] '
            'OR "thrombotic microangiopathy"[Title/Abstract] OR dialysis[Title/Abstract]) '
            'AND ("Case Reports"[Publication Type] OR "case report"[Title/Abstract])'
        ),
    },
    "infection_mimic_overlap": {
        "target": 50,
        "query": (
            '("systemic lupus erythematosus"[Title/Abstract] OR SLE[Title/Abstract] '
            'OR "lupus nephritis"[Title/Abstract]) '
            'AND (infection[Title/Abstract] OR sepsis[Title/Abstract] OR pneumonia[Title/Abstract] '
            'OR cytomegalovirus[Title/Abstract] OR CMV[Title/Abstract] OR tuberculosis[Title/Abstract] '
            'OR dengue[Title/Abstract] OR "COVID-19"[Title/Abstract] OR bacterial[Title/Abstract] '
            'OR viral[Title/Abstract] OR fungal[Title/Abstract] OR pyelonephritis[Title/Abstract] '
            'OR culture[Title/Abstract]) '
            'AND ("Case Reports"[Publication Type] OR "case report"[Title/Abstract])'
        ),
    },
    "treatment_response_remission": {
        "target": 40,
        "query": (
            '("systemic lupus erythematosus"[Title/Abstract] OR SLE[Title/Abstract] '
            'OR "lupus nephritis"[Title/Abstract]) '
            'AND (remission[Title/Abstract] OR response[Title/Abstract] OR refractory[Title/Abstract] '
            'OR belimumab[Title/Abstract] OR rituximab[Title/Abstract] OR anifrolumab[Title/Abstract] '
            'OR mycophenolate[Title/Abstract] OR cyclophosphamide[Title/Abstract] '
            'OR tacrolimus[Title/Abstract] OR voclosporin[Title/Abstract] '
            'OR telitacicept[Title/Abstract] OR daratumumab[Title/Abstract]) '
            'AND ("Case Reports"[Publication Type] OR "case report"[Title/Abstract])'
        ),
    },
    "non_renal_flare": {
        "target": 30,
        "query": (
            '("systemic lupus erythematosus"[Title/Abstract] OR SLE[Title/Abstract]) '
            'AND (arthritis[Title/Abstract] OR rash[Title/Abstract] OR cutaneous[Title/Abstract] '
            'OR serositis[Title/Abstract] OR pleuritis[Title/Abstract] OR pericarditis[Title/Abstract] '
            'OR thrombocytopenia[Title/Abstract] OR "autoimmune hemolytic anemia"[Title/Abstract] '
            'OR enteritis[Title/Abstract]) '
            'AND ("Case Reports"[Publication Type] OR "case report"[Title/Abstract]) '
            'NOT "lupus nephritis"[Title/Abstract]'
        ),
    },
    "serologic_low_activity": {
        "target": 15,
        "query": (
            '("systemic lupus erythematosus"[Title/Abstract] OR SLE[Title/Abstract]) '
            'AND ("serologic activity"[Title/Abstract] OR "low disease activity"[Title/Abstract] '
            'OR remission[Title/Abstract] OR hypocomplementemia[Title/Abstract] '
            'OR "anti-dsDNA"[Title/Abstract] OR "clinically quiescent"[Title/Abstract]) '
            'AND ("Case Reports"[Publication Type] OR "case report"[Title/Abstract])'
        ),
    },
    "mimic_ambiguous_controls": {
        "target": 15,
        "query": (
            '("systemic lupus erythematosus"[Title/Abstract] OR lupus[Title/Abstract] '
            'OR "lupus nephritis"[Title/Abstract]) '
            'AND ("lupus-like"[Title/Abstract] OR mimicking[Title/Abstract] '
            'OR mimic[Title/Abstract] OR "full-house nephropathy"[Title/Abstract] '
            'OR "IgA nephropathy"[Title/Abstract] OR syphilis[Title/Abstract] '
            'OR mercury[Title/Abstract] OR Castleman[Title/Abstract] '
            'OR "drug-induced lupus"[Title/Abstract]) '
            'AND ("Case Reports"[Publication Type] OR "case report"[Title/Abstract])'
        ),
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Search PubMed for stratified SLE case-report PMID candidates.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--retmax", type=int, default=500, help="Maximum PMIDs per bucket.")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--email", default="")
    parser.add_argument("--exclude-dir", type=Path, action="append", default=[])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bucket_dir = args.out_dir / "pmids_by_bucket"
    bucket_dir.mkdir(parents=True, exist_ok=True)

    excluded = _existing_pmids(args.exclude_dir)
    manifest: dict[str, Any] = {
        "run_id": datetime.now(timezone.utc).strftime("sle_pubmed_search_%Y%m%d_%H%M%S_utc"),
        "retmax": args.retmax,
        "excluded_pmids": len(excluded),
        "buckets": {},
    }

    combined: list[str] = []
    seen: set[str] = set()
    for bucket, cfg in BUCKETS.items():
        ids, count = esearch(cfg["query"], retmax=args.retmax, api_key=args.api_key, email=args.email)
        ids = [pmid for pmid in ids if pmid not in excluded]
        (bucket_dir / f"{bucket}.txt").write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")
        for pmid in ids:
            if pmid not in seen:
                seen.add(pmid)
                combined.append(pmid)
        manifest["buckets"][bucket] = {
            "target": cfg["target"],
            "query": cfg["query"],
            "pubmed_count": count,
            "returned_after_exclusion": len(ids),
            "pmid_file": str(bucket_dir / f"{bucket}.txt"),
        }
        print(f"[search] {bucket}: pubmed_count={count} kept={len(ids)}")
        time.sleep(0.12 if args.api_key else 0.35)

    (args.out_dir / "candidate_pmids.txt").write_text("\n".join(combined) + ("\n" if combined else ""), encoding="utf-8")
    manifest["unique_candidate_pmids"] = len(combined)
    manifest["candidate_pmid_file"] = str(args.out_dir / "candidate_pmids.txt")
    (args.out_dir / "search_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[search] unique_candidate_pmids={len(combined)}")
    return 0


def esearch(term: str, *, retmax: int, api_key: str = "", email: str = "") -> tuple[list[str], int]:
    params = {
        "db": "pubmed",
        "term": term,
        "retmode": "json",
        "retmax": str(retmax),
        "sort": "relevance",
        "tool": "sle_pubmed_case_search",
    }
    if api_key:
        params["api_key"] = api_key
    if email:
        params["email"] = email
    url = f"{EUTILS}/esearch.fcgi?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=45) as response:
        data = json.loads(response.read().decode("utf-8"))
    result = data.get("esearchresult", {})
    return [str(pmid) for pmid in result.get("idlist", [])], int(result.get("count", 0))


def _existing_pmids(dirs: list[Path]) -> set[str]:
    out: set[str] = set()
    for directory in dirs:
        if not directory.exists():
            continue
        for path in directory.rglob("PMID_*"):
            match = re.search(r"PMID_(\d+)", path.name)
            if match:
                out.add(match.group(1))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
