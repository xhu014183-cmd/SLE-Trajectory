from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any


EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch PubMed/PMC text files for PMID candidates.")
    parser.add_argument("--pmid-list", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--skip-existing-dir", type=Path, action="append", default=[])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--email", default="")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = _existing_pmids(args.skip_existing_dir)
    pmids = [
        _clean_pmid_line(line)
        for line in args.pmid_list.read_text(encoding="utf-8-sig").splitlines()
        if _clean_pmid_line(line) and _clean_pmid_line(line) not in existing
    ]
    if args.limit:
        pmids = pmids[: args.limit]

    manifest: dict[str, Any] = {
        "run_id": f"fetch_pubmed_raw_texts_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
        "pmid_list": str(args.pmid_list),
        "out_dir": str(args.out_dir),
        "skip_existing_dir": [str(p) for p in args.skip_existing_dir],
        "input_pmids": len(pmids),
        "results": [],
    }

    for rank, pmid in enumerate(pmids, start=1):
        try:
            record = fetch_pubmed_record(pmid, api_key=args.api_key, email=args.email)
            text = build_text(record)
            tier = "abstract"
            if record.get("pmc_id"):
                pmc_text = fetch_pmc_text(record["pmc_id"], api_key=args.api_key, email=args.email)
                if len(pmc_text) > len(text):
                    text = f"{build_text(record)}\n\n全文/Full text:\n{pmc_text}"
                    tier = "pmc"

            if len(text.strip()) < 300:
                status = "SHORT"
            else:
                status = "OK"
                (args.out_dir / f"PMID_{pmid}.txt").write_text(text.strip() + "\n", encoding="utf-8")
                meta = {
                    "pmid": pmid,
                    "pmc_id": record.get("pmc_id", ""),
                    "tier": tier,
                    "title": record.get("title", ""),
                    "doi": record.get("doi", ""),
                    "abstract_chars": len(record.get("abstract", "")),
                    "full_text_chars": max(0, len(text) - len(build_text(record))),
                    "case_text_chars": len(text),
                    "retrieval_rank": rank,
                }
                (args.out_dir / f"PMID_{pmid}.meta.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            manifest["results"].append({
                "pmid": pmid,
                "pmc_id": record.get("pmc_id", ""),
                "title": record.get("title", ""),
                "tier": tier,
                "status": status,
                "text_file": str(args.out_dir / f"PMID_{pmid}.txt") if status == "OK" else "",
                "chars": len(text),
            })
            print(f"[{rank}/{len(pmids)}] PMID {pmid}: {status} {tier} chars={len(text)}")
        except Exception as exc:  # noqa: BLE001
            manifest["results"].append({"pmid": pmid, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{rank}/{len(pmids)}] PMID {pmid}: FAIL {type(exc).__name__}: {exc}")
        time.sleep(0.12 if args.api_key else 0.35)

    manifest["summary"] = dict(_count(item["status"] for item in manifest["results"]))
    (args.out_dir / "crawl_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["summary"], ensure_ascii=False))
    return 0


def fetch_pubmed_record(pmid: str, *, api_key: str = "", email: str = "") -> dict[str, Any]:
    params = {"db": "pubmed", "id": pmid, "retmode": "xml", "tool": "sle_final50_fetch"}
    if api_key:
        params["api_key"] = api_key
    if email:
        params["email"] = email
    root = _xml_get(f"{EUTILS}/efetch.fcgi?{urllib.parse.urlencode(params)}")
    article = root.find(".//PubmedArticle")
    if article is None:
        raise RuntimeError("PubMed article not found")
    title = _join_text(article.find(".//ArticleTitle"))
    abstract = "\n".join(_join_text(x) for x in article.findall(".//AbstractText") if _join_text(x))
    doi = ""
    pmc_id = ""
    for item in article.findall(".//ArticleId"):
        id_type = item.attrib.get("IdType", "")
        value = (item.text or "").strip()
        if id_type == "doi":
            doi = value
        elif id_type == "pmc":
            pmc_id = value
    year = _text(article.find(".//Article/Journal/JournalIssue/PubDate/Year"))
    journal = _join_text(article.find(".//Article/Journal/Title"))
    return {
        "pmid": pmid,
        "pmc_id": pmc_id,
        "title": title,
        "abstract": abstract,
        "doi": doi,
        "journal": journal,
        "publication_year": year,
    }


def fetch_pmc_text(pmc_id: str, *, api_key: str = "", email: str = "") -> str:
    clean_id = pmc_id.replace("PMC", "")
    params = {"db": "pmc", "id": clean_id, "retmode": "xml", "tool": "sle_final50_fetch"}
    if api_key:
        params["api_key"] = api_key
    if email:
        params["email"] = email
    root = _xml_get(f"{EUTILS}/efetch.fcgi?{urllib.parse.urlencode(params)}")
    chunks: list[str] = []
    for elem in root.findall(".//body//p") + root.findall(".//abstract//p"):
        text = _join_text(elem)
        if text:
            chunks.append(text)
    if not chunks:
        chunks = [_join_text(root)]
    return "\n".join(chunks)[:50000]


def build_text(record: dict[str, Any]) -> str:
    parts = [
        f"标题: {record.get('title', '')}",
        f"PMID: {record.get('pmid', '')}",
        f"PMCID: {record.get('pmc_id', '')}",
        f"DOI: {record.get('doi', '')}",
        f"Journal: {record.get('journal', '')}",
        f"Year: {record.get('publication_year', '')}",
        "",
        "摘要/Abstract:",
        record.get("abstract", ""),
    ]
    return "\n".join(parts)


def _xml_get(url: str) -> ET.Element:
    with urllib.request.urlopen(url, timeout=45) as response:
        return ET.fromstring(response.read())


def _join_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return re.sub(r"\s+", " ", " ".join(elem.itertext())).strip()


def _text(elem: ET.Element | None) -> str:
    return elem.text.strip() if elem is not None and elem.text else ""


def _existing_pmids(dirs: list[Path]) -> set[str]:
    out: set[str] = set()
    for directory in dirs:
        if not directory.exists():
            continue
        for path in directory.glob("PMID_*.json"):
            match = re.search(r"PMID_(\d+)", path.stem)
            if match:
                out.add(match.group(1))
        for path in directory.glob("PMID_*.txt"):
            match = re.search(r"PMID_(\d+)", path.stem)
            if match:
                out.add(match.group(1))
    return out


def _clean_pmid_line(line: str) -> str:
    return line.strip().lstrip("\ufeff")


def _count(items: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return counts


if __name__ == "__main__":
    raise SystemExit(main())
