from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_sle_pubmed_300 import (  # noqa: E402
    _candidate_matches_bucket,
    _load_query_buckets,
    _load_records,
    _rank_score,
)


TEST50_TARGETS = {
    "renal_flare": 13,
    "severe_organ_threatening_flare": 12,
    "infection_mimic_overlap": 8,
    "treatment_response_remission": 7,
    "non_renal_flare": 5,
    "serologic_low_activity": 3,
    "mimic_ambiguous_controls": 2,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a held-out 50-case SLE PubMed test set.")
    parser.add_argument("--candidate-cases", type=Path, default=Path("build/sle_pubmed_300/cases_v2"))
    parser.add_argument("--candidate-states", type=Path, default=Path("build/sle_pubmed_300/states_v2"))
    parser.add_argument("--search-dir", type=Path, default=Path("build/sle_pubmed_300"))
    parser.add_argument("--exclude-dir", type=Path, action="append", default=[Path("build/sle_pubmed_300/final_sle_pubmed_300/cases")])
    parser.add_argument("--out-dir", type=Path, default=Path("build/sle_pubmed_300/test_sle_pubmed_50"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.clean and args.out_dir.exists():
        safe_remove_tree(args.out_dir)
    cases_out = args.out_dir / "cases"
    states_out = args.out_dir / "states"
    cases_out.mkdir(parents=True, exist_ok=True)
    states_out.mkdir(parents=True, exist_ok=True)

    excluded_pmids = load_excluded_pmids(args.exclude_dir)
    query_buckets = _load_query_buckets(args.search_dir)
    records = _load_records(args.candidate_cases, args.candidate_states, "heldout_candidate", query_buckets)
    records = [
        record for record in records
        if record["pmid"] not in excluded_pmids and record["confidence"] != "low"
    ]

    selected: list[dict[str, Any]] = []
    selected_pmids: set[str] = set()
    missing: dict[str, int] = {}
    for bucket, target in TEST50_TARGETS.items():
        candidates = [
            record for record in records
            if record["pmid"] not in selected_pmids and _candidate_matches_bucket(record, bucket)
        ]
        candidates.sort(key=lambda record: _rank_score(record, bucket), reverse=True)
        chosen = candidates[:target]
        if len(chosen) < target:
            missing[bucket] = target - len(chosen)
        for record in chosen:
            item = dict(record)
            item["final_bucket"] = bucket
            selected.append(item)
            selected_pmids.add(record["pmid"])

    for idx, record in enumerate(selected, start=1):
        record["selection_rank"] = idx
        case_target = cases_out / f"{record['patient_id']}.json"
        state_target = states_out / f"{record['patient_id']}.state.json"
        shutil.copy2(record["case_file"], case_target)
        shutil.copy2(record["state_file"], state_target)
        record["final_case_file"] = str(case_target)
        record["final_state_file"] = str(state_target)

    write_review(args.out_dir / "selection_review.csv", selected)
    manifest = {
        "dataset": "test_sle_pubmed_50",
        "purpose": "held-out test set for final_sle_pubmed_300",
        "targets": TEST50_TARGETS,
        "selected_cases": len(selected),
        "selected_states": len(selected),
        "excluded_training_pmids": len(excluded_pmids),
        "bucket_distribution": dict(Counter(record["final_bucket"] for record in selected)),
        "trajectory_state_distribution": dict(Counter(record["trajectory_state"] for record in selected)),
        "confidence_distribution": dict(Counter(record["confidence"] for record in selected)),
        "missing_to_target": missing,
        "cases": str(cases_out),
        "states": str(states_out),
        "review": str(args.out_dir / "selection_review.csv"),
    }
    (args.out_dir / "final_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "final_summary.md").write_text(render_summary(manifest), encoding="utf-8")

    print(json.dumps({
        "selected_cases": len(selected),
        "bucket_distribution": manifest["bucket_distribution"],
        "confidence_distribution": manifest["confidence_distribution"],
        "missing_to_target": missing,
    }, ensure_ascii=False, indent=2))
    return 0 if not missing and len(selected) == sum(TEST50_TARGETS.values()) else 2


def load_excluded_pmids(dirs: list[Path]) -> set[str]:
    out: set[str] = set()
    for directory in dirs:
        if not directory.exists():
            continue
        for path in directory.glob("PMID_*.json"):
            out.add(path.stem.replace("PMID_", ""))
    return out


def write_review(path: Path, selected: list[dict[str, Any]]) -> None:
    fields = [
        "selection_rank", "final_bucket", "pmid", "patient_id",
        "trajectory_state", "confidence", "review_priority", "source_set",
        "full_text_tier", "query_buckets", "qualitative_true",
        "lab_observations", "title", "case_file", "state_file",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in selected:
            row = dict(record)
            row["query_buckets"] = ";".join(record.get("query_buckets", []))
            writer.writerow(row)


def render_summary(manifest: dict[str, Any]) -> str:
    lines = [
        "# SLE PubMed Test 50 Summary",
        "",
        "- Purpose: held-out test set for final_sle_pubmed_300",
        f"- Selected cases: {manifest['selected_cases']}",
        f"- Selected states: {manifest['selected_states']}",
        f"- Excluded training PMIDs: {manifest['excluded_training_pmids']}",
        "",
        "## Bucket Distribution",
        "",
    ]
    for bucket, target in TEST50_TARGETS.items():
        lines.append(f"- `{bucket}`: {manifest['bucket_distribution'].get(bucket, 0)} / {target}")
    lines.extend(["", "## Trajectory State Distribution", ""])
    for label, count in sorted(manifest["trajectory_state_distribution"].items()):
        lines.append(f"- `{label}`: {count}")
    lines.extend(["", "## Confidence Distribution", ""])
    for confidence, count in sorted(manifest["confidence_distribution"].items()):
        lines.append(f"- `{confidence}`: {count}")
    if manifest["missing_to_target"]:
        lines.extend(["", "## Missing To Target", ""])
        for bucket, count in manifest["missing_to_target"].items():
            lines.append(f"- `{bucket}`: {count}")
    return "\n".join(lines) + "\n"


def safe_remove_tree(path: Path) -> None:
    resolved = path.resolve()
    root = REPO_ROOT.resolve()
    if not str(resolved).startswith(str(root)):
        raise ValueError(f"refusing to remove outside repo: {resolved}")
    shutil.rmtree(resolved)


if __name__ == "__main__":
    raise SystemExit(main())
