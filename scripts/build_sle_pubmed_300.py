from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any


TARGETS = {
    "renal_flare": 80,
    "severe_organ_threatening_flare": 70,
    "infection_mimic_overlap": 50,
    "treatment_response_remission": 40,
    "non_renal_flare": 30,
    "serologic_low_activity": 15,
    "mimic_ambiguous_controls": 15,
}


STATE_TO_BUCKET = {
    "renal_flare_suspected": "renal_flare",
    "severe_organ_threatening_flare": "severe_organ_threatening_flare",
    "infection_mimic_or_overlap": "infection_mimic_overlap",
    "treatment_response_or_remission": "treatment_response_remission",
    "non_renal_flare_likely": "non_renal_flare",
    "serologic_activity": "serologic_low_activity",
    "remission_or_low_activity": "serologic_low_activity",
    "insufficient_evidence": "mimic_ambiguous_controls",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build final stratified 300-case SLE PubMed dataset.")
    parser.add_argument("--base-final-dir", type=Path, required=True, help="Existing final 50 dataset directory.")
    parser.add_argument("--candidate-cases", type=Path, required=True)
    parser.add_argument("--candidate-states", type=Path, required=True)
    parser.add_argument("--search-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.clean and args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    cases_out = args.out_dir / "cases"
    states_out = args.out_dir / "states"
    cases_out.mkdir(parents=True, exist_ok=True)
    states_out.mkdir(parents=True, exist_ok=True)

    pmid_query_buckets = _load_query_buckets(args.search_dir)
    records = _load_records(args.base_final_dir / "cases", args.base_final_dir / "states", "base_final_50", {})
    records.extend(_load_records(args.candidate_cases, args.candidate_states, "candidate", pmid_query_buckets))

    selected: list[dict[str, Any]] = []
    selected_pmids: set[str] = set()
    counts = {bucket: 0 for bucket in TARGETS}

    # Keep the prior curated 50 first. They are already reviewed and should remain stable.
    for record in records:
        if record["source_set"] != "base_final_50":
            continue
        bucket = _assign_bucket(record)
        if counts[bucket] >= TARGETS[bucket]:
            continue
        _select(record, bucket, selected, selected_pmids, counts)

    # Fill each target bucket from the best unused candidates.
    for bucket in TARGETS:
        while counts[bucket] < TARGETS[bucket]:
            candidate = _best_candidate(records, selected_pmids, bucket)
            if candidate is None:
                break
            _select(candidate, bucket, selected, selected_pmids, counts)

    missing = {bucket: TARGETS[bucket] - counts[bucket] for bucket in TARGETS if counts[bucket] < TARGETS[bucket]}

    for index, record in enumerate(selected, start=1):
        case_target = cases_out / f"{record['patient_id']}.json"
        state_target = states_out / f"{record['patient_id']}.state.json"
        shutil.copy2(record["case_file"], case_target)
        shutil.copy2(record["state_file"], state_target)
        record["selection_rank"] = index
        record["final_case_file"] = str(case_target)
        record["final_state_file"] = str(state_target)

    _write_review(args.out_dir / "selection_review.csv", selected)
    summary = {
        "dataset": "sle_pubmed_300",
        "targets": TARGETS,
        "selected_cases": len(selected),
        "selected_states": len(selected),
        "bucket_distribution": counts,
        "missing_to_target": missing,
        "source_distribution": _count(record["source_set"] for record in selected),
        "trajectory_state_distribution": _count(record["trajectory_state"] for record in selected),
        "confidence_distribution": _count(record["confidence"] for record in selected),
        "cases": str(cases_out),
        "states": str(states_out),
        "review": str(args.out_dir / "selection_review.csv"),
    }
    (args.out_dir / "final_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_summary(args.out_dir / "final_summary.md", summary)

    print(f"[build300] selected={len(selected)} missing={sum(missing.values())}")
    print(json.dumps(summary["bucket_distribution"], ensure_ascii=False))
    if missing:
        print(f"[build300] missing_to_target={json.dumps(missing, ensure_ascii=False)}")
        return 2
    return 0


def _load_records(
    cases_dir: Path,
    states_dir: Path,
    source_set: str,
    query_buckets: dict[str, set[str]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for case_file in sorted(cases_dir.glob("PMID_*.json")):
        pmid = case_file.stem.replace("PMID_", "")
        state_file = states_dir / f"PMID_{pmid}.state.json"
        if not state_file.exists():
            continue
        case = json.loads(case_file.read_text(encoding="utf-8-sig"))
        state = json.loads(state_file.read_text(encoding="utf-8-sig"))
        source = case.get("_source", {})
        labs = case.get("labs", {})
        record = {
            "pmid": pmid,
            "patient_id": case.get("patient_id", f"PMID_{pmid}"),
            "title": source.get("title", ""),
            "case_file": case_file,
            "state_file": state_file,
            "source_set": source_set,
            "full_text_tier": source.get("full_text_tier", ""),
            "trajectory_state": state.get("trajectory_state", ""),
            "confidence": state.get("confidence", ""),
            "review_priority": state.get("review_priority", ""),
            "state_scores": state.get("state_scores", {}),
            "query_buckets": sorted(query_buckets.get(pmid, set())),
            "lab_observations": sum(len(series) for series in labs.values() if isinstance(series, list)),
            "qualitative_true": sum(1 for value in case.get("qualitative_evidence", {}).values() if value is True),
        }
        out.append(record)
    return out


def _load_query_buckets(search_dir: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    bucket_dir = search_dir / "pmids_by_bucket"
    for pmid_file in bucket_dir.glob("*.txt"):
        bucket = pmid_file.stem
        for line in pmid_file.read_text(encoding="utf-8").splitlines():
            pmid = line.strip()
            if pmid:
                out.setdefault(pmid, set()).add(bucket)
    return out


def _assign_bucket(record: dict[str, Any]) -> str:
    state_bucket = STATE_TO_BUCKET.get(record["trajectory_state"], "mimic_ambiguous_controls")
    query_buckets = set(record.get("query_buckets", []))
    if "mimic_ambiguous_controls" in query_buckets and record["trajectory_state"] in {
        "insufficient_evidence",
        "infection_mimic_or_overlap",
        "remission_or_low_activity",
        "serologic_activity",
    }:
        return "mimic_ambiguous_controls"
    if "serologic_low_activity" in query_buckets and record["trajectory_state"] in {
        "serologic_activity",
        "remission_or_low_activity",
        "treatment_response_or_remission",
    }:
        return "serologic_low_activity"
    if "non_renal_flare" in query_buckets and record["trajectory_state"] in {
        "non_renal_flare_likely",
        "serologic_activity",
        "remission_or_low_activity",
    }:
        return "non_renal_flare"
    for bucket in query_buckets:
        if bucket == state_bucket:
            return bucket
    return state_bucket


def _best_candidate(records: list[dict[str, Any]], selected_pmids: set[str], bucket: str) -> dict[str, Any] | None:
    candidates = [
        record
        for record in records
        if record["pmid"] not in selected_pmids
        and record["source_set"] == "candidate"
        and _candidate_matches_bucket(record, bucket)
    ]
    if not candidates:
        return None
    non_low = [record for record in candidates if record.get("confidence") != "low"]
    if non_low:
        candidates = non_low
    candidates.sort(key=lambda record: _rank_score(record, bucket), reverse=True)
    return candidates[0]


def _candidate_matches_bucket(record: dict[str, Any], bucket: str) -> bool:
    if _assign_bucket(record) == bucket:
        return True
    return bucket in set(record.get("query_buckets", []))


def _rank_score(record: dict[str, Any], bucket: str) -> float:
    scores = record.get("state_scores", {})
    state = record.get("trajectory_state", "")
    query_buckets = set(record.get("query_buckets", []))
    score = 0.0
    score += {
        "high": 2.0,
        "moderate": 1.0,
        "low": -1.0,
    }.get(record.get("confidence", ""), 0.0)
    score += 0.6 if record.get("full_text_tier") == "pmc" else 0.0
    score += min(1.2, 0.08 * float(record.get("qualitative_true", 0)))
    score += min(0.8, 0.04 * float(record.get("lab_observations", 0)))
    score += 1.0 if bucket in query_buckets else 0.0
    score += 1.4 if _assign_bucket(record) == bucket else 0.0

    state_score_key = {
        "renal_flare": "renal_flare_suspected",
        "severe_organ_threatening_flare": "severe_organ_threatening_flare",
        "infection_mimic_overlap": "infection_mimic_or_overlap",
        "treatment_response_remission": "treatment_response_or_remission",
        "non_renal_flare": "non_renal_flare_likely",
        "serologic_low_activity": "serologic_activity",
        "mimic_ambiguous_controls": "insufficient_evidence",
    }.get(bucket, state)
    score += float(scores.get(state_score_key, 0.0)) * 2.0
    if bucket == "mimic_ambiguous_controls" and "mimic_ambiguous_controls" in query_buckets:
        score += 1.5
    if bucket == "serologic_low_activity" and state in {"serologic_activity", "remission_or_low_activity"}:
        score += 1.0
    return score


def _select(
    record: dict[str, Any],
    bucket: str,
    selected: list[dict[str, Any]],
    selected_pmids: set[str],
    counts: dict[str, int],
) -> None:
    item = dict(record)
    item["final_bucket"] = bucket
    selected.append(item)
    selected_pmids.add(record["pmid"])
    counts[bucket] += 1


def _write_review(path: Path, selected: list[dict[str, Any]]) -> None:
    fields = [
        "selection_rank",
        "final_bucket",
        "pmid",
        "patient_id",
        "trajectory_state",
        "confidence",
        "review_priority",
        "source_set",
        "full_text_tier",
        "query_buckets",
        "qualitative_true",
        "lab_observations",
        "title",
        "case_file",
        "state_file",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in selected:
            row = dict(record)
            row["query_buckets"] = ";".join(record.get("query_buckets", []))
            writer.writerow(row)


def _write_summary(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# SLE PubMed 300 Summary",
        "",
        f"- Selected cases: {summary['selected_cases']}",
        f"- Selected states: {summary['selected_states']}",
        "",
        "## Bucket Distribution",
        "",
    ]
    for bucket, target in TARGETS.items():
        lines.append(f"- `{bucket}`: {summary['bucket_distribution'].get(bucket, 0)} / {target}")
    lines.extend(["", "## Trajectory State Distribution", ""])
    for state, count in sorted(summary["trajectory_state_distribution"].items()):
        lines.append(f"- `{state}`: {count}")
    lines.extend(["", "## Confidence Distribution", ""])
    for confidence, count in sorted(summary["confidence_distribution"].items()):
        lines.append(f"- `{confidence}`: {count}")
    if summary["missing_to_target"]:
        lines.extend(["", "## Missing To Target", ""])
        for bucket, count in summary["missing_to_target"].items():
            lines.append(f"- `{bucket}`: {count}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _count(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return counts


if __name__ == "__main__":
    raise SystemExit(main())
