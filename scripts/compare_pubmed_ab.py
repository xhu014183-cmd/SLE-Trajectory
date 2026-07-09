from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare PubMed SLE A/B extraction outputs.")
    parser.add_argument("--ab-dir", type=Path, default=Path("build/ab_tests/pubmed_sle_n50_v1_vs_v2_20260708"))
    parser.add_argument("--a-cases", type=Path)
    parser.add_argument("--a-states", type=Path)
    parser.add_argument("--b-cases", type=Path)
    parser.add_argument("--b-states", type=Path)
    args = parser.parse_args()

    ab_dir = args.ab_dir
    a_cases = args.a_cases or ab_dir / "a_baseline_cases"
    a_states = args.a_states or ab_dir / "a_baseline_states"
    b_cases = args.b_cases or ab_dir / "b_v2_cases"
    b_states = args.b_states or ab_dir / "b_v2_states"

    report = compare(a_cases, a_states, b_cases, b_states)

    ab_dir.mkdir(parents=True, exist_ok=True)
    (ab_dir / "ab_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_csv(ab_dir / "ab_review.csv", report["rows"])
    (ab_dir / "ab_summary.md").write_text(_summary_md(report), encoding="utf-8")

    print(f"[ab] cases={report['summary']['paired_cases']} changed={report['summary']['changed_states']}")
    print(f"[ab] report={ab_dir / 'ab_report.json'}")
    print(f"[ab] review={ab_dir / 'ab_review.csv'}")
    print(f"[ab] summary={ab_dir / 'ab_summary.md'}")
    return 0


def compare(a_cases: Path, a_states: Path, b_cases: Path, b_states: Path) -> dict[str, Any]:
    a_state_files = {p.stem.replace(".state", ""): p for p in a_states.glob("PMID_*.state.json")}
    b_state_files = {p.stem.replace(".state", ""): p for p in b_states.glob("PMID_*.state.json")}
    pmids = sorted(set(a_state_files) & set(b_state_files))

    rows: list[dict[str, Any]] = []
    for patient_id in pmids:
        a_state = _read_json(a_state_files[patient_id])
        b_state = _read_json(b_state_files[patient_id])
        a_case_file = a_cases / f"{patient_id}.json"
        b_case_file = b_cases / f"{patient_id}.json"
        a_case = _read_json(a_case_file)
        b_case = _read_json(b_case_file)

        scores = b_state.get("state_scores", {})
        top_label, top_score = _top_score(scores)
        alt_label, alt_score = _second_score(scores)
        q = b_case.get("qualitative_evidence", {})
        assist = b_case.get("pubmed_assist", {})

        rows.append({
            "patient_id": patient_id,
            "pmid": b_case.get("_source", {}).get("pmid", patient_id.replace("PMID_", "")),
            "a_state": a_state.get("trajectory_state", ""),
            "b_state": b_state.get("trajectory_state", ""),
            "changed_state": a_state.get("trajectory_state", "") != b_state.get("trajectory_state", ""),
            "a_confidence": a_state.get("confidence", ""),
            "b_confidence": b_state.get("confidence", ""),
            "confidence_delta": _confidence_delta(a_state.get("confidence", ""), b_state.get("confidence", "")),
            "review_priority": b_state.get("review_priority", ""),
            "b_top_score_label": top_label,
            "b_top_score": top_score,
            "b_second_score_label": alt_label,
            "b_second_score": alt_score,
            "score_margin": round(top_score - alt_score, 3),
            "a_lab_observations": _lab_count(a_case),
            "b_lab_observations": _lab_count(b_case),
            "qualitative_true": sum(1 for value in q.values() if value is True),
            "mesh_terms": len(assist.get("mesh_terms", [])),
            "publication_types": "|".join(assist.get("publication_types", [])),
            "topic_flags_true": "|".join(k for k, v in assist.get("pubmed_topic_flags", {}).items() if v is True),
            "source_tier": b_case.get("_source", {}).get("full_text_tier", ""),
            "a_case_file": str(a_case_file),
            "b_case_file": str(b_case_file),
            "a_state_file": str(a_state_files[patient_id]),
            "b_state_file": str(b_state_files[patient_id]),
        })

    summary = {
        "paired_cases": len(rows),
        "a_state_distribution": dict(Counter(row["a_state"] for row in rows)),
        "b_state_distribution": dict(Counter(row["b_state"] for row in rows)),
        "changed_states": sum(1 for row in rows if row["changed_state"]),
        "a_confidence_distribution": dict(Counter(row["a_confidence"] for row in rows)),
        "b_confidence_distribution": dict(Counter(row["b_confidence"] for row in rows)),
        "confidence_delta_distribution": dict(Counter(row["confidence_delta"] for row in rows)),
        "review_priority_distribution": dict(Counter(row["review_priority"] for row in rows)),
        "source_tier_distribution": dict(Counter(row["source_tier"] for row in rows)),
        "cases_with_mesh_terms": sum(1 for row in rows if row["mesh_terms"] > 0),
        "cases_with_qualitative_evidence": sum(1 for row in rows if row["qualitative_true"] > 0),
        "total_qualitative_true_flags": sum(row["qualitative_true"] for row in rows),
        "lab_observations_changed": sum(1 for row in rows if row["a_lab_observations"] != row["b_lab_observations"]),
    }
    transition_counts = Counter(f"{row['a_state']} -> {row['b_state']}" for row in rows)
    summary["state_transitions"] = dict(transition_counts)

    return {
        "ab_name": "pubmed_sle_n50_v1_vs_v2_20260708",
        "a_group": {
            "label": "v1_baseline",
            "cases": str(a_cases),
            "states": str(a_states),
        },
        "b_group": {
            "label": "v2_pubmed_qualitative_assist",
            "cases": str(b_cases),
            "states": str(b_states),
        },
        "summary": summary,
        "rows": rows,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _summary_md(report: dict[str, Any]) -> str:
    summary = report["summary"]
    changed = [row for row in report["rows"] if row["changed_state"]]
    high_review = [row for row in report["rows"] if row["review_priority"] == "high"]
    lines = [
        "# PubMed SLE A/B Test Summary",
        "",
        "## Groups",
        "",
        f"- A: {report['a_group']['label']} ({report['a_group']['cases']})",
        f"- B: {report['b_group']['label']} ({report['b_group']['cases']})",
        "",
        "## Headline Metrics",
        "",
        f"- Paired cases: {summary['paired_cases']}",
        f"- Changed state labels: {summary['changed_states']}",
        f"- Cases with PubMed MeSH terms: {summary['cases_with_mesh_terms']}",
        f"- Cases with qualitative evidence: {summary['cases_with_qualitative_evidence']}",
        f"- Total qualitative true flags: {summary['total_qualitative_true_flags']}",
        f"- Lab observation count changed: {summary['lab_observations_changed']}",
        "",
        "## A State Distribution",
        "",
        _counter_block(summary["a_state_distribution"]),
        "",
        "## B State Distribution",
        "",
        _counter_block(summary["b_state_distribution"]),
        "",
        "## Review Priority",
        "",
        _counter_block(summary["review_priority_distribution"]),
        "",
        "## State Transitions",
        "",
        _counter_block(summary["state_transitions"]),
        "",
        "## Changed Cases",
        "",
    ]
    if changed:
        lines.extend(
            f"- {row['pmid']}: {row['a_state']} -> {row['b_state']} "
            f"({row['a_confidence']} -> {row['b_confidence']}, review={row['review_priority']}, "
            f"top={row['b_top_score_label']}:{row['b_top_score']})"
            for row in changed
        )
    else:
        lines.append("- No state-label changes.")
    lines.extend([
        "",
        "## High Review Queue",
        "",
    ])
    if high_review:
        lines.extend(
            f"- {row['pmid']}: {row['b_state']} ({row['b_confidence']}), "
            f"qualitative_true={row['qualitative_true']}, flags={row['topic_flags_true']}"
            for row in high_review
        )
    else:
        lines.append("- No high-priority review cases.")
    lines.append("")
    return "\n".join(lines)


def _counter_block(values: dict[str, int]) -> str:
    if not values:
        return "- none"
    return "\n".join(f"- {key}: {value}" for key, value in sorted(values.items(), key=lambda item: (-item[1], item[0])))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _lab_count(case: dict[str, Any]) -> int:
    return sum(len(series) for series in case.get("labs", {}).values())


def _top_score(scores: dict[str, float]) -> tuple[str, float]:
    if not scores:
        return "", 0.0
    label, score = max(scores.items(), key=lambda item: item[1])
    return label, float(score)


def _second_score(scores: dict[str, float]) -> tuple[str, float]:
    if len(scores) < 2:
        return "", 0.0
    label, score = sorted(scores.items(), key=lambda item: item[1], reverse=True)[1]
    return label, float(score)


def _confidence_delta(a: str, b: str) -> str:
    order = {"low": 0, "moderate": 1, "high": 2}
    delta = order.get(b, 0) - order.get(a, 0)
    if delta > 0:
        return "up"
    if delta < 0:
        return "down"
    return "same"


if __name__ == "__main__":
    raise SystemExit(main())
