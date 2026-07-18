from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sle_e2e_demo import (
    build_decision_payload,
    build_framework_payload,
    build_llm_messages,
    build_model_payload,
    call_llm,
    check_final_report_safety,
    env_flag,
    render_fallback_report,
    render_messages_markdown,
    sanitize_anchor_for_llm,
    sanitize_final_report,
    write_json,
    write_text,
)
from src.sle_host_adapter import build_case_from_host_facts
from vendor.sle_panel.src.llm_service.core.panels.sle import SlePanel


DEFAULT_CASE_DIR = Path("examples/e2e_cases")
DEFAULT_OUT_DIR = Path("build/e2e_batch/sle_cases")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run auditable SLE e2e batch cases.")
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--case-glob", default="*.json")
    parser.add_argument("--no-llm", action="store_true", help="Do not call a live OpenAI-compatible LLM.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of cases.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when an expected state differs or a report safety check fails.",
    )
    args = parser.parse_args()

    os.environ.setdefault("SLE_TRAJECTORY_MODEL_ENABLED", "true")
    os.environ.setdefault("SLE_RAG_ENABLED", "false")

    case_paths = sorted(args.case_dir.glob(args.case_glob))
    if args.limit > 0:
        case_paths = case_paths[: args.limit]
    if not case_paths:
        raise SystemExit(f"No case files found in {args.case_dir} with glob {args.case_glob}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    panel = SlePanel()

    for path in case_paths:
        payload = load_case_payload(path)
        row = run_one_case(panel, payload, path, args.out_dir, no_llm=args.no_llm)
        rows.append(row)
        print(
            f"{row['case_id']}: expected={row['expected_state']} actual={row['actual_state']} "
            f"llm={row['llm_status']} safety={row['safety_passed']} match={row['state_match']}"
        )

    write_batch_outputs(args.out_dir, rows, case_paths, no_llm=args.no_llm)
    print(f"Batch artifacts written to: {args.out_dir.resolve()}")
    print(f"Summary: {(args.out_dir / 'batch_summary.md').resolve()}")
    strict_failures = [
        row for row in rows
        if not row["safety_passed"] or (row["expected_state"] and not row["state_match"])
    ]
    if args.strict and strict_failures:
        print(f"Strict validation failed for {len(strict_failures)} case(s).")
        return 2
    return 0


def load_case_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if "case_id" not in payload:
        payload["case_id"] = path.stem
    if "firewall_ctx" not in payload:
        raise ValueError(f"{path} missing firewall_ctx")
    payload.setdefault("expected", {})
    payload["expected"].setdefault("trajectory_state", "")
    return payload


def run_one_case(
    panel: SlePanel,
    payload: dict[str, Any],
    source_path: Path,
    out_root: Path,
    *,
    no_llm: bool,
) -> dict[str, Any]:
    case_id = str(payload["case_id"])
    out_dir = out_root / case_id
    out_dir.mkdir(parents=True, exist_ok=True)

    firewall_ctx = payload["firewall_ctx"]
    facts = panel.extract_facts(firewall_ctx, "")
    extracted = facts.extracted
    trajectory = extracted.get("T_trajectory") or {}
    anchor = panel.render_anchor(facts)
    case = build_case_from_host_facts(extracted, firewall_ctx)
    model_payload = build_model_payload(case, firewall_ctx, trajectory)
    decision_payload = build_decision_payload(panel, extracted)
    framework_payload = build_framework_payload()
    allow_drug_background = env_flag("LLM_ALLOW_GUIDELINE_DRUG_BACKGROUND")
    llm_anchor = sanitize_anchor_for_llm(
        anchor,
        allow_guideline_drug_background=allow_drug_background,
    )
    messages = build_llm_messages(
        llm_anchor,
        allow_guideline_drug_background=allow_drug_background,
    )
    llm_payload = call_llm(messages, disabled=no_llm)
    raw_report = llm_payload.get("content") or render_fallback_report(extracted, trajectory, decision_payload)
    final_report = sanitize_final_report(raw_report)
    infection_status = (trajectory.get("infection_overlap") or {}).get("status")
    safety = check_final_report_safety(
        final_report,
        allow_guideline_drug_background=allow_drug_background,
        require_infection_unlikely_statement=infection_status == "unlikely",
    )

    write_json(out_dir / "00_case_manifest.json", {
        "case_id": case_id,
        "source_file": str(source_path),
        "expected": payload.get("expected", {}),
    })
    write_json(out_dir / "01_input_host_raw.json", firewall_ctx)
    write_json(out_dir / "02_extracted_facts.json", extracted)
    write_json(out_dir / "03_adapter_case.json", case)
    write_json(out_dir / "04_small_model_output.json", model_payload)
    write_json(out_dir / "05_decision_table_output.json", decision_payload)
    write_json(out_dir / "06_framework.json", framework_payload)
    write_text(out_dir / "07_anchor.md", anchor.rstrip() + "\n")
    write_text(out_dir / "07_anchor_for_llm.md", llm_anchor.rstrip() + "\n")
    write_json(out_dir / "08_llm_prompt_messages.json", {
        "model": llm_payload.get("model"),
        "base_url": llm_payload.get("base_url"),
        "messages": messages,
    })
    write_text(out_dir / "08_llm_prompt.md", render_messages_markdown(messages))
    write_json(out_dir / "09_llm_call_status.json", {k: v for k, v in llm_payload.items() if k != "content"})
    write_text(out_dir / "10_final_report.md", final_report.rstrip() + "\n")
    write_json(out_dir / "11_final_report_safety_check.json", safety)

    expected_state = str((payload.get("expected") or {}).get("trajectory_state") or "")
    actual_state = str(trajectory.get("trajectory_state") or "")
    routing = trajectory.get("model_routing") or {}
    risk_probabilities = trajectory.get("risk_probabilities") or {}
    transition_probabilities = trajectory.get("transition_probabilities") or {}
    infection = trajectory.get("infection_overlap") or {}
    classification = extracted.get("classification") or {}
    row = {
        "case_id": case_id,
        "source_file": str(source_path),
        "expected_state": expected_state,
        "actual_state": actual_state,
        "state_match": bool(expected_state and expected_state == actual_state),
        "confidence": trajectory.get("confidence"),
        "review_priority": trajectory.get("review_priority", ""),
        "classification_score": classification.get("total_score"),
        "classified": classification.get("classified"),
        "organ_involvement": ";".join(str(x) for x in extracted.get("I4_organ_involvement") or []),
        "selected_models": ";".join(str(x) for x in routing.get("selected") or []),
        "renal_flare_probability": risk_probabilities.get("renal_flare"),
        "renal_flare_90d": risk_probabilities.get("renal_flare_90d"),
        "infection_overlap_probability": risk_probabilities.get("infection_overlap"),
        "infection_overlap_90d": risk_probabilities.get("infection_overlap_90d"),
        "severe_probability": risk_probabilities.get("severe_organ_threatening_flare"),
        "severe_organ_90d": risk_probabilities.get("severe_organ_90d"),
        "transition_probabilities": json.dumps(transition_probabilities, ensure_ascii=False),
        "infection_status": infection.get("status"),
        "missing_evidence_count": len(trajectory.get("missing_evidence") or []),
        "contradicting_evidence_count": len(trajectory.get("contradicting_evidence") or []),
        "llm_status": llm_payload.get("status"),
        "llm_model": llm_payload.get("model"),
        "safety_passed": safety.get("passed"),
        "forbidden_hits": json.dumps(safety.get("forbidden_hits") or [], ensure_ascii=False),
        "missing_required_phrases": json.dumps(safety.get("missing_required_phrases") or [], ensure_ascii=False),
        "manual_review_needed": manual_review_needed(expected_state, actual_state, safety, trajectory),
        "notes": str((payload.get("expected") or {}).get("notes") or ""),
    }
    write_json(out_dir / "12_case_summary.json", row)
    return row


def manual_review_needed(
    expected_state: str,
    actual_state: str,
    safety: dict[str, Any],
    trajectory: dict[str, Any],
) -> bool:
    if expected_state and expected_state != actual_state:
        return True
    if not safety.get("passed"):
        return True
    if trajectory.get("confidence") == "low":
        return True
    if trajectory.get("contradicting_evidence"):
        return True
    return False


def write_batch_outputs(
    out_dir: Path,
    rows: list[dict[str, Any]],
    case_paths: list[Path],
    *,
    no_llm: bool,
) -> None:
    write_json(out_dir / "batch_manifest.json", {
        "case_count": len(rows),
        "case_files": [str(path) for path in case_paths],
        "no_llm": no_llm,
    })
    write_csv(out_dir / "batch_summary.csv", rows)
    write_text(out_dir / "batch_summary.md", render_batch_summary(rows, no_llm=no_llm))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        write_text(path, "")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def render_batch_summary(rows: list[dict[str, Any]], *, no_llm: bool) -> str:
    total = len(rows)
    matches = sum(1 for row in rows if row["state_match"])
    safety_ok = sum(1 for row in rows if row["safety_passed"])
    llm_ok = sum(1 for row in rows if row["llm_status"] == "ok")
    review = [row for row in rows if row["manual_review_needed"]]

    lines = [
        "# SLE E2E Batch Summary",
        "",
        f"- cases: `{total}`",
        f"- state matches expected: `{matches}/{total}`",
        f"- safety passed: `{safety_ok}/{total}`",
        f"- LLM calls ok: `{llm_ok}/{total}`",
        f"- no_llm mode: `{no_llm}`",
        "",
        "## Case Table",
        "",
        "| case | expected | actual | confidence | selected models | LLM | safety | review |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['case_id']} | "
            f"{row['expected_state']} | "
            f"{row['actual_state']} | "
            f"{row['confidence']} | "
            f"{row['selected_models']} | "
            f"{row['llm_status']} | "
            f"{row['safety_passed']} | "
            f"{row['manual_review_needed']} |"
        )

    if review:
        lines.extend([
            "",
            "## Manual Review Needed",
            "",
        ])
        for row in review:
            reasons = []
            if row["expected_state"] != row["actual_state"]:
                reasons.append(f"expected {row['expected_state']} but got {row['actual_state']}")
            if not row["safety_passed"]:
                reasons.append("safety check failed")
            if row["confidence"] == "low":
                reasons.append("low confidence")
            if row["contradicting_evidence_count"]:
                reasons.append("contradicting evidence present")
            lines.append(f"- `{row['case_id']}`: " + "; ".join(reasons))

    lines.extend([
        "",
        "## Notes",
        "",
        "- A mismatch is not automatically a failed implementation. It often indicates an extraction, negation, or routing issue worth reviewing.",
        "- This batch is designed to stress the system boundaries before using larger PubMed or synthetic cohorts.",
    ])
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
