from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any


SUPPLEMENT_DECISIONS: dict[str, dict[str, Any]] = {
    "35810325": {
        "include": True,
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "reason": "SLE presenting in pregnancy with cardiac tamponade plus renal activity signals; organ-threatening serositis/renal involvement.",
    },
    "35989318": {
        "include": True,
        "label": "renal_flare_suspected",
        "confidence": "high",
        "reason": "Urticarial vasculitis presentation enabled early diagnosis of lupus nephritis; renal trajectory explicit.",
    },
    "36172377": {
        "include": True,
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "reason": "Severe active lupus nephritis requiring kidney replacement therapy, treated with belimumab plus standard therapy.",
    },
    "37005706": {
        "include": True,
        "label": "renal_flare_suspected",
        "confidence": "moderate",
        "reason": "Lupus nephritis preceded by minimal change disease and membranous glomerulonephritis; renal case is explicit.",
    },
    "37365496": {
        "include": True,
        "label": "infection_mimic_or_overlap",
        "confidence": "high",
        "reason": "Dengue hemorrhagic fever with bleeding/fluid overload in active lupus nephritis; infection overlap dominates.",
    },
    "37488532": {
        "include": True,
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "reason": "Membranous lupus nephritis with dual ANCA/anti-GBM crescentic glomerulonephritis; organ-threatening renal disease.",
    },
    "37653777": {
        "include": True,
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "reason": "Severe childhood-onset SLE with diffuse proliferative glomerulonephritis; high-quality PMC case.",
    },
    "38113898": {
        "include": True,
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "reason": "Severe neuropsychiatric lupus and lupus nephritis with viral infections/aspiration pneumonia; organ-threatening plus infection context.",
    },
    "38502235": {
        "include": True,
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "reason": "SLE presenting with atypical hemolytic uremic syndrome and renal involvement; severe organ-threatening trajectory.",
    },
}


EXCLUDE_SUPPLEMENT_REASONS: dict[str, str] = {
    "35792508": "FGF23/hypophosphatemia case, not a clear SLE/LN trajectory.",
    "35811138": "Case series of 8 cases rather than a single case JSON target.",
    "35961687": "Idiopathic multicentric Castleman disease mimic, not SLE/LN gold case.",
    "35993437": "Premature ovarian failure presentation; renal/SLE trajectory not sufficiently clear.",
    "36029470": "Pregnancy exposure review/case report with low trajectory evidence.",
    "36169251": "Joint deformity/Jaccoud case, low renal trajectory evidence.",
    "36336892": "Case-based review/abstract with low current trajectory evidence.",
    "36420549": "SLE fever/pancytopenia case without enough LN trajectory focus for final 50.",
    "36550841": "Interferon-induced severe lupus/adverse reaction focus.",
    "36810336": "Fibrillar glomerulonephritis with no evidence of lupus nephritis.",
    "36867000": "Mercury exposure mimicking SLE.",
    "36880687": "Three-case flare report during SARS-CoV-2 infection, not single-case final target.",
    "36999279": "Central serous chorioretinopathy focus; low SLE/LN trajectory evidence.",
    "37055294": "Transplant antibody-mediated rejection case.",
    "37128132": "CMV-associated collapsing FSGS after kidney transplant, not clean SLE/LN case.",
    "37218552": "Refractory LN with telitacicept is suitable but held as reserve; enough higher-quality PMC replacements selected.",
    "37312164": "Suitable but held as reserve; enough higher-quality replacements selected.",
    "37563241": "Daratumumab refractory LN case held as reserve.",
    "37650922": "Abatacept refractory LN case held as reserve.",
    "37773731": "Nivolumab-induced LN relapse held as reserve.",
    "37778328": "Treatment-response LN abstract held as reserve.",
    "37837535": "Pauci-immune crescentic GN diagnostic dilemma, suspected SLE rather than clean case.",
    "37839033": "Secukinumab-induced SLE without enough LN final-set priority.",
    "37839882": "Syphilis-related membranous nephropathy, mimic.",
    "37902434": "Infliximab biosimilar-induced LN abstract held as reserve.",
    "37946319": "Cranial polyneuritis jSLE, suitable but lower priority than selected cases.",
    "38065629": "Urinary thyroid hormone loss, low trajectory relevance.",
    "38184810": "Enteritis SLE diagnosis case, suitable but lower priority than selected cases.",
    "38256339": "Retroperitoneal bleeding in SLE, suitable but lower priority than selected cases.",
    "38280123": "Lupus-like membranous nephropathy postpartum; ambiguous SLE/LN status.",
    "38469558": "Complement deficiency SLE case, suitable but not needed after selected 9.",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build final 50 SLE PubMed cases from curated base + supplement.")
    parser.add_argument("--ab-dir", type=Path, default=Path("build/ab_tests/pubmed_sle_n50_v1_vs_v2_20260708"))
    parser.add_argument("--supplement-dir", type=Path, default=Path("build/final50_supplement"))
    parser.add_argument("--out-dir", type=Path, default=Path("build/final_sle_pubmed_50"))
    parser.add_argument("--clean", action="store_true", help="Remove known intermediate supplement output after final set is built")
    args = parser.parse_args()

    final_cases = args.out_dir / "cases"
    final_states = args.out_dir / "states"
    for directory in (final_cases, final_states):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)

    rows: list[dict[str, Any]] = []
    base_cases = args.ab_dir / "training_ready_cases"
    base_states = args.ab_dir / "training_ready_states"
    for case_file in sorted(base_cases.glob("PMID_*.json")):
        patient_id = case_file.stem
        state_file = base_states / f"{patient_id}.state.json"
        shutil.copy2(case_file, final_cases / case_file.name)
        shutil.copy2(state_file, final_states / state_file.name)
        state = json.loads(state_file.read_text(encoding="utf-8"))
        case = json.loads(case_file.read_text(encoding="utf-8"))
        rows.append(_row("curated_base", case, state, True, "included from previous manually curated training-ready set"))

    supp_cases = args.supplement_dir / "cases_v2"
    supp_states = args.supplement_dir / "states_v2"
    selected = []
    for pmid, decision in SUPPLEMENT_DECISIONS.items():
        case_file = supp_cases / f"PMID_{pmid}.json"
        state_file = supp_states / f"PMID_{pmid}.state.json"
        case = json.loads(case_file.read_text(encoding="utf-8"))
        state = json.loads(state_file.read_text(encoding="utf-8"))
        state["trajectory_state"] = decision["label"]
        state["confidence"] = decision["confidence"]
        state["state_engine"] = "manual_final_sle_50_curation_v1"
        state["model_version"] = "manual_final_sle_50_curation_v1"
        state["review_priority"] = "standard" if decision["confidence"] == "high" else "moderate"
        state["evidence"] = list(state.get("evidence", []))[:16] + [{
            "type": "manual_final_selection",
            "finding": f"selected as final replacement case: {decision['label']}",
            "clinical_meaning": decision["reason"],
            "value_summary": "include_for_final_50=true",
        }]
        out_case = final_cases / case_file.name
        out_state = final_states / state_file.name
        out_case.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        out_state.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rows.append(_row("supplement_selected", case, state, True, decision["reason"]))
        selected.append(pmid)

    excluded_rows = []
    for case_file in sorted(supp_cases.glob("PMID_*.json")):
        pmid = case_file.stem.replace("PMID_", "")
        if pmid in selected:
            continue
        case = json.loads(case_file.read_text(encoding="utf-8"))
        state_file = supp_states / f"{case_file.stem}.state.json"
        state = json.loads(state_file.read_text(encoding="utf-8"))
        reason = EXCLUDE_SUPPLEMENT_REASONS.get(pmid, "not selected for final 50")
        excluded_rows.append(_row("supplement_excluded", case, state, False, reason))

    manifest = {
        "dataset": "final_sle_pubmed_50",
        "out_dir": str(args.out_dir),
        "cases": str(final_cases),
        "states": str(final_states),
        "source_base": str(base_cases),
        "source_supplement": str(supp_cases),
        "summary": {
            "final_cases": len(list(final_cases.glob("PMID_*.json"))),
            "final_states": len(list(final_states.glob("PMID_*.state.json"))),
            "base_included": sum(1 for row in rows if row["source"] == "curated_base"),
            "supplement_selected": len(selected),
            "supplement_excluded": len(excluded_rows),
            "label_distribution": dict(Counter(row["trajectory_state"] for row in rows)),
            "confidence_distribution": dict(Counter(row["confidence"] for row in rows)),
            "selected_supplement_pmids": selected,
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "final_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_csv(args.out_dir / "final_review.csv", rows + excluded_rows)
    (args.out_dir / "final_summary.md").write_text(_summary_md(manifest, rows, excluded_rows), encoding="utf-8")

    if args.clean:
        _clean_intermediate(args.supplement_dir, keep={"raw_texts", "cases_v2", "states_v2"})

    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2))
    return 0


def _row(source: str, case: dict[str, Any], state: dict[str, Any], include: bool, reason: str) -> dict[str, Any]:
    return {
        "source": source,
        "include_final_50": include,
        "pmid": case.get("_source", {}).get("pmid", ""),
        "patient_id": case.get("patient_id", ""),
        "title": case.get("_source", {}).get("title", ""),
        "source_tier": case.get("_source", {}).get("full_text_tier", ""),
        "trajectory_state": state.get("trajectory_state", ""),
        "confidence": state.get("confidence", ""),
        "reason": reason,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _summary_md(manifest: dict[str, Any], rows: list[dict[str, Any]], excluded_rows: list[dict[str, Any]]) -> str:
    summary = manifest["summary"]
    lines = [
        "# Final SLE PubMed 50 Summary",
        "",
        f"- Final cases: {summary['final_cases']}",
        f"- Final states: {summary['final_states']}",
        f"- Base curated cases included: {summary['base_included']}",
        f"- Supplement cases selected: {summary['supplement_selected']}",
        f"- Supplement cases excluded/not selected: {summary['supplement_excluded']}",
        "",
        "## Label Distribution",
        "",
        _counter_block(summary["label_distribution"]),
        "",
        "## Confidence Distribution",
        "",
        _counter_block(summary["confidence_distribution"]),
        "",
        "## Selected Supplement Cases",
        "",
    ]
    for row in rows:
        if row["source"] == "supplement_selected":
            lines.append(f"- {row['pmid']}: `{row['trajectory_state']}` ({row['confidence']}) -- {row['title']}")
    lines.extend(["", "## Excluded Supplement Cases", ""])
    for row in excluded_rows:
        lines.append(f"- {row['pmid']}: {row['title']} -- {row['reason']}")
    lines.append("")
    return "\n".join(lines)


def _counter_block(values: dict[str, int]) -> str:
    return "\n".join(f"- `{key}`: {value}" for key, value in sorted(values.items(), key=lambda item: (-item[1], item[0])))


def _clean_intermediate(root: Path, keep: set[str]) -> None:
    if not root.exists():
        return
    for child in root.iterdir():
        if child.name in keep:
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
