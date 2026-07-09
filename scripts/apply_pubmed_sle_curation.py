from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any


DECISIONS: dict[str, dict[str, Any]] = {
    "38569663": {
        "label": "renal_flare_suspected",
        "confidence": "high",
        "include": True,
        "reason": "Biopsy-supported active lupus nephritis with proteinuria, hematuria, low complement, anti-dsDNA positivity; infection appears as overlap/follow-up risk rather than primary trajectory.",
    },
    "38607424": {
        "label": "insufficient_evidence",
        "confidence": "low",
        "include": False,
        "reason": "Not a single patient case; text uses hypothetical clinical scenarios and guideline/practice discussion.",
    },
    "38941968": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "SLE lupus mesenteric vasculitis with life-threatening gastrointestinal bleeding and multisystem involvement; renal involvement minimal.",
    },
    "39443137": {
        "label": "infection_mimic_or_overlap",
        "confidence": "moderate",
        "include": True,
        "reason": "COVID-19/infectious peritonitis was suspected in a lupus nephritis patient on peritoneal dialysis; lupus peritonitis and infection overlap are central.",
    },
    "39513356": {
        "label": "renal_flare_suspected",
        "confidence": "high",
        "include": True,
        "reason": "Late-onset SLE with lupus nephritis case; renal disease is the dominant trajectory.",
    },
    "39779507": {
        "label": "insufficient_evidence",
        "confidence": "low",
        "include": False,
        "reason": "Case is severe refractory IgA nephropathy treated with belimumab; SLE/LN appears in background, not as patient-level diagnosis.",
    },
    "39792859": {
        "label": "infection_mimic_or_overlap",
        "confidence": "moderate",
        "include": True,
        "reason": "Collapsing glomerulopathy in SLE with parvovirus B19 and APOL1 high-risk variant; biopsy lacked typical LN features, so infection/viral overlap dominates.",
    },
    "39797656": {
        "label": "insufficient_evidence",
        "confidence": "low",
        "include": False,
        "reason": "IgG4-related kidney disease with positive lupus serologies; SLE/LN trajectory is ambiguous and not suitable as gold SLE flare label.",
    },
    "39871639": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "Multiorgan SLE with class IV lupus nephritis, pancytopenia, renal dysfunction and temporary hemodialysis.",
    },
    "39889727": {
        "label": "infection_mimic_or_overlap",
        "confidence": "high",
        "include": True,
        "reason": "Invasive Listeria meningitis presenting in immune dysregulation with later lupus nephritis; infection is the primary mimic/overlap trajectory.",
    },
    "39916477": {
        "label": "renal_flare_suspected",
        "confidence": "high",
        "include": True,
        "reason": "Refractory lupus nephritis with nephrotic syndrome, hematuria and declining renal function; treatment response is follow-up.",
    },
    "39918729": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "Posterior reversible encephalopathy syndrome with hypertensive emergency, renal insufficiency and class IV lupus nephritis.",
    },
    "39993749": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "Severe lupus nephritis with neuropsychiatric SLE and pleuritis; active renal dysfunction and heavy proteinuria present.",
    },
    "40090718": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "New-onset Evans syndrome plus SLE with class IV lupus nephritis; severe hematologic and renal involvement.",
    },
    "40119328": {
        "label": "severe_organ_threatening_flare",
        "confidence": "moderate",
        "include": True,
        "reason": "Bilateral retinal vasculitis as first SLE manifestation with subsequent class III lupus nephritis and nephrotic proteinuria.",
    },
    "40155578": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "Lupus nephritis presenting as severe AKI requiring hemodialysis, later withdrawn after treatment.",
    },
    "40186270": {
        "label": "insufficient_evidence",
        "confidence": "low",
        "include": False,
        "reason": "Patient diagnosis is lipoprotein glomerulopathy with IgA nephropathy; lupus nephritis appears as background complication text.",
    },
    "40294885": {
        "label": "renal_flare_suspected",
        "confidence": "high",
        "include": True,
        "reason": "New diagnosis of lupus nephritis in pregnancy with nephrotic proteinuria, hypocomplementemia, hematuria and later biopsy support.",
    },
    "40341080": {
        "label": "insufficient_evidence",
        "confidence": "low",
        "include": False,
        "reason": "Abstract-only text contains title/background but too little patient-level evidence for a reliable trajectory label.",
    },
    "40386960": {
        "label": "renal_flare_suspected",
        "confidence": "moderate",
        "include": True,
        "reason": "Childhood-onset lupus nephritis in activated PI3K-delta syndrome with proteinuria and renal treatment response.",
    },
    "40424494": {
        "label": "renal_flare_suspected",
        "confidence": "moderate",
        "include": True,
        "reason": "ADPKD patient with nephrotic-range proteinuria and biopsy-proven lupus nephritis; abstract-only but diagnosis is explicit.",
    },
    "40461984": {
        "label": "renal_flare_suspected",
        "confidence": "moderate",
        "include": True,
        "reason": "SLE with Jaccoud arthropathy and lupus nephritis diagnosis based on proteinuria, low complement and urine testing; biopsy refused.",
    },
    "40579014": {
        "label": "renal_flare_suspected",
        "confidence": "moderate",
        "include": True,
        "reason": "Seronegative lupus nephritis detected by renal biopsy with microscopic hematuria and mild proteinuria; not severe.",
    },
    "40652180": {
        "label": "renal_flare_suspected",
        "confidence": "high",
        "include": True,
        "reason": "Class V lupus nephritis with nephrotic syndrome, low complement and persistent proteinuria; immunodeficiency/infection risk is context.",
    },
    "40696661": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "SLE with recurrent posterior reversible encephalopathy syndrome; neuropsychiatric organ-threatening trajectory.",
    },
    "40745343": {
        "label": "non_renal_flare_likely",
        "confidence": "moderate",
        "include": True,
        "reason": "SLE presenting primarily with abdominal pain/enteritis; class II lupus nephritis present but renal involvement is not dominant.",
    },
    "40779216": {
        "label": "renal_flare_suspected",
        "confidence": "high",
        "include": True,
        "reason": "Refractory active biopsy-proven lupus nephritis with rising proteinuria, low complement and anti-dsDNA elevation; remission is follow-up.",
    },
    "40820719": {
        "label": "severe_organ_threatening_flare",
        "confidence": "moderate",
        "include": True,
        "reason": "SLE patient with isolated antiphospholipid nephropathy and rapid renal function decline; not proliferative LN but organ-threatening APS renal involvement.",
    },
    "40963504": {
        "label": "renal_flare_suspected",
        "confidence": "moderate",
        "include": True,
        "reason": "Predominant tubulointerstitial lupus nephritis with biopsy support and proteinuria.",
    },
    "41173493": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "Refractory lupus nephritis complicated by atypical HUS/macrophage activation syndrome and renal deterioration to dialysis.",
    },
    "41204247": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "Juvenile SLE with active disease, renal involvement and posterior reversible encephalopathy syndrome.",
    },
    "41217175": {
        "label": "renal_flare_suspected",
        "confidence": "moderate",
        "include": True,
        "reason": "Lupus podocytopathy as first renal manifestation with proteinuria and treatment response.",
    },
    "41266084": {
        "label": "renal_flare_suspected",
        "confidence": "high",
        "include": True,
        "reason": "Refractory lupus nephritis with severe lupus flare during washout and nephrotic-range proteinuria; renal trajectory dominates.",
    },
    "41275508": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "Idiopathic intracranial hypertension as initial SLE manifestation with lupus nephritis/proteinuria; neuro-ophthalmic organ threat.",
    },
    "41376138": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "Critically severe lupus flare with severe lupus nephritis, high SLEDAI, hypocomplementemia and high anti-dsDNA.",
    },
    "41477970": {
        "label": "treatment_response_or_remission",
        "confidence": "moderate",
        "include": True,
        "reason": "Pilot case study focuses on daratumumab response in refractory lupus nephritis with improved renal/immune profiles.",
    },
    "41482402": {
        "label": "renal_flare_suspected",
        "confidence": "high",
        "include": True,
        "reason": "Rhupus with persistent activity and biopsy-confirmed diffuse proliferative lupus nephritis; infection/AVN are complications.",
    },
    "41504863": {
        "label": "insufficient_evidence",
        "confidence": "low",
        "include": False,
        "reason": "Full-house nephropathy secondary to mantle cell lymphoma, resembling lupus nephritis; no clinical SLE diagnosis.",
    },
    "41528625": {
        "label": "insufficient_evidence",
        "confidence": "low",
        "include": False,
        "reason": "Chronic Campylobacter infection-related glomerulonephritis mimicking autoimmune disease, not a true SLE/LN flare case.",
    },
    "41572037": {
        "label": "renal_flare_suspected",
        "confidence": "moderate",
        "include": True,
        "reason": "Pediatric SLE with proteinuria and biopsy evaluation; systemic symptoms and proteinuria improved with induction therapy.",
    },
    "41573580": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "SLE-associated peripheral neuropathy with lupus nephritis history; neurologic involvement is the primary trajectory.",
    },
    "41813025": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "Class IV lupus nephritis presenting with cerebral venous sinus thrombosis and severe hypoalbuminemia.",
    },
    "41814534": {
        "label": "insufficient_evidence",
        "confidence": "low",
        "include": False,
        "reason": "SLE patient with IgA nephropathy mimicking lupus nephritis flare; biopsy confirms IgAN rather than active LN.",
    },
    "42021711": {
        "label": "renal_flare_suspected",
        "confidence": "moderate",
        "include": True,
        "reason": "Biopsy-supported lupus nephritis combined with fibrillary glomerulonephritis; abstract-only but patient-level renal evidence is explicit.",
    },
    "42071197": {
        "label": "insufficient_evidence",
        "confidence": "low",
        "include": False,
        "reason": "Hydroxychloroquine-induced renal phospholipidosis with no active sediment suggestive of lupus nephritis flare.",
    },
    "42117644": {
        "label": "infection_mimic_or_overlap",
        "confidence": "high",
        "include": True,
        "reason": "APS-associated Lemierre syndrome with extensive venous thrombosis/infection; infection-thrombosis mimic/overlap dominates.",
    },
    "42171925": {
        "label": "treatment_response_or_remission",
        "confidence": "moderate",
        "include": True,
        "reason": "Lupus nephritis case specifically focused on early remission with voclosporin-based protocol.",
    },
    "42246677": {
        "label": "treatment_response_or_remission",
        "confidence": "moderate",
        "include": True,
        "reason": "Post-kidney-transplant refractory lupus nephritis with durable serological remission; response/remission is the trajectory.",
    },
    "42344911": {
        "label": "severe_organ_threatening_flare",
        "confidence": "high",
        "include": True,
        "reason": "Neuropsychiatric SLE presenting as massive intracerebral hemorrhage with active lupus nephritis evidence.",
    },
    "42378614": {
        "label": "infection_mimic_or_overlap",
        "confidence": "high",
        "include": True,
        "reason": "Rare mycobacterial skin infection in SLE/LN on mycophenolate, initially treated as lupus flare.",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply manual curation decisions to PubMed SLE A/B outputs.")
    parser.add_argument("--ab-dir", type=Path, default=Path("build/ab_tests/pubmed_sle_n50_v1_vs_v2_20260708"))
    args = parser.parse_args()

    ab_dir = args.ab_dir
    b_cases = ab_dir / "b_v2_cases"
    b_states = ab_dir / "b_v2_states"
    curated_cases = ab_dir / "curated_cases"
    curated_states = ab_dir / "curated_states"
    training_cases = ab_dir / "training_ready_cases"
    training_states = ab_dir / "training_ready_states"

    for path in (curated_cases, curated_states, training_cases, training_states):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)

    rows: list[dict[str, Any]] = []
    for case_file in sorted(b_cases.glob("PMID_*.json")):
        patient_id = case_file.stem
        pmid = patient_id.replace("PMID_", "")
        decision = DECISIONS.get(pmid)
        if not decision:
            raise SystemExit(f"Missing curation decision for {pmid}")

        state_file = b_states / f"{patient_id}.state.json"
        case = json.loads(case_file.read_text(encoding="utf-8"))
        state = json.loads(state_file.read_text(encoding="utf-8"))

        original_label = state.get("trajectory_state", "")
        original_confidence = state.get("confidence", "")
        state["trajectory_state"] = decision["label"]
        state["confidence"] = decision["confidence"]
        state["state_engine"] = "manual_pubmed_sle_curation_v1"
        state["model_version"] = "manual_pubmed_sle_curation_v1"
        state["review_priority"] = "standard" if decision["include"] and decision["confidence"] == "high" else "moderate"
        if not decision["include"]:
            state["review_priority"] = "high"
            state["missing_evidence"] = _dedupe(list(state.get("missing_evidence", [])) + [
                "excluded from training-ready set by manual curation",
                decision["reason"],
            ])
        state["evidence"] = list(state.get("evidence", []))[:16] + [{
            "type": "manual_curation",
            "finding": f"corrected label: {decision['label']}",
            "clinical_meaning": decision["reason"],
            "value_summary": f"include_for_training={decision['include']}",
        }]

        curated_case_file = curated_cases / case_file.name
        curated_state_file = curated_states / state_file.name
        curated_case_file.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        curated_state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if decision["include"]:
            shutil.copy2(curated_case_file, training_cases / case_file.name)
            shutil.copy2(curated_state_file, training_states / state_file.name)

        rows.append({
            "pmid": pmid,
            "patient_id": patient_id,
            "title": case.get("_source", {}).get("title", ""),
            "source_tier": case.get("_source", {}).get("full_text_tier", ""),
            "original_v2_label": original_label,
            "original_v2_confidence": original_confidence,
            "curated_label": decision["label"],
            "curated_confidence": decision["confidence"],
            "changed_by_curation": original_label != decision["label"] or original_confidence != decision["confidence"],
            "include_for_training": decision["include"],
            "exclusion_or_curation_reason": decision["reason"],
            "curated_case_file": str(curated_case_file),
            "curated_state_file": str(curated_state_file),
        })

    _write_csv(ab_dir / "curated_review.csv", rows)
    manifest = {
        "curation": "manual_pubmed_sle_curation_v1",
        "input_cases": str(b_cases),
        "input_states": str(b_states),
        "curated_cases": str(curated_cases),
        "curated_states": str(curated_states),
        "training_ready_cases": str(training_cases),
        "training_ready_states": str(training_states),
        "summary": {
            "total": len(rows),
            "include_for_training": sum(1 for row in rows if row["include_for_training"]),
            "excluded": sum(1 for row in rows if not row["include_for_training"]),
            "changed_by_curation": sum(1 for row in rows if row["changed_by_curation"]),
            "curated_label_distribution": dict(Counter(row["curated_label"] for row in rows)),
            "training_label_distribution": dict(Counter(row["curated_label"] for row in rows if row["include_for_training"])),
            "excluded_pmids": [row["pmid"] for row in rows if not row["include_for_training"]],
        },
    }
    (ab_dir / "curation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ab_dir / "curated_summary.md").write_text(_summary_md(manifest, rows), encoding="utf-8")

    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2))
    return 0


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _summary_md(manifest: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    summary = manifest["summary"]
    lines = [
        "# PubMed SLE Manual Curation Summary",
        "",
        "## Outputs",
        "",
        f"- Curated cases: `{manifest['curated_cases']}`",
        f"- Curated states: `{manifest['curated_states']}`",
        f"- Training-ready cases: `{manifest['training_ready_cases']}`",
        f"- Training-ready states: `{manifest['training_ready_states']}`",
        f"- Review CSV: `curated_review.csv`",
        "",
        "## Headline Metrics",
        "",
        f"- Total reviewed: {summary['total']}",
        f"- Include for training/evaluation: {summary['include_for_training']}",
        f"- Excluded from training-ready set: {summary['excluded']}",
        f"- Labels/confidence changed by curation: {summary['changed_by_curation']}",
        "",
        "## Curated Label Distribution",
        "",
        _counter_block(summary["curated_label_distribution"]),
        "",
        "## Training-Ready Label Distribution",
        "",
        _counter_block(summary["training_label_distribution"]),
        "",
        "## Excluded PMID List",
        "",
    ]
    for row in rows:
        if not row["include_for_training"]:
            lines.append(f"- {row['pmid']}: {row['title']} -- {row['exclusion_or_curation_reason']}")
    lines.extend(["", "## Changed By Curation", ""])
    for row in rows:
        if row["changed_by_curation"]:
            lines.append(
                f"- {row['pmid']}: {row['original_v2_label']} ({row['original_v2_confidence']}) -> "
                f"{row['curated_label']} ({row['curated_confidence']})"
            )
    lines.append("")
    return "\n".join(lines)


def _counter_block(values: dict[str, int]) -> str:
    return "\n".join(f"- `{key}`: {value}" for key, value in sorted(values.items(), key=lambda item: (-item[1], item[0])))


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
