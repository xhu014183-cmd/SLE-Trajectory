# Integration Plan: SLE Trajectory Into A Host Report Framework

## Goal

Add an SLE trajectory/state reasoning layer to host framework without changing the existing panel contract too early.

The trajectory layer should answer:

- Is the SLE course quiet, serologically active, flaring, renal-dominant, severe-organ-threatening, or infection-overlap?
- Which evidence supports that state?
- What should the report say, and what must it avoid saying?

## Current SLE Flow

The current SLE panel is roughly:

```text
SlePanel.extract_facts()
  -> deterministic lab/clinical extraction
  -> score_sle()
  -> profiles/sle/profile.yaml decision tables
  -> render_anchor()
  -> LLM report
  -> guardrails
```

The existing flow is good for classification-style SLE interpretation. The new trajectory layer should sit between fact extraction and anchor rendering.

## Implemented Hook

```python
facts = panel.extract_facts(firewall_ctx, report_part1)
trajectory = facts.extracted["T_trajectory"]
anchor = panel.render_anchor(facts)
```

`SlePanel.extract_facts()` now calls `evaluate_from_host_facts()` through a safe hook. If trajectory evaluation fails, the original SLE panel still runs. `render_anchor()` consumes `T_trajectory` as a structured state block instead of asking the LLM to infer trajectory directly.

## Minimum Data Contract

The trajectory engine needs longitudinal evidence when available:

- anti-dsDNA values with dates
- C3/C4 values with dates
- UPCR or 24h urine protein values with dates
- creatinine/eGFR values with dates
- urine sediment status
- fever, CRP, PCT, culture, pyuria, localizing infection evidence
- biopsy-proven lupus nephritis history when known
- active rash, arthritis, serositis, neuro, pulmonary hemorrhage, hematologic signals

If the host input only has a single report snapshot, the engine should return lower confidence and explicitly mark missing trend evidence.

## Output Contract

The engine returns `SLETrajectoryState`, defined in `schemas/trajectory_state.schema.json`.

Important fields:

- `trajectory_state`: controlled state label
- `confidence`: low/moderate/high
- `evidence`: auditable supporting facts
- `infection_overlap`: unlikely/possible/likely/unknown
- `differential`: ranked possibilities
- `next_gate`: next evidence gates
- `missing_evidence`: trend/data gaps that should lower confidence
- `do_not_say`: report safety constraints

## Near-Term Development Steps

1. Keep this repo standalone and keep the deterministic engine testable.
2. Add more examples for:
   - serologic activity without organ flare
   - non-renal flare
   - renal flare suspected
   - infection mimic/overlap
   - severe organ-threatening signal
3. Expand adapter coverage for real host JSON input variants.
4. Validate public-data cohort definitions after MIMIC-IV / All of Us access is available.
5. Only after the contract is stable, consider a supervised ML layer that outputs calibrated risks into the same schema.

## Why This Split Matters

The prediction model should judge state. The LLM should make the output readable.

This keeps the system auditable:

```text
wrong extraction -> fix extractor
wrong state -> fix rule/model layer
wrong wording -> fix prompt/guardrails
```
