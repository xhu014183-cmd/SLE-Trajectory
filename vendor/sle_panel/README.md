# SLE Vendor Snapshot

This folder is a minimal source snapshot from the current SLE implementation with the SLE trajectory hook applied.

It is included to document and test the integration point for the trajectory engine. The main development target of this repo is still:

```text
src/sle_state_engine.py
schemas/trajectory_state.schema.json
prompts/sle_report_generation.prompt.md
```

Snapshot contents:

- `src/llm_service/core/panels/sle.py`: current SLE panel extraction/rendering logic
- `src/llm_service/core/sle/scorecard.py`: EULAR/ACR-style scoring helper
- `src/llm_service/core/sle/guardrails.py`: SLE report safety rules
- `src/llm_service/core/sle/classification.yaml`: SLE classification metadata
- `profiles/sle/profile.yaml`: SLE profile and decision tables
- `src/llm_service/core/rule_engine/`: rule-engine dependencies needed by the panel/profile path

Do not implement trajectory rules directly inside this snapshot. If trajectory behavior changes, update the standalone engine or adapter first, then keep the panel hook as a thin integration layer.
