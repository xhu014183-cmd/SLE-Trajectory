# Design: SLE Trajectory Reasoning For a host report framework

## Core Idea

Sepsis trajectory prediction is useful because it does not merely ask whether a patient has sepsis. It asks whether the patient is recovering, stable, or clinically deteriorating.

For SLE, the analogous question is:

> Is the patient clinically quiet, serologically active, flaring, developing renal involvement, or showing infection overlap?

This prototype treats SLE reporting as a clinical state machine.

## State Machine

```text
remission_or_low_activity
  -> serologic_activity
  -> non_renal_flare_likely
  -> renal_flare_suspected
  -> severe_organ_threatening_flare

any state
  -> infection_mimic_or_overlap
```

The states are not final diagnoses. They are structured interpretations of the available evidence.

## Mapping From Sepsis To SLE

| Sepsis trajectory signal | SLE trajectory signal |
|---|---|
| SOFA trend | SLEDAI/BILAG trend, organ involvement |
| Lactate clearance | anti-dsDNA, complement, proteinuria response |
| MAP/HRV/RR instability | renal function, urine sediment, hematologic instability |
| Vasopressor escalation | steroid pulse, immunosuppressant escalation, admission |
| Clinical deterioration | renal flare, severe flare, infection overlap |

## Evidence Classes

The state engine separates evidence into three classes.

### Deterministic Evidence

These are strong anchors:

- biopsy-proven lupus nephritis
- documented SLE diagnosis
- physician-assigned flare status
- confirmed infection culture

### Trend Evidence

These drive state transitions:

- anti-dsDNA rising
- C3/C4 decreasing
- UPCR or 24h urine protein rising
- creatinine rising or eGFR falling
- platelet or hemoglobin worsening

### Safety Evidence

These prevent overconfident output:

- fever
- high CRP/PCT
- pyuria
- positive cultures
- immunosuppression exposure

## Why Not Let The LLM Decide Directly?

The LLM should not be the primary judge of state. It is too hard to test, and the same patient values may produce subtly different conclusions across runs.

The preferred architecture is:

```text
Evidence extraction
  -> State engine
  -> Structured state JSON
  -> LLM report rendering
```

This makes the reasoning auditable. If a report is wrong, we can identify whether the failure came from extraction, state assignment, or prose generation.

## Host Report Mapping

| State JSON field | Report section |
|---|---|
| `trajectory_state` | 病程总结与趋势分析 |
| `evidence` | 病程总结与趋势分析 / 可能性最高的诊断 |
| `differential` | 可能性最高的诊断 |
| `infection_overlap` | 风险预警 / 鉴别诊断 |
| `next_gate` | 建议进一步检查 |
| `do_not_say` | output safety guard |

## MVP Scope

The first disease path should be:

```text
SLE renal flare / lupus nephritis deterioration
```

Reason:

- it is closest to sepsis deterioration logic
- it has longitudinal laboratory evidence
- it has clinically meaningful next gates
- it is easier to evaluate than all-organ SLE flare

## Later ML Layer

The rule engine can later be replaced by a model that predicts:

```text
P(renal_flare within 3 months)
P(infection_overlap)
P(severe_organ_threatening_flare)
```

The model should still output through the same schema.
