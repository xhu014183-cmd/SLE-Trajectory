# SLE Trajectory Reasoning

This repository is a standalone research and engineering prototype for applying
the sepsis-style deterioration trajectory idea to systemic lupus erythematosus
(SLE) report reasoning.

The central idea is simple: do not ask an LLM to "reason medically" from raw
case text by itself. First convert the case into structured facts, estimate a
bounded disease trajectory state, combine that state with deterministic
decision-table outputs, and only then ask the LLM to render a readable report.

## Why This Project?

Pure LLM solutions can produce fluent text, but they are difficult to audit when
the important signal is a numeric trend: rising proteinuria, falling complement,
new creatinine change, infection overlap, or organ-threatening involvement.
Traditional rule tables are auditable, but they often behave like snapshots and
can miss the meaning of a time series.

This project explores a middle path:

| Design choice | What it means |
|---|---|
| Deterministic backbone | Stable rules produce the base trajectory state and safety gates. |
| Explainable inference | Evidence, missing evidence, contradictions, and next evidence gates are serialized. |
| Auditable outputs | Every end-to-end run writes intermediate files before the final report. |
| Bounded generation | The LLM receives a structured anchor and must not invent clinical facts. |
| Modular ML overlays | Small models add probabilities or review signals without replacing the rule backbone. |
| Population boundaries | Pediatric, adult, and unknown-age data paths are kept separate where possible. |

## One-Minute Architecture

![SLE trajectory reasoning architecture](docs/assets/architecture.png)

```mermaid
flowchart TD
    A[Host JSON] --> B[Fact Extraction]
    B --> C[Rule Trajectory Engine]
    C --> D1[ML Overlay]
    C --> D2[Decision Table]
    D1 --> E[Structured Anchor]
    D2 --> E
    E --> F[LLM Renderer]
    F --> G[Safety Guardrails]
    G --> H[Final Report]
```

The model layer does not write prose. It produces a controlled intermediate
state. The LLM layer only renders that state into a readable medical report and
must not create new clinical facts.

## Pipeline View

```mermaid
flowchart LR
    A[01 raw host input] --> B[02 extracted facts]
    B --> C[03 trajectory case]
    C --> D[04 small model output]
    C --> E[05 decision table output]
    D --> F[06 report framework]
    E --> F
    F --> G[07 structured anchor]
    G --> H[08 LLM prompt]
    H --> I[10 final report]
    I --> J[11 safety check]
```

The demo pipeline is intentionally file-based. It lets reviewers inspect the
exact input, extracted facts, model output, decision-table output, prompt, final
report, and post-generation safety checks.

## What Runs Today

The current system demonstrates:

- structured SLE fact extraction from host-style JSON
- deterministic longitudinal trajectory reasoning
- fact-gated model routing from available evidence
- small ML overlays serialized into `T_trajectory`
- decision-table cooperation for structured report suggestions
- auditable LLM prompt construction
- final report safety sanitization

This is not a clinically validated diagnostic or prediction product. Current
models are engineering baselines built from public, weak, synthetic, or
semi-curated data sources. Do not use the outputs as medical advice, treatment
guidance, or validated clinical prediction.

## Current Model Layer

| Layer | Model family | Input | Output | Current status |
|---|---|---|---|---|
| Rule trajectory engine | Deterministic rules | Extracted SLE facts and lab trends | Base `trajectory_state`, evidence, missing evidence, next gates | Implemented |
| Structured trajectory overlay | Logistic Regression, XGBoost | Structured fact features from PubMed case reports | Predicted trajectory state and probabilities | Implemented as weak-label engineering baseline |
| Binary risk overlays | Logistic Regression | Structured fact features | Infection-overlap and severe-organ-threat probabilities | Implemented as weak-label engineering baseline |
| Synthetic transition models | Logistic Regression | Simulated longitudinal lab/event features | 90-day renal, infection, and severe transition probabilities | Implemented for pipeline demonstration |
| Pediatric flare reference | Logistic Regression with gene-expression feature selection | GSE65391 pediatric/pediatric-onset SLE expression matrix | 90-day general flare probability | Implemented; not adult renal trajectory |
| Future plug-ins | Random Forest, LightGBM | Same structured feature contract | Alternative calibrated risk overlays | Planned, not trained in the current public repo |

All model outputs must be converted back into the same trajectory schema before
the report layer sees them.

## Benchmark Snapshot

These numbers are engineering smoke tests and weak-label baselines, not clinical
validation.

| Evaluation | Data | Model | Metric | Current result | Caveat |
|---|---|---|---|---|---|
| Unit/integration tests | Repo examples and synthetic fixtures | Rule engine, adapters, guardrails | Test suite | 38 tests passed | Verifies code behavior, not clinical validity |
| PubMed external trajectory test | 300 weak/semi-curated train cases, 50 held-out PubMed cases | XGBoost structured trajectory classifier | Accuracy / weighted F1 | 0.80 / 0.801 | Case reports are biased toward unusual or severe presentations |
| PubMed external trajectory test | Same split | Logistic Regression structured trajectory classifier | Accuracy / weighted F1 | 0.70 / 0.709 | Weak labels and small held-out set |
| Synthetic renal transition | 720 simulated longitudinal rows | Logistic Regression transition model | AUROC / AUPRC / Brier | 0.677 / 0.300 / 0.248 | Demonstrates transition plumbing only |
| Synthetic infection transition | 720 simulated longitudinal rows | Logistic Regression transition model | AUROC / AUPRC / Brier | 0.515 / 0.159 / 0.240 | Synthetic infection signal is intentionally weak |
| Synthetic severe transition | 720 simulated longitudinal rows | Logistic Regression transition model | AUROC / AUPRC / Brier | 0.757 / 0.109 / 0.219 | Rare positive class |
| GSE65391 pediatric pre-flare | 440 pediatric/pediatric-onset SLE expression samples | Logistic Regression + top gene features | AUROC / AUPRC / Brier | 0.556 / 0.179 / 0.267 | Pediatric general flare reference, not adult renal trajectory |

## What This Project Is Not

This repository is not a medical device, not a diagnostic tool, and not a
clinically validated prediction model. It does not provide medical advice,
patient-specific treatment recommendations, medication dosing, or final clinical
diagnoses.

The intended use is research and engineering exploration: testing how structured
SLE facts, longitudinal laboratory trends, small model overlays, decision-table
outputs, and bounded LLM report rendering can work together in an auditable
pipeline.

## Repository Layout

```text
sle-trajectory-reasoning/
|-- configs/                 # trajectory rule thresholds and state definitions
|-- docs/                    # design notes, data sources, training commands
|-- examples/                # small synthetic/demo inputs
|-- prompts/                 # LLM report rendering prompt
|-- schemas/                 # JSON contracts
|-- scripts/                 # training, e2e, RAG, and PubMed helper scripts
|-- apps/                    # optional visual demos
|-- src/                     # trajectory engine, adapters, ML inference
|-- tests/                   # unit and integration tests
`-- vendor/sle_panel/        # minimal SLE panel snapshot used by this prototype
```

Ignored local directories include `build/`, `.venv/`, `models/`, `data/raw/`,
`data/external/`, and generated FAISS indexes. Do not commit PHI, private
datasets, large model files, API keys, or licensed guideline full text unless
redistribution is explicitly permitted.

## Current Runtime

The implemented flow is:

```text
SlePanel.extract_facts()
  -> evaluate_from_host_facts()
  -> evaluate_case()
  -> apply model overlays
  -> render_anchor()
  -> LLM report generation
  -> final report sanitizer
```

The main trajectory states are:

```text
insufficient_evidence
treatment_response_or_remission
remission_or_low_activity
serologic_activity
non_renal_flare_likely
renal_flare_suspected
severe_organ_threatening_flare
infection_mimic_or_overlap
```

The first version uses deterministic rules as the stable backbone. Small ML
models are overlays: they add probabilities, drivers, and review signals, but
they do not replace the deterministic state in the final report.

## Quick Start

Create or activate a Python environment, then install the core requirements:

```powershell
pip install -r requirements.txt
```

Run the deterministic example:

```powershell
python .\src\sle_state_engine.py .\examples\renal_flare_case.input.json
```

Run the auditable end-to-end demo without calling an LLM:

```powershell
python .\scripts\run_sle_e2e_demo.py --no-llm
```

The demo writes:

```text
build/e2e/sle_renal_demo/
|-- 01_input_host_raw.json
|-- 02_extracted_facts.json
|-- 03_adapter_case.json
|-- 04_small_model_output.json
|-- 05_decision_table_output.json
|-- 06_framework.json
|-- 07_anchor.md
|-- 08_llm_prompt.md
|-- 09_llm_call_status.json
|-- 10_final_report.md
`-- 11_final_report_safety_check.json
```

This is the easiest way to inspect what the system receives, what the small
models output, what the decision tables output, what prompt is sent to the LLM,
and what final report is produced.

## Visual Demo

The optional Streamlit demo shows the same pipeline in a browser. It is useful
for walking through one case at a time: raw JSON, extracted facts, trajectory,
ML overlay, decision-table output, LLM prompt, and final report.

```powershell
pip install -r requirements.txt
pip install -r requirements-demo.txt
streamlit run .\apps\streamlit_demo.py
```

By default, the demo does not call a live LLM. To enable LLM rendering, set
`LLM_BASE_URL`, `LLM_MODEL_NAME`, and `LLM_API_KEY`, then check "Call configured
LLM" in the sidebar.

## Example E2E Output

A typical renal-flare demo case produces an auditable trajectory summary like:

```text
trajectory_state: renal_flare_suspected
model_selected: ['structured_trajectory', 'synthetic_renal_flare', 'synthetic_transition_renal']
renal_flare_probability: 0.5644668083594029
llm_status: disabled
```

The corresponding model layer writes the same conclusion into `T_trajectory`
with supporting evidence, missing evidence, risk probabilities, model routing,
and next evidence gates. The final report is generated from the structured
anchor, not from raw model probabilities alone.

## LLM Configuration

LLM calls use an OpenAI-compatible API. No endpoint or key is hardcoded.

```powershell
$env:LLM_BASE_URL = "http://localhost:8000/v1"
$env:LLM_MODEL_NAME = "local-model"
$env:LLM_API_KEY = "EMPTY"
python .\scripts\run_sle_e2e_demo.py
```

For offline rule-engine helper tooling, use:

```powershell
$env:SLE_LLM_GATEWAY_BASE_URL = "http://localhost:8000/v1"
$env:SLE_LLM_GATEWAY_API_KEY = "EMPTY"
```

## Data And Model Artifacts

This repository intentionally does not commit raw public datasets, private data,
large model artifacts, downloaded embedding models, RAG indexes, or guideline
markdown files whose redistribution rights are unclear.

Local-only paths are ignored by Git:

```text
build/
data/external/
data/raw/
data/rag/sle_guidelines/
data/rag/faiss_index*/
models/
.venv/
```

Small synthetic examples and tiny demo CSVs are committed so the pipeline can be
tested without access to private or credentialed datasets. Real training
artifacts can be regenerated locally using the scripts under `scripts/`.

## ML Training

Optional ML dependencies:

```powershell
pip install -r requirements-ml.txt
```

The current training plan separates three purposes:

- PubMed case reports: weak-label state recognition and binary risk overlays.
- Synthetic longitudinal simulator: explicit state-transition plumbing.
- Public omics or Kaggle-style data: field mapping, pediatric/adult boundary
  checks, and baseline demonstrations.

These models should be presented as engineering baselines only. PubMed case
reports are biased toward unusual and severe cases, and synthetic models are not
clinical evidence.

See:

- `docs/data_sources.md`
- `docs/training.md`
- `docs/ml_public_data_pipeline.md`

## Tests

Use the project virtual environment if one exists:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

or:

```powershell
python -m unittest discover -s tests -v
```

## Safety Boundaries

The report layer must not:

- state a final diagnosis from model output alone
- claim infection has been excluded from limited evidence
- recommend medication doses, treatment starts, or treatment adjustments
- invent dates, values, biopsy results, cultures, or imaging findings
- present PubMed or synthetic model probabilities as clinically validated

The intended pattern is:

```text
rules and small models judge structured state;
decision tables provide structured suggestions;
LLM explains the structured output in bounded prose.
```
