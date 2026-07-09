# Public Data ML Pipeline

This repo does not include real patient data. The first ML-oriented implementation is a public-data-ready pipeline that can run on de-identified longitudinal lab events after the user obtains access through a source such as PhysioNet MIMIC-IV or All of Us Researcher Workbench.

## What It Does

The pipeline in `src/sle_public_data_pipeline.py`:

- reads longitudinal lab event rows
- reads patient/index-date label rows
- builds patient-level train/val/test splits using a stable hash of `patient_id`
- constructs latest-value, relative-change, and missingness features
- calls the deterministic trajectory engine as a weak baseline
- reports AUROC, AUPRC, and Brier score when labels are available

It does not train or claim a validated clinical model. It prepares the feature contract and a weak reference baseline.

For public source acquisition and adapters, see `docs/data_sources.md`.

## Expected Inputs

Lab events CSV should include:

```text
patient_id,date,lab_name,value,unit
```

Label CSV should include:

```text
patient_id,index_date,target_renal_flare_90d,target_infection_overlap_90d,target_severe_organ_90d
```

Optional label columns:

```text
age,sex,race,known_lupus_nephritis,fever,culture_positive,pyuria,localizing_infection,active_urine_sediment
```

If `age` is present, the pipeline writes `age_group`:

```text
age < 18  -> pediatric
age >= 18 -> adult
missing   -> unknown
```

Keep pediatric and adult SLE rows separated in subgroup metrics. A pediatric flare model should not be described as an adult SLE model unless it has been externally validated on adult SLE data.

## Demo

```powershell
python -m src.sle_public_data_pipeline `
  --events .\examples\public_data_demo\lab_events.csv `
  --labels .\examples\public_data_demo\labels.csv `
  --out .\build\public_data_features.csv `
  --metrics-out .\build\public_data_metrics.json
```

The demo rows are synthetic and contain no PHI.

## Synthetic Longitudinal Data

For a fuller trajectory demo:

```powershell
python -m src.sle_synthetic_simulator `
  --patients 50 `
  --visits 6 `
  --age-mode adult `
  --out-dir .\build\synthetic_sle

python -m src.sle_public_data_pipeline `
  --events .\build\synthetic_sle\lab_events.csv `
  --labels .\build\synthetic_sle\labels.csv `
  --out .\build\synthetic_sle\features.csv `
  --metrics-out .\build\synthetic_sle\metrics.json
```

## Later Model Layer

After enough labeled rows exist, a supervised model can consume the generated feature CSV. The first model should be a transparent baseline such as logistic regression or XGBoost. The model output must still be converted back into the same `SLETrajectoryState` schema rather than directly producing prose.

Baseline training entry points are documented in `docs/training.md`.
