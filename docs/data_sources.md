# Data Sources

This project uses public or public-downloadable resources in three different roles. None of the downloaded raw datasets are committed to Git; they are written under `data/external/`, which is ignored.

## Source Matrix

| Source | Command key | Population | Role | Limitation |
|---|---|---|---|---|
| GSE65391 flare prediction GitHub project | `gse65391_flare_repo` | Pediatric SLE | Reference implementation for 90-day pediatric SLE flare prediction | Gene-expression focused; not direct adult EHR renal trajectory data |
| Kaggle SLE Severity Prediction | `kaggle_sle_severity` | Unknown | Single-visit SLE severity baseline | No patient IDs, age group, dates, follow-up, or flare outcome; license is Unknown |
| Kaggle Comprehensive Autoimmune Disorder Dataset | `kaggle_autoimmune` | Mixed, age column available | Autoimmune diagnosis and field-mapping test | Cross-sectional multi-disease data; not SLE trajectory |
| Synthetic simulator | local generator | Configurable: adult, pediatric, mixed, unknown | Full longitudinal demo for host report trajectory demos | Simulated only; not evidence of clinical model performance |

## Pediatric vs Adult Boundary

Do not merge pediatric and adult SLE claims unless the dataset supports that analysis. In this repo:

- GSE65391 is treated as a pediatric SLE flare source.
- GSE65391-derived probabilities are marked with `source_population.age_group = "pediatric"` in `T_trajectory`.
- Adult SLE deployment or reporting requires separate adult validation.
- Kaggle SLE Severity has no age field, so it is marked `unknown`, not adult.
- Kaggle Autoimmune has an `Age` field and adapters emit `age_group` as `pediatric` or `adult`.

## Download External Sources

```powershell
python -m src.sle_data_sources all
```

This downloads into:

```text
data/external/
```

That directory should stay out of GitHub. Commit only code, small synthetic examples, documentation, and aggregate metrics.

## GSE65391 Flare Output To T_trajectory

For local preprocessing, prefer the official GEO series matrix when the larger family SOFT download is slow:

```powershell
curl.exe -L --fail --retry 5 --retry-delay 5 `
  -o .\build\gse65391\cache\GSE65391_series_matrix.txt.gz `
  https://ftp.ncbi.nlm.nih.gov/geo/series/GSE65nnn/GSE65391/matrix/GSE65391_series_matrix.txt.gz

python -m src.sle_gse65391_series_matrix `
  --matrix .\build\gse65391\cache\GSE65391_series_matrix.txt.gz `
  --out .\build\gse65391_series
```

The GitHub reference project can produce or inspire flare-probability outputs. Once a CSV has one of these probability columns:

```text
flare_probability
predicted_flare_probability
probability
y_score
score
pred_prob
```

convert it to the host report trajectory contract:

```powershell
python -m src.sle_gse65391_adapter `
  --predictions .\examples\gse65391_prediction_demo.csv `
  --out .\build\gse65391_t_trajectory_demo.csv
```

The adapter maps:

```text
low probability    -> remission_or_low_activity
middle probability -> serologic_activity
high probability   -> non_renal_flare_likely
```

It explicitly marks that GSE65391 flare risk is not renal-flare-specific.
It also emits `source_age_group = pediatric` and stores the same information inside `T_trajectory.source_population`.

## Kaggle Static Baselines

SLE severity:

```powershell
python -m src.sle_kaggle_adapters severity `
  --input .\data\external\kaggle_sle_severity\SLE_severity_dataset.csv `
  --out .\build\kaggle_sle_severity_baseline.csv
```

Autoimmune field mapping:

```powershell
python -m src.sle_kaggle_adapters autoimmune `
  --input .\data\external\kaggle_autoimmune\Autoimmune_Disorder_10k_with_All_Disorders.csv `
  --out .\build\kaggle_autoimmune_mapping.csv
```

These are not longitudinal flare models. They are useful for baseline demos and field mapping.

## Synthetic Longitudinal Demo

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

Use this to demonstrate the full take-video trajectory concept while keeping the data provenance honest.
