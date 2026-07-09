# Baseline Training

This repo has three baseline training paths. They are intentionally separated because the downloaded public datasets do not answer the same clinical question.

## Environment

Use a clean virtual environment before training. The project runtime itself uses mostly stdlib, but training needs compiled ML packages.

```powershell
cd "<repo-root>"

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-ml.txt
```

The global Python on this machine has a NumPy/SciPy binary mismatch, so run training inside `.venv`.

## What Each Dataset Can Train

| Dataset | Population handling | Training task | Trajectory status |
|---|---|---|---|
| GSE65391 reference project | Pediatric SLE | 90-day general flare probability | Useful flare reference, not adult renal trajectory |
| Kaggle SLE Severity | Unknown age group | Single-visit severity classifier | Static baseline only |
| Kaggle Autoimmune | Mixed, age column available | SLE vs non-SLE classifier | Field-mapping/classification only |
| Synthetic longitudinal simulator | Configurable age mode | Renal flare trajectory demo | Engineering demo, not clinical evidence |

## Train Kaggle SLE Severity

This learns a static severity classifier from the Kaggle SLE severity table.

```powershell
python -m src.sle_train_baselines severity `
  --input .\data\external\kaggle_sle_severity\SLE_severity_dataset.csv `
  --out-dir .\build\training\kaggle_sle_severity
```

Outputs:

```text
build/training/kaggle_sle_severity/
  severity_logreg.pkl
  severity_logreg.metrics.json
  severity_logreg.predictions.csv
```

Important limitation: this dataset has no age field and no longitudinal follow-up. The output is marked `source_age_group = unknown`.

## Train Kaggle Autoimmune Classifier

This trains a static SLE-vs-non-SLE classifier. It is useful for testing field mappings, not for SLE flare trajectory.

```powershell
python -m src.sle_train_baselines autoimmune `
  --input .\data\external\kaggle_autoimmune\Autoimmune_Disorder_10k_with_All_Disorders.csv `
  --out-dir .\build\training\kaggle_autoimmune
```

The predictions include `age_group`, and metrics include pediatric/adult subgroup metrics when the test split has both positive and negative examples in a subgroup.

## Train Synthetic Renal Flare Trajectory Baseline

Generate synthetic longitudinal rows first:

```powershell
python -m src.sle_synthetic_simulator `
  --patients 100 `
  --visits 6 `
  --age-mode adult `
  --out-dir .\build\synthetic_sle

python -m src.sle_public_data_pipeline `
  --events .\build\synthetic_sle\lab_events.csv `
  --labels .\build\synthetic_sle\labels.csv `
  --out .\build\synthetic_sle\features.csv `
  --metrics-out .\build\synthetic_sle\weak_metrics.json
```

Then train the baseline:

```powershell
python -m src.sle_train_baselines synthetic-renal `
  --features .\build\synthetic_sle\features.csv `
  --out-dir .\build\training\synthetic_renal
```

This output is the closest to the host report trajectory target because it writes model predictions back into `T_trajectory_json` with renal flare probabilities. It is still synthetic and should only be used to show pipeline behavior.

## GSE65391 Pediatric Flare Reference

GSE65391 is treated as pediatric SLE. Do not present it as an adult SLE model.

The original reference project downloads `GSE65391_family.soft.gz`, which is about 254 MB and can be slow over GEO FTP. This repo also supports the official GEO series matrix route, which is smaller and was used for the local quick baseline:

```powershell
curl.exe -L --fail --retry 5 --retry-delay 5 `
  -o .\build\gse65391\cache\GSE65391_series_matrix.txt.gz `
  https://ftp.ncbi.nlm.nih.gov/geo/series/GSE65nnn/GSE65391/matrix/GSE65391_series_matrix.txt.gz

python -m src.sle_gse65391_series_matrix `
  --matrix .\build\gse65391\cache\GSE65391_series_matrix.txt.gz `
  --out .\build\gse65391_series
```

Expected preprocessing summary:

```text
n_total_samples = 996
n_sle_samples_raw = 924
n_subjects_sle_raw = 158
n_final = 440
n_subjects_final = 104
preflare_true = 73
preflare_false = 367
preflare_prevalence = 0.1659
```

Train the fast GSE65391 pediatric pre-flare baseline:

```powershell
python -m src.sle_train_baselines gse65391 `
  --input .\build\gse65391_series\lupus_final_df.pkl `
  --out-dir .\build\training\gse65391
```

Local quick-baseline result:

```text
model = logistic regression + variance filter + ANOVA top-300 gene features
n_rows = 440
n_train = 330
n_eval = 110
positives_eval = 18
AUROC = 0.556
AUPRC = 0.179
Brier = 0.267
```

Interpretation: this is a modest pediatric/pediatric-onset SLE general flare signal. It is not renal-flare-specific and not adult-validated.

The training output already includes `T_trajectory_json`. To create a thin host report trajectory table from any CSV with a flare probability column:

```powershell
python -m src.sle_gse65391_adapter `
  --predictions .\build\training\gse65391\gse65391_preflare_logreg.predictions.csv `
  --out .\build\gse65391_t_trajectory_from_model.csv
```

The adapter writes:

```text
source_age_group = pediatric
T_trajectory.source_population.age_group = pediatric
```

The resulting state means general near-term pediatric SLE flare risk, not adult renal flare prediction.

## Interpretation Rule

Use the trained models this way:

```text
model probability/class
  -> T_trajectory JSON
  -> host report renderer
  -> LLM readable report
```

The model does not write the final medical prose. It only returns a structured state. The report layer must preserve the population boundary, especially pediatric vs adult.
