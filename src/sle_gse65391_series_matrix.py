from __future__ import annotations

import argparse
import csv
import gzip
import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd


def build_from_series_matrix(
    matrix_path: Path,
    out_dir: Path,
    max_followup_days: int = 90,
    preflare_threshold: int = 4,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata_df = parse_sample_metadata(matrix_path)
    expr_matrix = parse_expression_matrix(matrix_path)
    full_df = metadata_df.join(expr_matrix, how="inner")

    lup_df = prepare_lupus_visits(full_df)
    joined_df = build_longitudinal_pairs(lup_df)
    lupus_final_df = filter_and_label_preflare(joined_df, max_followup_days, preflare_threshold)
    validate_final_df(lupus_final_df)

    save_df(full_df, out_dir / "full_df.pkl", out_dir / "full_df.parquet")
    save_df(lup_df, out_dir / "lup_df.pkl", out_dir / "lup_df.parquet")
    save_df(joined_df, out_dir / "joined_df.pkl", out_dir / "joined_df.parquet")
    save_df(
        lupus_final_df,
        out_dir / "lupus_final_df.pkl",
        out_dir / "lupus_final_df.parquet",
        out_dir / "lupus_final_df.csv.gz",
    )

    summary = summarize_pipeline(
        full_df=full_df,
        lup_df=lup_df,
        joined_df=joined_df,
        lupus_final_df=lupus_final_df,
        matrix_path=matrix_path,
        max_followup_days=max_followup_days,
        preflare_threshold=preflare_threshold,
    )
    (out_dir / "pipeline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_sample_metadata(matrix_path: Path) -> pd.DataFrame:
    sample_ids: list[str] = []
    rows: list[dict[str, Any]] = []
    with gzip.open(matrix_path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for parts in reader:
            if not parts:
                continue
            key = parts[0]
            if key == "!series_matrix_table_begin":
                break
            if not key.startswith("!Sample_"):
                continue
            values = parts[1:]
            if key == "!Sample_geo_accession":
                sample_ids = [clean_value(value) for value in values]
                rows = [{"gsm_id": sample_id} for sample_id in sample_ids]
                continue
            if not rows:
                continue
            if key == "!Sample_characteristics_ch1":
                for row, value in zip(rows, values):
                    characteristic = clean_value(value)
                    if ": " not in characteristic:
                        continue
                    field, parsed = characteristic.split(": ", 1)
                    set_metadata_value(row, field.strip(), parsed.strip())
            else:
                field = key.removeprefix("!Sample_").strip()
                for row, value in zip(rows, values):
                    set_metadata_value(row, field, clean_value(value))

    if not rows:
        raise ValueError(f"No sample metadata found in {matrix_path}")
    df = pd.DataFrame(rows).set_index("gsm_id")
    df.index = df.index.astype(str)
    return df


def parse_expression_matrix(matrix_path: Path) -> pd.DataFrame:
    with gzip.open(matrix_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
        expr = pd.read_csv(fh, sep="\t", comment="!", low_memory=False)

    if "ID_REF" not in expr.columns:
        raise ValueError("Series matrix expression table is missing ID_REF")
    expr = expr.set_index("ID_REF")
    expr.index = expr.index.astype(str)
    expr = expr.apply(pd.to_numeric, errors="coerce")
    transposed = expr.T
    transposed.index = transposed.index.astype(str)
    transposed.index.name = "gsm_id"
    return transposed


def prepare_lupus_visits(full_df: pd.DataFrame) -> pd.DataFrame:
    required = ["disease state", "subject", "days_since_diagnosis", "sledai"]
    missing = [column for column in required if column not in full_df.columns]
    if missing:
        raise ValueError(f"Series matrix is missing required columns: {missing}")

    disease_state = full_df["disease state"].astype(str).str.strip().str.upper()
    lup_df = full_df[disease_state == "SLE"].copy()
    lup_df["subject"] = lup_df["subject"].astype(str).str.strip()
    lup_df = lup_df[lup_df["subject"] != ""].copy()
    lup_df["days_since_diagnosis"] = pd.to_numeric(lup_df["days_since_diagnosis"], errors="coerce")
    lup_df["sledai"] = pd.to_numeric(lup_df["sledai"], errors="coerce")
    lup_df = lup_df.dropna(subset=["subject", "days_since_diagnosis", "sledai"]).copy()
    lup_df["baseline_gsm_id"] = lup_df.index.astype(str)
    lup_df = lup_df.sort_values(["subject", "days_since_diagnosis", "baseline_gsm_id"])
    lup_df["calculated_visit_num"] = lup_df.groupby("subject").cumcount() + 1
    return lup_df


def build_longitudinal_pairs(lup_df: pd.DataFrame) -> pd.DataFrame:
    shifted = (
        lup_df.sort_values(["subject", "days_since_diagnosis", "baseline_gsm_id"])
        .groupby("subject")[["baseline_gsm_id", "days_since_diagnosis", "sledai"]]
        .shift(-1)
        .rename(
            columns={
                "baseline_gsm_id": "subsequent_gsm_id",
                "days_since_diagnosis": "days_since_diagnosis_subsequent",
                "sledai": "sledai_subsequent",
            }
        )
    )
    return pd.concat([lup_df, shifted], axis=1).dropna(
        subset=["days_since_diagnosis_subsequent", "sledai_subsequent", "subsequent_gsm_id"]
    ).copy()


def filter_and_label_preflare(
    joined_df: pd.DataFrame,
    max_followup_days: int,
    preflare_threshold: int,
) -> pd.DataFrame:
    delta_days = joined_df["days_since_diagnosis_subsequent"] - joined_df["days_since_diagnosis"]
    out = joined_df[(delta_days > 0) & (delta_days <= max_followup_days)].copy()
    out["sledai_delta"] = out["sledai_subsequent"] - out["sledai"]
    out["preflare_bool"] = (out["sledai_delta"] >= preflare_threshold).astype(int)
    return out


def validate_final_df(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Final GSE65391 dataset is empty")
    gene_cols = [column for column in df.columns if str(column).startswith("ILMN_")]
    if not gene_cols:
        raise ValueError("Final GSE65391 dataset has no ILMN_* expression columns")
    labels = set(pd.Series(df["preflare_bool"]).dropna().unique())
    if not labels.issubset({0, 1}) or labels != {0, 1}:
        raise ValueError(f"Final GSE65391 labels must contain both classes, got {sorted(labels)}")
    if df["subject"].nunique() < 5:
        raise ValueError("Final GSE65391 dataset has too few subjects for grouped CV")


def summarize_pipeline(
    *,
    full_df: pd.DataFrame,
    lup_df: pd.DataFrame,
    joined_df: pd.DataFrame,
    lupus_final_df: pd.DataFrame,
    matrix_path: Path,
    max_followup_days: int,
    preflare_threshold: int,
) -> dict[str, Any]:
    sle_raw = full_df[full_df["disease state"].astype(str).str.strip().str.upper() == "SLE"]
    gap = lupus_final_df["days_since_diagnosis_subsequent"] - lupus_final_df["days_since_diagnosis"]
    gene_cols = [column for column in lupus_final_df.columns if str(column).startswith("ILMN_")]
    return {
        "geo_accession": "GSE65391",
        "source_file": str(matrix_path),
        "source_population": {
            "age_group": "pediatric",
            "cohort": "GSE65391 pediatric SLE gene-expression cohort",
            "transfer_warning": "Do not present this pediatric flare dataset as adult SLE validation.",
        },
        "generated_at": str(date.today()),
        "builder": "src.sle_gse65391_series_matrix",
        "n_total_samples": int(full_df.shape[0]),
        "n_expression_features": int(len(gene_cols)),
        "n_sle_samples_raw": int(sle_raw.shape[0]),
        "n_subjects_sle_raw": int(sle_raw["subject"].nunique()),
        "n_after_dropna": int(lup_df.shape[0]),
        "n_subjects_after_dropna": int(lup_df["subject"].nunique()),
        "n_after_pairing": int(joined_df.shape[0]),
        "n_subjects_after_pairing": int(joined_df["subject"].nunique()),
        "n_final": int(lupus_final_df.shape[0]),
        "n_subjects_final": int(lupus_final_df["subject"].nunique()),
        "preflare_true": int((lupus_final_df["preflare_bool"] == 1).sum()),
        "preflare_false": int((lupus_final_df["preflare_bool"] == 0).sum()),
        "preflare_prevalence": round(float(lupus_final_df["preflare_bool"].mean()), 4),
        "max_followup_days": int(max_followup_days),
        "preflare_sledai_delta_threshold": int(preflare_threshold),
        "followup_gap_mean_days": round(float(gap.mean()), 2),
        "followup_gap_median_days": round(float(gap.median()), 2),
        "followup_gap_min_days": round(float(gap.min()), 2),
        "followup_gap_max_days": round(float(gap.max()), 2),
    }


def save_df(
    df: pd.DataFrame,
    pkl_path: Path,
    parquet_path: Path | None = None,
    csv_gz_path: Path | None = None,
) -> None:
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(pkl_path)
    if parquet_path is not None:
        df.to_parquet(parquet_path)
    if csv_gz_path is not None:
        df.to_csv(csv_gz_path, compression="gzip")


def set_metadata_value(row: dict[str, Any], field: str, value: str) -> None:
    if field in row and row[field] not in ("", value):
        row[field] = f"{row[field]}; {value}"
    else:
        row[field] = value


def clean_value(value: Any) -> str:
    return str(value).strip().strip('"')


def main() -> int:
    parser = argparse.ArgumentParser(description="Build GSE65391 ML dataset from official GEO series matrix.")
    parser.add_argument("--matrix", type=Path, required=True, help="Path to GSE65391_series_matrix.txt.gz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-followup-days", type=int, default=90)
    parser.add_argument("--preflare-threshold", type=int, default=4)
    args = parser.parse_args()

    summary = build_from_series_matrix(
        matrix_path=args.matrix,
        out_dir=args.out,
        max_followup_days=args.max_followup_days,
        preflare_threshold=args.preflare_threshold,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
