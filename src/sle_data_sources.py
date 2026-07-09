from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataSource:
    key: str
    title: str
    url: str
    kind: str
    age_group: str
    license: str
    role: str
    limitations: str


SOURCES = {
    "kaggle_sle_severity": DataSource(
        key="kaggle_sle_severity",
        title="Kaggle SLE Severity Prediction",
        url="https://www.kaggle.com/api/v1/datasets/download/srprojects/sle-severity-prediction",
        kind="kaggle_zip",
        age_group="unknown",
        license="Unknown",
        role="single-visit SLE severity baseline",
        limitations="No patient_id, dates, age group, longitudinal visits, or flare outcome; use as demo only.",
    ),
    "kaggle_autoimmune": DataSource(
        key="kaggle_autoimmune",
        title="Kaggle Comprehensive Autoimmune Disorder Dataset",
        url="https://www.kaggle.com/api/v1/datasets/download/abdullahragheb/all-autoimmune-disorder-10k",
        kind="kaggle_zip",
        age_group="mixed",
        license="MIT",
        role="autoimmune diagnosis and field-mapping test",
        limitations="Cross-sectional multi-disease table with age values; not an SLE trajectory dataset.",
    ),
    "gse65391_flare_repo": DataSource(
        key="gse65391_flare_repo",
        title="GitHub pediatric SLE flare prediction from GSE65391",
        url="https://github.com/aaronc09/pediatric-lupus-flare-prediction-gene-expression-ml/archive/refs/heads/main.zip",
        kind="github_zip",
        age_group="pediatric",
        license="MIT",
        role="reference implementation for 90-day pediatric SLE flare prediction",
        limitations="Pediatric gene-expression focused; not a direct adult EHR renal-flare trajectory dataset.",
    ),
}


def download_source(source: DataSource, dest_root: Path) -> Path:
    target = dest_root / source.key
    archive = target / f"{source.key}.zip"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(source.url, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    manifest_path = target / "source_manifest.json"
    manifest_path.write_text(json.dumps(asdict(source), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def write_catalog(path: Path) -> None:
    payload = {key: asdict(value) for key, value in SOURCES.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download public SLE-related datasets into ignored data/external.")
    parser.add_argument("source", choices=[*SOURCES.keys(), "all"], help="Source key to download, or all.")
    parser.add_argument("--dest", type=Path, default=Path("data/external"))
    parser.add_argument("--catalog", type=Path, default=Path("data/external/source_catalog.json"))
    args = parser.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)
    selected = SOURCES.values() if args.source == "all" else [SOURCES[args.source]]
    for source in selected:
        path = download_source(source, args.dest)
        print(f"downloaded {source.key} -> {path}")
    write_catalog(args.catalog)
    print(f"catalog -> {args.catalog}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
