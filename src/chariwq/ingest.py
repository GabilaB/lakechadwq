"""Ingest raw field samples into the validated, versioned processed dataset."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .schema import load_config, validate_table

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "field_samples_2026-04.csv"
OUT = ROOT / "data" / "processed" / "field_samples.parquet"
MANIFEST = ROOT / "data" / "processed" / "field_samples.manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(raw: Path = RAW) -> pd.DataFrame:
    cfg = load_config()
    df = pd.read_csv(raw, parse_dates=["collection_date"])
    df["collection_date"] = df["collection_date"].dt.date
    floor = cfg["chla_reporting_floor_ugl"]
    df["chla_at_floor"] = (df["chla_ugl"] - floor).abs() < 1e-9
    analysis_start = pd.Timestamp(cfg["lab"]["analysis_start"]).date()
    df["holding_days"] = [(analysis_start - d).days for d in df["collection_date"]]
    df = df.sort_values("sample_id").reset_index(drop=True)
    return validate_table(df)


def run(raw: Path = RAW, out: Path = OUT, manifest: Path = MANIFEST) -> pd.DataFrame:
    df = build(raw)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    cfg = load_config()
    manifest.write_text(json.dumps({
        "dataset": cfg["dataset"],
        "crs": cfg["crs"],
        "n_rows": int(len(df)),
        "raw_sha256": sha256(raw),
        "parquet_sha256": sha256(out),
        "chla_at_floor_n": int(df["chla_at_floor"].sum()),
        "holding_days_range": [int(df["holding_days"].min()), int(df["holding_days"].max())],
        "lab": cfg["lab"],
    }, indent=2, default=str))
    return df


if __name__ == "__main__":
    df = run()
    print(f"OK: {len(df)} samples validated and written to {OUT.relative_to(ROOT)}")
