"""Data contract for field water-quality samples.

Two layers: a row-level pydantic model (types, ranges, derived-field consistency)
and a table-level check (uniqueness, expected size, geometry, dates). Violations raise
ContractError with every failure listed, so a bad file fails loudly and completely.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "field_data.yaml"


class ContractError(ValueError):
    """Raised when a dataset violates the field-data contract."""


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class FieldSample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: int = Field(gt=0)
    collection_date: dt.date
    zone: str = Field(min_length=1)
    lon: float
    lat: float
    turbidity_ntu: float
    chla_ugl: float
    chla_at_floor: bool
    holding_days: int = Field(ge=0, description="Collection to start of lab analysis (days)")

    @model_validator(mode="after")
    def _within_bounds(self) -> "FieldSample":
        cfg = load_config()
        b = cfg["bounds"]
        lo, hi = b["lon"]
        if not lo <= self.lon <= hi:
            raise ValueError(f"lon {self.lon} outside [{lo}, {hi}]")
        lo, hi = b["lat"]
        if not lo <= self.lat <= hi:
            raise ValueError(f"lat {self.lat} outside [{lo}, {hi}]")
        d0, d1 = b["collection_date"]
        if not d0 <= self.collection_date <= d1:
            raise ValueError(f"collection_date {self.collection_date} outside [{d0}, {d1}]")
        lo, hi = b["turbidity_ntu"]
        if not lo <= self.turbidity_ntu <= hi:
            raise ValueError(f"turbidity {self.turbidity_ntu} outside [{lo}, {hi}]")
        lo, hi = b["chla_ugl"]
        if not lo <= self.chla_ugl <= hi:
            raise ValueError(f"chla {self.chla_ugl} outside [{lo}, {hi}]")
        floor = cfg["chla_reporting_floor_ugl"]
        if self.chla_at_floor != (abs(self.chla_ugl - floor) < 1e-9):
            raise ValueError("chla_at_floor inconsistent with chla_ugl and the reporting floor")
        return self


def validate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a field-sample table; return it unchanged if valid, raise ContractError otherwise."""
    cfg = load_config()
    errors: list[str] = []

    for i, rec in enumerate(df.to_dict("records")):
        try:
            FieldSample(**rec)
        except ValidationError as exc:
            for e in exc.errors():
                errors.append(f"row {i} (sample_id={rec.get('sample_id')}): {e['msg']}")

    if df["sample_id"].duplicated().any():
        errors.append(f"duplicate sample_id: {sorted(df.loc[df['sample_id'].duplicated(), 'sample_id'])}")
    if df.duplicated(subset=["lon", "lat"]).any():
        errors.append("duplicate coordinates")
    if len(df) != cfg["expected_n"]:
        errors.append(f"expected {cfg['expected_n']} rows, found {len(df)}")
    if df.isna().any().any():
        errors.append(f"null values in columns: {df.columns[df.isna().any()].tolist()}")

    if errors:
        raise ContractError("\n".join(errors))
    return df
