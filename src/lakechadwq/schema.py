"""Data contract for field water-quality samples.

Row level (pydantic): types, ranges, derived-field consistency. Table level: uniqueness, size,
nulls. Violations raise ContractError listing every failure, so bad input fails loudly.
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


def _check(name: str, value: float, bounds: list) -> None:
    lo, hi = bounds
    if not lo <= value <= hi:
        raise ValueError(f"{name} {value} outside [{lo}, {hi}]")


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
    def _within_bounds(self) -> FieldSample:
        cfg = load_config()
        b = cfg["bounds"]
        _check("lon", self.lon, b["lon"])
        _check("lat", self.lat, b["lat"])
        _check("collection_date", self.collection_date, b["collection_date"])
        _check("turbidity", self.turbidity_ntu, b["turbidity_ntu"])
        _check("chla", self.chla_ugl, b["chla_ugl"])
        floor = cfg["chla_reporting_floor_ugl"]
        if self.chla_at_floor != (abs(self.chla_ugl - floor) < 1e-9):
            raise ValueError("chla_at_floor inconsistent with chla_ugl and the reporting floor")
        return self


def validate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return df unchanged if valid; raise ContractError listing all violations otherwise."""
    cfg = load_config()
    errors: list[str] = []
    for i, rec in enumerate(df.to_dict("records")):
        try:
            FieldSample(**rec)
        except ValidationError as exc:
            errors += [f"row {i} (sample_id={rec.get('sample_id')}): {e['msg']}" for e in exc.errors()]
    if df["sample_id"].duplicated().any():
        errors.append("duplicate sample_id")
    if df.duplicated(subset=["lon", "lat"]).any():
        errors.append("duplicate coordinates")
    if len(df) != cfg["expected_n"]:
        errors.append(f"expected {cfg['expected_n']} rows, found {len(df)}")
    if df.isna().any().any():
        errors.append(f"null values in columns: {df.columns[df.isna().any()].tolist()}")
    if errors:
        raise ContractError("\n".join(errors))
    return df
