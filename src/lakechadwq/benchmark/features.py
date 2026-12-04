"""Predictor registry. Every feature declares the match-up columns it needs, so a missing band
(for example red edge on Landsat) skips that feature explicitly instead of failing silently."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from .published import dogliotti_nir, dogliotti_red, dogliotti_switch

FeatureFn = Callable[[pd.DataFrame, dict], pd.Series]


@dataclass(frozen=True)
class Feature:
    name: str
    requires: tuple[str, ...]
    fn: FeatureFn


def _col(name: str) -> FeatureFn:
    return lambda d, _p: d[f"{name}_median"].astype(float)


def _ratio(num: str, den: str) -> FeatureFn:
    return lambda d, _p: d[f"{num}_median"].astype(float) / d[f"{den}_median"].astype(float)


def _ndci(d: pd.DataFrame, _p: dict) -> pd.Series:
    re_, red = d["rededge1_median"].astype(float), d["red_median"].astype(float)
    return (re_ - red) / (re_ + red)


def _wrap(fn: Callable, bands: tuple[str, ...]) -> FeatureFn:
    def inner(d: pd.DataFrame, p: dict) -> pd.Series:
        args = [d[f"{b}_median"].astype(float).to_numpy() for b in bands]
        return pd.Series(fn(*args, p["dogliotti2015"]), index=d.index)

    return inner


FEATURES: dict[str, Feature] = {
    f.name: f
    for f in (
        Feature("red", ("red_median",), _col("red")),
        Feature("green", ("green_median",), _col("green")),
        Feature("nir", ("nir_median",), _col("nir")),
        Feature("red_over_green", ("red_median", "green_median"), _ratio("red", "green")),
        Feature("nir_over_green", ("nir_median", "green_median"), _ratio("nir", "green")),
        Feature("nir_over_red", ("nir_median", "red_median"), _ratio("nir", "red")),
        Feature("rededge_over_red", ("rededge1_median", "red_median"), _ratio("rededge1", "red")),
        Feature("ndci", ("rededge1_median", "red_median"), _ndci),
        Feature("dogliotti", ("red_median", "nir_median"),
                _wrap(dogliotti_switch, ("red", "nir"))),
        Feature("dogliotti_red", ("red_median",), _wrap(dogliotti_red, ("red",))),
        Feature("dogliotti_nir", ("nir_median",), _wrap(dogliotti_nir, ("nir",))),
    )
}


def compute_features(df: pd.DataFrame, names: list[str], published: dict
                     ) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return (features, skipped) where skipped maps feature -> reason."""
    out, skipped = {}, {}
    for name in names:
        if name not in FEATURES:
            raise KeyError(f"unknown feature: {name}")
        feat = FEATURES[name]
        missing = [c for c in feat.requires if c not in df.columns]
        if missing:
            skipped[name] = f"missing columns: {missing}"
            continue
        values = feat.fn(df, published)
        if not values.map(pd.notna).all() or not values.map(lambda v: abs(v) != float("inf")).all():
            skipped[name] = "non-finite values"
            continue
        out[name] = values
    return pd.DataFrame(out, index=df.index), skipped
