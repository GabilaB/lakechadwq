"""Sensor-agnostic match-up runner.

Each sample x candidate-scene pair inside the time window yields one row with window statistics,
QA outcome and the reason for any QC failure. Failures stay in the table (`qc_reason`); nothing is
silently dropped. `select_best` marks at most one row per sample.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from functools import lru_cache

import numpy as np
import pandas as pd
from pyproj import Transformer

from .protocol import MatchupConfig
from .qa import invalid_mask, land_mask
from .scene import Scene
from .stats import mndwi, window_stats


@lru_cache(maxsize=16)
def _transformer(crs: str) -> Transformer:
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True)


def _window(scene: Scene, band: str, x: float, y: float, size: int) -> np.ndarray:
    row, col = scene.reader.grid(band).rowcol(x, y)
    half = size // 2
    return scene.reader.read(band, row - half, col - half, size, size)


def _central(a: np.ndarray, size: int) -> np.ndarray:
    k = (a.shape[0] - size) // 2
    return a[k : k + size, k : k + size]


def match_one(sample: pd.Series, scene: Scene, cfg: MatchupConfig) -> dict:
    x, y = _transformer(scene.reader.crs).transform(sample["lon"], sample["lat"])
    sample_date = pd.Timestamp(sample["collection_date"]).date()
    dt_days = (scene.acquired.date() - sample_date).days

    qa = _window(scene, scene.qa_band, x, y, cfg.qa_context_px)
    bad = invalid_mask(qa, scene.qa_kind)
    qa_invalid_frac = float(_central(bad, cfg.window_px).mean())

    row: dict = {
        "sample_id": int(sample["sample_id"]),
        "scene_id": scene.scene_id,
        "platform": scene.platform,
        "level": scene.level,
        "scene_datetime": scene.acquired.isoformat(),
        "dt_days": dt_days,
        "same_day": dt_days == 0,
        "scene_cloud_cover": scene.cloud_cover,
        "qa_invalid_frac": qa_invalid_frac,
        "land_adjacent": bool(land_mask(qa, scene.qa_kind).any()),
    }
    med: dict[str, float] = {}
    for band in cfg.bands:
        s = window_stats(scene.to_reflectance(band, _window(scene, band, x, y, cfg.window_px)))
        med[band] = s["median"]
        row[f"{band}_median"], row[f"{band}_cv"], row[f"{band}_n_valid"] = (
            s["median"], s["cv"], s["n_valid"])
    row["mndwi_median"] = (
        mndwi(med["green"], med["swir16"]) if {"green", "swir16"} <= med.keys() else np.nan)

    reasons: list[str] = []
    if abs(dt_days) > cfg.max_days:
        reasons.append("outside_time_window")
    if qa_invalid_frac > 0:
        reasons.append("cloud_or_invalid_pixels")
    if row[f"{cfg.cv_band}_n_valid"] < math.ceil(cfg.min_valid_frac * cfg.window_px**2):
        reasons.append("too_few_valid_pixels")
    if not row["mndwi_median"] > cfg.mndwi_min:
        reasons.append("not_open_water")
    if not row[f"{cfg.cv_band}_cv"] <= cfg.cv_max:
        reasons.append("heterogeneous_window")
    if any(m < 0 for m in med.values() if np.isfinite(m)):
        reasons.append("negative_reflectance")
    row["qc_reason"] = ";".join(reasons)
    row["qc_pass"] = not reasons
    return row


def select_best(df: pd.DataFrame) -> pd.DataFrame:
    """Mark one row per sample: QC-passing, smallest |dt|, ties broken by time then scene id."""
    df = df.copy()
    df["selected"] = False
    ok = df[df["qc_pass"]].copy()
    if ok.empty:
        return df
    ok["_abs_dt"] = ok["dt_days"].abs()
    ranked = ok.sort_values(["sample_id", "_abs_dt", "scene_datetime", "scene_id"])
    df.loc[ranked.groupby("sample_id", sort=False).head(1).index, "selected"] = True
    return df


def run_matchups(
    samples: pd.DataFrame, scenes: Iterable[Scene], cfg: MatchupConfig
) -> pd.DataFrame:
    """All sample x scene pairs inside the time window. Scenes outside it are never read."""
    scene_list = list(scenes)
    rows = [
        match_one(sample, scene, cfg)
        for _, sample in samples.iterrows()
        for scene in scene_list
        if abs((scene.acquired.date()
                - pd.Timestamp(sample["collection_date"]).date()).days) <= cfg.max_days
    ]
    if not rows:
        return pd.DataFrame()
    out = select_best(pd.DataFrame(rows))
    for k, v in cfg.as_dict().items():
        out[f"cfg_{k}"] = str(v) if isinstance(v, tuple) else v
    return out.sort_values(["sample_id", "dt_days", "scene_id"]).reset_index(drop=True)


def coverage_report(samples: pd.DataFrame, matchups: pd.DataFrame) -> pd.DataFrame:
    """One line per sample: candidates, passes, selected |dt|, and the reasons the rest failed."""
    recs = []
    for sid in samples["sample_id"]:
        m = matchups[matchups["sample_id"] == sid] if len(matchups) else matchups
        sel = m[m["selected"]] if len(m) else m
        reasons = sorted({r for s in m["qc_reason"] for r in s.split(";") if r}) if len(m) else []
        recs.append({
            "sample_id": int(sid),
            "n_candidates": len(m),
            "n_pass": int(m["qc_pass"].sum()) if len(m) else 0,
            "selected_dt_days": int(sel["dt_days"].iloc[0]) if len(sel) else None,
            "fail_reasons": ",".join(reasons),
        })
    return pd.DataFrame(recs)


def validate_matchups(df: pd.DataFrame, cfg: MatchupConfig) -> pd.DataFrame:
    """Contract for the match-up table. Raises ValueError listing every violation."""
    if df.empty:
        return df
    errs: list[str] = []
    if df.duplicated(["sample_id", "scene_id"]).any():
        errs.append("duplicate (sample_id, scene_id) pairs")
    if (df["dt_days"].abs() > cfg.max_days).any():
        errs.append("rows outside the configured time window")
    if (df.groupby("sample_id")["selected"].sum() > 1).any():
        errs.append("more than one selected scene for a sample")
    if (df["selected"] & ~df["qc_pass"]).any():
        errs.append("a selected row failed QC")
    cols = [f"{b}_median" for b in cfg.bands]
    if not np.isfinite(df.loc[df["qc_pass"], cols].to_numpy(dtype=float)).all():
        errs.append("non-finite reflectance on a QC-passing row")
    if errs:
        raise ValueError("\n".join(errs))
    return df
