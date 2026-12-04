"""Repeatability of the extracted reflectance between independent acquisitions of the same point.

Same-date pairs come from tile overlap (the same overpass on two tiles), so they measure the
extraction itself. Different-date pairs mix extraction noise with real change in the water."""
from __future__ import annotations

import itertools

import pandas as pd


def repeatability(matchups: pd.DataFrame, bands: list[str]) -> pd.DataFrame:
    ok = matchups[matchups["qc_pass"]].copy()
    ok["_date"] = pd.to_datetime(ok["scene_datetime"]).dt.date
    rows = []
    for sid, g in ok.groupby("sample_id"):
        for a, b in itertools.combinations(g.to_dict("records"), 2):
            row = {
                "sample_id": int(sid), "scene_a": a["scene_id"], "scene_b": b["scene_id"],
                "date_a": a["_date"], "date_b": b["_date"],
                "same_date": a["_date"] == b["_date"],
                "gap_days": abs((a["_date"] - b["_date"]).days),
            }
            for band in bands:
                ma, mb = a[f"{band}_median"], b[f"{band}_median"]
                mean_abs = (abs(ma) + abs(mb)) / 2
                row[f"{band}_absdiff"] = abs(ma - mb)
                row[f"{band}_reldiff"] = abs(ma - mb) / mean_abs if mean_abs > 0 else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def repeatability_summary(pairs: pd.DataFrame, bands: list[str]) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame()
    out = pairs.groupby("same_date").agg(n_pairs=("sample_id", "size"), **{
        f"median_reldiff_{b}": (f"{b}_reldiff", "median") for b in bands})
    return out.reset_index()
