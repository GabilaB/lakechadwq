"""Pixel-quality logic for Sentinel-2 SCL and Landsat Collection 2 QA_PIXEL."""
from __future__ import annotations

import numpy as np

# Sentinel-2 SCL: 0 no data, 1 saturated, 3 shadow, 8/9 cloud, 10 cirrus, 11 snow are unusable.
# 4/5 (vegetation, bare soil) count as land. Class 6 (water) is deliberately NOT required:
# SCL often labels turbid river water as bare soil, so open water is confirmed by MNDWI instead.
S2_INVALID = (0, 1, 3, 8, 9, 10, 11)
S2_LAND = (4, 5)

# Landsat C2 QA_PIXEL bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 shadow, 5 snow,
# 6 clear, 7 water.
LS_INVALID_BITS = (0, 1, 2, 3, 4, 5)


def _as_int(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(a, nan=0.0).astype(np.int64)


def invalid_mask(qa: np.ndarray, kind: str) -> np.ndarray:
    q = _as_int(qa)
    if kind == "s2_scl":
        return np.isin(q, S2_INVALID)
    if kind == "landsat_qa":
        bad = np.zeros(q.shape, dtype=bool)
        for bit in LS_INVALID_BITS:
            bad |= (q >> bit) & 1 == 1
        return bad
    raise ValueError(f"unknown qa kind: {kind}")


def land_mask(qa: np.ndarray, kind: str) -> np.ndarray:
    q = _as_int(qa)
    if kind == "s2_scl":
        return np.isin(q, S2_LAND)
    if kind == "landsat_qa":
        return ((q >> 6) & 1 == 1) & ((q >> 7) & 1 == 0)
    raise ValueError(f"unknown qa kind: {kind}")
