"""Window statistics for a single band."""
from __future__ import annotations

import numpy as np


def window_stats(values: np.ndarray, cv_floor: float = 0.0) -> dict[str, float | int]:
    """Median and relative spread. CV = std / max(|mean|, cv_floor), so it stays finite and
    meaningful when mean reflectance approaches zero (dark water in a red or NIR band)."""
    v = values[np.isfinite(values)]
    n = int(v.size)
    if n == 0:
        return {"n_valid": 0, "median": np.nan, "cv": np.nan}
    std = float(v.std(ddof=1)) if n > 1 else 0.0
    denom = max(abs(float(v.mean())), cv_floor)
    return {"n_valid": n, "median": float(np.median(v)),
            "cv": std / denom if denom > 0 else np.nan}


def mndwi(green: float, swir: float) -> float:
    total = green + swir
    return (green - swir) / total if total > 0 else np.nan
