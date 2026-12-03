"""Window statistics for a single band."""
from __future__ import annotations

import numpy as np


def window_stats(values: np.ndarray) -> dict[str, float | int]:
    v = values[np.isfinite(values)]
    n = int(v.size)
    if n == 0:
        return {"n_valid": 0, "median": np.nan, "cv": np.nan}
    mean = float(v.mean())
    std = float(v.std(ddof=1)) if n > 1 else 0.0
    return {"n_valid": n, "median": float(np.median(v)),
            "cv": std / abs(mean) if mean != 0 else np.nan}


def mndwi(green: float, swir: float) -> float:
    total = green + swir
    return (green - swir) / total if total > 0 else np.nan
