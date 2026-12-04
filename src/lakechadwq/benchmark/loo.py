"""Leave-one-out validation. A held-out sample never influences its own prediction, including
the choice of predictor in `nested_loo` (selection happens inside each outer fold)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import rmse


def _check(x: np.ndarray, y: np.ndarray) -> None:
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of equal length")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("non-finite values passed to LOO")
    if x.size < 4:
        raise ValueError("need at least 4 samples for leave-one-out")


def fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """OLS slope and intercept via centred sums. Stable for predictors with a tiny range
    (reflectance varies by ~0.02), where np.polyfit warns about conditioning. A predictor with
    zero variance gets slope 0 (the mean), so it can never look informative."""
    xc, yc = x - x.mean(), y - y.mean()
    sxx = float(xc @ xc)
    slope = float(xc @ yc) / sxx if sxx > 0 else 0.0
    return slope, float(y.mean() - slope * x.mean())


def loo_linear(x, y) -> np.ndarray:
    """Leave-one-out predictions of y from a single predictor x (OLS line)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    _check(x, y)
    n = y.size
    pred = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        slope, intercept = fit_line(x[keep], y[keep])
        pred[i] = slope * x[i] + intercept
    return pred


def loo_mean(y) -> np.ndarray:
    """Baseline: predict each sample by the mean of the others."""
    y = np.asarray(y, dtype=float)
    return (y.sum() - y) / (y.size - 1)


def nested_loo(features: pd.DataFrame, y, candidates: list[str]
               ) -> tuple[np.ndarray, list[str]]:
    """Outer LOO with predictor selection inside each fold (inner LOO RMSE on the remaining
    n-1 samples). Returns predictions and the predictor chosen in each fold."""
    y = np.asarray(y, dtype=float)
    n = y.size
    pred, chosen = np.empty(n), []
    for i in range(n):
        keep = np.arange(n) != i
        best_name, best_rmse = None, np.inf
        for name in candidates:
            x = features[name].to_numpy(dtype=float)
            inner = rmse(y[keep], loo_linear(x[keep], y[keep]))
            if inner < best_rmse:
                best_name, best_rmse = name, inner
        x = features[best_name].to_numpy(dtype=float)
        slope, intercept = fit_line(x[keep], y[keep])
        pred[i] = slope * x[i] + intercept
        chosen.append(best_name)
    return pred, chosen
