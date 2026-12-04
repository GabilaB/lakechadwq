"""Error and agreement metrics, plus permutation tests for very small samples."""
from __future__ import annotations

import numpy as np
from scipy import stats


def _arrays(obs, pred) -> tuple[np.ndarray, np.ndarray]:
    o, p = np.asarray(obs, dtype=float), np.asarray(pred, dtype=float)
    if o.shape != p.shape or o.ndim != 1:
        raise ValueError("obs and pred must be 1-D arrays of equal length")
    return o, p


def rmse(obs, pred) -> float:
    o, p = _arrays(obs, pred)
    return float(np.sqrt(np.mean((p - o) ** 2)))


def mae(obs, pred) -> float:
    o, p = _arrays(obs, pred)
    return float(np.mean(np.abs(p - o)))


def bias(obs, pred) -> float:
    """Mean error, prediction minus observation (positive = overestimate)."""
    o, p = _arrays(obs, pred)
    return float(np.mean(p - o))


def mape_pct(obs, pred) -> float:
    """Mean absolute percentage error. NaN if any observation is zero."""
    o, p = _arrays(obs, pred)
    if np.any(o == 0):
        return float("nan")
    return float(np.mean(np.abs((p - o) / o)) * 100.0)


def sse(obs, pred) -> float:
    o, p = _arrays(obs, pred)
    return float(np.sum((p - o) ** 2))


def summarize(obs, pred, baseline_pred=None) -> dict[str, float]:
    """All headline metrics. `skill_vs_mean` = 1 - SSE(model) / SSE(baseline); 0 means no better
    than predicting the (leave-one-out) mean, negative means worse."""
    o, p = _arrays(obs, pred)
    sst = float(np.sum((o - o.mean()) ** 2))
    both_vary = np.ptp(o) > 0 and np.ptp(p) > 0
    out = {
        "n": int(o.size),
        "rmse": rmse(o, p),
        "mae": mae(o, p),
        "bias": bias(o, p),
        "mape_pct": mape_pct(o, p),
        "r": float(stats.pearsonr(o, p)[0]) if both_vary else float("nan"),
        "rho": float(stats.spearmanr(o, p)[0]) if both_vary else float("nan"),
        "r2": 1.0 - sse(o, p) / sst if sst > 0 else float("nan"),
    }
    if baseline_pred is not None:
        b = np.asarray(baseline_pred, dtype=float)
        out["skill_vs_mean"] = 1.0 - sse(o, p) / sse(o, b)
    return out


def spearman_perm_p(x, y, n_perm: int, rng: np.random.Generator) -> tuple[float, float]:
    """Spearman rho and a two-sided Monte Carlo permutation p-value (add-one corrected)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    cx, cy = rx - rx.mean(), ry - ry.mean()
    denom = float(np.linalg.norm(cx) * np.linalg.norm(cy))
    if denom == 0:
        return float("nan"), float("nan")
    rho = float(cx @ cy / denom)
    idx = np.argsort(rng.random((n_perm, x.size)), axis=1)
    perm = (cy[idx] @ cx) / denom
    p = (1 + int(np.sum(np.abs(perm) >= abs(rho) - 1e-12))) / (n_perm + 1)
    return rho, float(p)


def auc_perm_p(score, positive, n_perm: int, rng: np.random.Generator) -> tuple[float, float]:
    """AUC for separating positives from negatives by `score`, with a two-sided permutation p."""
    s, lab = np.asarray(score, dtype=float), np.asarray(positive, dtype=bool)
    n1, n0 = int(lab.sum()), int((~lab).sum())
    if n1 == 0 or n0 == 0:
        return float("nan"), float("nan")
    ranks = stats.rankdata(s)

    def auc(mask: np.ndarray) -> float:
        return (ranks[mask].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

    obs = auc(lab)
    idx = np.argsort(rng.random((n_perm, s.size)), axis=1)
    perm_masks = lab[idx]
    perm_auc = (np.where(perm_masks, ranks[None, :], 0.0).sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    p = (1 + int(np.sum(np.abs(perm_auc - 0.5) >= abs(obs - 0.5) - 1e-12))) / (n_perm + 1)
    return float(obs), float(p)


def holm_adjust(pvals) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (NaN stays NaN)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    m = order.size
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out
