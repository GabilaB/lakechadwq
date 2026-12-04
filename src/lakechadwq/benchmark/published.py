"""Published turbidity algorithms. Coefficients live in configs/published_models.yaml."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "published_models.yaml"


def load_published(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _term(rho, a: float, c: float) -> np.ndarray:
    """Single-band Nechad-type form T = A * rho / (1 - rho / C); undefined (NaN) for rho >= C."""
    rho = np.asarray(rho, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(rho < c, a * rho / (1.0 - rho / c), np.nan)
    return out if out.ndim else float(out)


def dogliotti_red(red, p: dict) -> np.ndarray:
    return _term(red, p["red"]["A"], p["red"]["C"])


def dogliotti_nir(nir, p: dict) -> np.ndarray:
    return _term(nir, p["nir"]["A"], p["nir"]["C"])


def dogliotti_switch(red, nir, p: dict) -> np.ndarray:
    """Dogliotti et al. (2015): red-band algorithm in clear water, NIR in very turbid water,
    linear blend of the two when red reflectance is between w_lo and w_hi."""
    red = np.asarray(red, dtype=float)
    w = np.clip((red - p["w_lo"]) / (p["w_hi"] - p["w_lo"]), 0.0, 1.0)
    t_red, t_nir = dogliotti_red(red, p), dogliotti_nir(nir, p)
    out = np.where(w <= 0, t_red, np.where(w >= 1, t_nir, (1.0 - w) * t_red + w * t_nir))
    return out if out.ndim else float(out)
