"""In-memory scenes for tests and offline demos. Same BandReader interface as the live reader."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from pyproj import Transformer

from .scene import GridTransform, Scene

WATER = {"blue": 0.06, "green": 0.08, "red": 0.07, "rededge1": 0.06, "nir": 0.04, "swir16": 0.01}
LAND = {"blue": 0.05, "green": 0.07, "red": 0.10, "rededge1": 0.15, "nir": 0.30, "swir16": 0.25}


class ArrayReader:
    def __init__(self, arrays: dict[str, np.ndarray], grid: GridTransform, crs: str):
        self._a, self._g, self.crs = arrays, grid, crs

    def grid(self, band: str) -> GridTransform:
        return self._g

    def read(self, band: str, row0: int, col0: int, height: int, width: int) -> np.ndarray:
        src = self._a[band].astype("float64")
        out = np.full((height, width), np.nan)
        r0, c0 = max(row0, 0), max(col0, 0)
        r1, c1 = min(row0 + height, src.shape[0]), min(col0 + width, src.shape[1])
        if r1 > r0 and c1 > c0:
            out[r0 - row0 : r1 - row0, c0 - col0 : c1 - col0] = src[r0:r1, c0:c1]
        return out


def make_scene(
    scene_id: str,
    acquired: str,
    *,
    center_lonlat: tuple[float, float],
    crs: str = "EPSG:32633",
    size: int = 41,
    res: float = 20.0,
    water: dict[str, float] | None = None,
    land_cols: int = 0,
    cloud_patch: bool = False,
    noise: float = 0.0,
    seed: int = 0,
    kind: str = "s2_scl",
) -> Scene:
    """Water scene, optional land strip on the west edge, optional cloud patch at the centre."""
    water = water or WATER
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(*center_lonlat)
    grid = GridTransform(x - size / 2 * res, y + size / 2 * res, res, -res)
    rng = np.random.default_rng(seed)
    arrays = {b: np.full((size, size), v) * (1 + noise * rng.standard_normal((size, size)))
              for b, v in water.items()}
    s2 = kind == "s2_scl"
    qa = np.full((size, size), 6.0 if s2 else float((1 << 6) | (1 << 7)))
    if land_cols:
        for b, v in LAND.items():
            arrays[b][:, :land_cols] = v
        qa[:, :land_cols] = 5.0 if s2 else float(1 << 6)
    if cloud_patch:
        c = size // 2
        qa[c - 1 : c + 2, c - 1 : c + 2] = 9.0 if s2 else float(1 << 3)
    arrays["qa"] = qa
    return Scene(
        scene_id=scene_id, platform="sentinel-2a" if s2 else "landsat-9",
        level="L2A" if s2 else "L2",
        acquired=datetime.fromisoformat(acquired).replace(tzinfo=timezone.utc),
        reader=ArrayReader(arrays, grid, crs), qa_kind=kind, qa_band="qa", cloud_cover=5.0,
    )
