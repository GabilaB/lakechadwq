"""Scene abstraction. The runner never touches rasterio or STAC; it only sees these types."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class GridTransform:
    """North-up affine grid: x = x0 + col*dx, y = y0 + row*dy (dy < 0)."""

    x0: float
    y0: float
    dx: float
    dy: float

    def rowcol(self, x: float, y: float) -> tuple[int, int]:
        return math.floor((y - self.y0) / self.dy), math.floor((x - self.x0) / self.dx)

    def xy_center(self, row: int, col: int) -> tuple[float, float]:
        return self.x0 + (col + 0.5) * self.dx, self.y0 + (row + 0.5) * self.dy


class BandReader(Protocol):
    """Windowed raster access. Implementations: synthetic (tests), rasterio over COGs (live)."""

    crs: str

    def grid(self, band: str) -> GridTransform: ...

    def read(self, band: str, row0: int, col0: int, height: int, width: int) -> np.ndarray:
        """Raw values as float64; NaN where outside the raster or nodata."""
        ...


@dataclass
class Scene:
    scene_id: str
    platform: str
    level: str                          # L1C, L2A, L2, TOA
    acquired: datetime
    reader: BandReader
    qa_kind: str                        # s2_scl | landsat_qa
    qa_band: str
    cloud_cover: float | None = None
    scale_offset: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def to_reflectance(self, band: str, raw: np.ndarray) -> np.ndarray:
        scale, offset = self.scale_offset.get(band, (1.0, 0.0))
        return raw * scale + offset
