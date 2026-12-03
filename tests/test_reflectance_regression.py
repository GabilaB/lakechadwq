"""Pins our reflectance scaling to GEE S2_SR_HARMONIZED.

Reference: site 5 (14.96529122, 12.0966351), Sentinel-2A tile 33PVP, 2026-04-24, processing
baseline 05.12. Raw COG DN read directly with rasterio; GEE values from COPERNICUS/S2_SR_HARMONIZED.
STAC lists offset -0.1 for these assets; applying it puts every band ~0.10 below GEE.
"""
import pytest

from lakechadwq.matchup.live import _scale_offset

RAW_DN = {"blue": 692, "green": 1305, "red": 1021, "nir": 332, "swir16": 791}
GEE = {"blue": 0.0731, "green": 0.1287, "red": 0.1044, "nir": 0.0382, "swir16": 0.0820}


class FakeAsset:
    def __init__(self, scale: float, offset: float):
        self.extra_fields = {"raster:bands": [{"scale": scale, "offset": offset}]}


@pytest.mark.parametrize("band", list(RAW_DN))
def test_s2_scaling_matches_gee(band):
    scale, offset = _scale_offset(FakeAsset(0.0001, -0.1), apply_offset=False)
    assert RAW_DN[band] * scale + offset == pytest.approx(GEE[band], abs=0.006)


def test_applying_stac_offset_reproduces_the_bug():
    scale, offset = _scale_offset(FakeAsset(0.0001, -0.1), apply_offset=True)
    assert RAW_DN["blue"] * scale + offset < 0 < GEE["blue"]


def test_landsat_keeps_stac_offset():
    assert _scale_offset(FakeAsset(0.0000275, -0.2), apply_offset=True) == (0.0000275, -0.2)
