"""Live scene discovery (STAC) and COG windowed reads (rasterio).

STATUS: exercised live against Earth Search (Sentinel-2 L2A); Landsat scaling unverified. Run first:
    python -m lakechadwq.matchup.live --dry-run
which lists candidate scenes without reading pixels. Heavy dependencies are imported lazily so the
rest of the package and CI stay light:  pip install -e ".[live]"
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .scene import GridTransform, Scene

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"

# canonical band -> STAC asset key (Earth Search v1 naming; verify with --dry-run).
S2_ASSETS = {"blue": "blue", "green": "green", "red": "red", "rededge1": "rededge1",
             "nir": "nir", "swir16": "swir16", "qa": "scl"}
LS_ASSETS = {"blue": "blue", "green": "green", "red": "red", "nir": "nir08",
             "swir16": "swir16", "qa": "qa_pixel"}   # no red-edge on Landsat; TOA via GEE path


class RasterioReader:
    """Windowed COG reader; one dataset handle per band (native resolutions differ)."""

    def __init__(self, hrefs: dict[str, str]):
        import rasterio  # lazy

        self._rio, self._hrefs, self._ds = rasterio, hrefs, {}
        self.crs = str(self._open(next(iter(hrefs.values()))).crs)

    def _open(self, href: str):
        if href not in self._ds:
            self._ds[href] = self._rio.open(href)
        return self._ds[href]

    def grid(self, band: str) -> GridTransform:
        t = self._open(self._hrefs[band]).transform
        return GridTransform(t.c, t.f, t.a, t.e)

    def read(self, band: str, row0: int, col0: int, height: int, width: int) -> np.ndarray:
        from rasterio.windows import Window

        ds = self._open(self._hrefs[band])
        out = np.full((height, width), np.nan)
        r0, c0 = max(row0, 0), max(col0, 0)
        r1, c1 = min(row0 + height, ds.height), min(col0 + width, ds.width)
        if r1 > r0 and c1 > c0:
            arr = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype("float64")
            if ds.nodata is not None:
                arr[arr == ds.nodata] = np.nan
            out[r0 - row0 : r1 - row0, c0 - col0 : c1 - col0] = arr
        return out

    def close(self) -> None:
        for d in self._ds.values():
            d.close()


def _scale_offset(asset, apply_offset: bool = True) -> tuple[float, float]:
    """Scale/offset from the STAC raster extension.

    Sentinel-2 L2A on Earth Search: the STAC metadata lists offset -0.1, but a direct pixel check
    (site 5, 2026-04-24, baseline 05.12) shows DN * 0.0001 already matches GEE
    S2_SR_HARMONIZED, and applying the -0.1 biases every band ~0.10 low. For Sentinel-2 the
    offset is therefore ignored (apply_offset=False). Landsat keeps the STAC values.
    """
    rb = asset.extra_fields.get("raster:bands")
    if rb and "scale" in rb[0]:
        return float(rb[0]["scale"]), float(rb[0].get("offset", 0.0)) if apply_offset else 0.0
    return 1.0, 0.0


def search_scenes(samples: pd.DataFrame, collection: str, pad_days: int,
                  max_cloud: float = 100.0) -> list:
    from pystac_client import Client  # lazy

    d = pd.to_datetime(samples["collection_date"])
    d0, d1 = d.min() - timedelta(days=pad_days), d.max() + timedelta(days=pad_days + 1)
    bbox = [samples["lon"].min() - .02, samples["lat"].min() - .02,
            samples["lon"].max() + .02, samples["lat"].max() + .02]
    # No scene-level cloud filter by default: a cloudy scene can still be clear at a given point,
    # so point-level QA decides.
    query = {"eo:cloud_cover": {"lt": max_cloud}} if max_cloud < 100 else None
    search = Client.open(EARTH_SEARCH).search(
        collections=[collection], bbox=bbox, datetime=f"{d0:%Y-%m-%d}/{d1:%Y-%m-%d}", query=query)
    return list(search.items())


def items_to_scenes(items: list, family: str,
                    apply_stac_offset: bool = False) -> Iterator[Scene]:
    amap, kind, level = ((S2_ASSETS, "s2_scl", "L2A") if family == "s2"
                         else (LS_ASSETS, "landsat_qa", "L2"))
    for it in items:
        present = {b: k for b, k in amap.items() if k in it.assets}
        yield Scene(
            scene_id=it.id, platform=str(it.properties.get("platform", family)), level=level,
            acquired=datetime.fromisoformat(it.properties["datetime"].replace("Z", "+00:00")),
            reader=RasterioReader({b: it.assets[k].href for b, k in present.items()}),
            qa_kind=kind, qa_band="qa", cloud_cover=it.properties.get("eo:cloud_cover"),
            scale_offset={b: _scale_offset(it.assets[k], apply_stac_offset or family != "s2")
                          for b, k in present.items() if b != "qa"},
        )


def gdal_env_options() -> dict:
    """GDAL/curl settings. Set LAKECHADWQ_CA_BUNDLE (or REQUESTS_CA_BUNDLE) to a PEM file that
    includes your network's private root CA instead of disabling TLS verification."""
    import os

    opts = {"GDAL_HTTP_MAX_RETRY": "3", "GDAL_HTTP_RETRY_DELAY": "1"}
    ca = (os.environ.get("LAKECHADWQ_CA_BUNDLE") or os.environ.get("REQUESTS_CA_BUNDLE")
          or os.environ.get("SSL_CERT_FILE"))
    if ca:
        opts["CURL_CA_BUNDLE"] = ca
    return opts


def main() -> None:
    from lakechadwq.ingest import OUT

    from .protocol import load_matchup_config
    from .runner import coverage_report, run_matchups, validate_matchups

    ap = argparse.ArgumentParser(description="Live Sentinel-2 / Landsat match-ups (STAC + COG)")
    ap.add_argument("--family", choices=["s2", "landsat"], default="s2")
    ap.add_argument("--dry-run", action="store_true", help="list candidate scenes, read no pixels")
    ap.add_argument("--out", default="data/processed/matchups_{family}.parquet")
    a = ap.parse_args()

    cfg = load_matchup_config()
    samples = pd.read_parquet(OUT)
    coll = "sentinel-2-l2a" if a.family == "s2" else "landsat-c2-l2"
    items = search_scenes(samples, coll, pad_days=cfg.max_days)
    print(f"{len(items)} candidate scenes in {coll}")
    for it in items:
        print(" ", it.id, it.properties["datetime"], "cloud", it.properties.get("eo:cloud_cover"))
    if a.dry_run:
        return
    import rasterio

    with rasterio.Env(**gdal_env_options()):
        out = run_matchups(samples, items_to_scenes(items, a.family, cfg.apply_stac_offset), cfg)
    validate_matchups(out, cfg)
    print(coverage_report(samples, out).to_string(index=False))
    path = a.out.format(family=a.family)
    out.to_parquet(path, index=False)
    print("wrote", path)


if __name__ == "__main__":
    main()
