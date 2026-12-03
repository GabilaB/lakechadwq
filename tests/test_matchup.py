import pandas as pd
import pytest

from lakechadwq.matchup import coverage_report, load_matchup_config, run_matchups, validate_matchups
from lakechadwq.matchup.protocol import MatchupConfig
from lakechadwq.matchup.runner import lag_bin
from lakechadwq.matchup.scene import GridTransform
from lakechadwq.matchup.synthetic import make_scene

LON, LAT = 14.9653, 12.0966
T = "T09:30:00"


@pytest.fixture()
def cfg():
    return load_matchup_config()


@pytest.fixture()
def sample():
    return pd.DataFrame([{"sample_id": 5, "collection_date": "2026-04-26", "lon": LON, "lat": LAT}])


def scene(sid, date, **kw):
    return make_scene(sid, f"{date}{T}", center_lonlat=(LON, LAT), **kw)


def test_grid_roundtrip():
    g = GridTransform(500000.0, 1300000.0, 20.0, -20.0)
    assert g.rowcol(500050.0, 1299950.0) == (2, 2)
    assert g.xy_center(2, 2) == (500050.0, 1299950.0)


def test_clean_scene_passes_and_is_selected(cfg, sample):
    out = run_matchups(sample, [scene("A", "2026-04-26")], cfg)
    assert len(out) == 1 and bool(out.loc[0, "qc_pass"]) and bool(out.loc[0, "selected"])
    assert bool(out.loc[0, "same_day"])
    assert out.loc[0, "blue_median"] == pytest.approx(0.06)
    assert out.loc[0, "mndwi_median"] == pytest.approx(0.07 / 0.09)


def test_scene_outside_window_is_not_read(cfg, sample):
    assert run_matchups(sample, [scene("far", "2026-05-10")], cfg).empty


def test_cloud_over_window_fails(cfg, sample):
    out = run_matchups(sample, [scene("C", "2026-04-26", cloud_patch=True)], cfg)
    assert not out.loc[0, "qc_pass"] and "cloud_or_invalid_pixels" in out.loc[0, "qc_reason"]
    assert not out["selected"].any()


def test_land_adjacency_flagged_but_not_rejected(cfg, sample):
    # land strip reaches the 5x5 QA window but not the 3x3 statistics window
    out = run_matchups(sample, [scene("L", "2026-04-26", land_cols=19)], cfg)
    assert bool(out.loc[0, "land_adjacent"]) and bool(out.loc[0, "qc_pass"])


def test_land_inside_window_fails_open_water(cfg, sample):
    out = run_matchups(sample, [scene("L2", "2026-04-26", land_cols=24)], cfg)
    assert not out.loc[0, "qc_pass"]


def test_heterogeneous_window_fails(cfg, sample):
    out = run_matchups(sample, [scene("N", "2026-04-26", noise=0.5, seed=3)], cfg)
    assert "heterogeneous_window" in out.loc[0, "qc_reason"]


def test_selection_prefers_smaller_dt(cfg, sample):
    sc = [scene("late", "2026-04-28"), scene("exact", "2026-04-26"), scene("early", "2026-04-24")]
    out = run_matchups(sample, sc, cfg)
    assert out.loc[out["selected"], "scene_id"].tolist() == ["exact"]


def test_selection_skips_cloudy_same_day(cfg, sample):
    sc = [scene("cloudy", "2026-04-26", cloud_patch=True), scene("clear", "2026-04-27")]
    out = run_matchups(sample, sc, cfg)
    chosen = out[out["selected"]]
    assert chosen["scene_id"].tolist() == ["clear"] and int(chosen["dt_days"].iloc[0]) == 1


def test_landsat_qa_path(cfg, sample):
    out = run_matchups(sample, [scene("LS", "2026-04-26", kind="landsat_qa"),
                                scene("LSc", "2026-04-26", kind="landsat_qa", cloud_patch=True)], cfg)
    by = out.set_index("scene_id")["qc_pass"]
    assert bool(by["LS"]) and not bool(by["LSc"])


def test_reflectance_scale_applied(cfg, sample):
    sc = scene("S", "2026-04-26", water={"blue": 600, "green": 800, "red": 700,
                                          "rededge1": 600, "nir": 400, "swir16": 100})
    sc.scale_offset = {b: (0.0001, 0.0) for b in cfg.bands}
    assert run_matchups(sample, [sc], cfg).loc[0, "blue_median"] == pytest.approx(0.06)


def test_provenance_and_contract(cfg, sample):
    out = run_matchups(sample, [scene("A", "2026-04-26")], cfg)
    assert out.loc[0, "cfg_max_days"] == cfg.max_days and out.loc[0, "cfg_window_px"] == 3
    validate_matchups(out, cfg)


def test_contract_rejects_two_selected(cfg, sample):
    out = run_matchups(sample, [scene("A", "2026-04-26"), scene("B", "2026-04-27")], cfg)
    out["selected"] = True
    with pytest.raises(ValueError):
        validate_matchups(out, cfg)


def test_coverage_report_lists_failures(cfg, sample):
    out = run_matchups(sample, [scene("C", "2026-04-26", cloud_patch=True)], cfg)
    rep = coverage_report(sample, out)
    assert rep.loc[0, "n_pass"] == 0 and "cloud" in rep.loc[0, "fail_reasons"]


def test_config_rejects_even_window():
    with pytest.raises(ValueError):
        MatchupConfig(3, 4, 5, 0.67, 0.15, "red", 0.0, ("red",))


def test_raster_edge_does_not_crash(cfg, sample):
    sc = make_scene("tiny", f"2026-04-26{T}", center_lonlat=(LON, LAT), size=2)
    assert not run_matchups(sample, [sc], cfg).loc[0, "qc_pass"]


def test_protocol_window_is_ten_days(cfg):
    assert cfg.max_days == 10 and cfg.apply_stac_offset is False


def test_lag_bins():
    assert [lag_bin(d) for d in (0, 1, -3, 4, 7, 8, -10, 11)] == [
        "0d", "1-3d", "1-3d", "4-7d", "4-7d", "8-10d", "8-10d", ">10d"]


def test_off_tile_scene_is_no_data_not_cloud(cfg, sample):
    far = make_scene("off", f"2026-04-24{T}", center_lonlat=(LON + 1.0, LAT))
    out = run_matchups(sample, [far], cfg)
    assert out.loc[0, "qc_reason"] == "no_data_at_point" and not bool(out.loc[0, "covered"])
    rep = coverage_report(sample, out)
    assert rep.loc[0, "n_covering"] == 0 and rep.loc[0, "fail_reasons"] == ""


def test_coverage_report_ignores_off_tile_reasons(cfg, sample):
    far = make_scene("off", f"2026-04-24{T}", center_lonlat=(LON + 1.0, LAT))
    cloudy = scene("C", "2026-04-26", cloud_patch=True)
    rep = coverage_report(sample, run_matchups(sample, [far, cloudy], cfg))
    assert rep.loc[0, "n_scenes_in_window"] == 2 and rep.loc[0, "n_covering"] == 1
    assert "cloud" in rep.loc[0, "fail_reasons"] and "no_data" not in rep.loc[0, "fail_reasons"]


def test_small_negative_within_tolerance_passes(cfg, sample):
    water = {"blue": 0.06, "green": 0.08, "red": 0.07, "rededge1": 0.06, "nir": -0.003,
             "swir16": 0.01}
    assert bool(run_matchups(sample, [scene("A", "2026-04-26", water=water)], cfg).loc[0, "qc_pass"])


def test_large_negative_fails(cfg, sample):
    water = {"blue": -0.03, "green": 0.08, "red": 0.07, "rededge1": 0.06, "nir": 0.04,
             "swir16": 0.01}
    out = run_matchups(sample, [scene("A", "2026-04-26", water=water)], cfg)
    assert "negative_reflectance" in out.loc[0, "qc_reason"]


def test_cv_stable_for_near_zero_red(cfg, sample):
    water = {"blue": 0.06, "green": 0.08, "red": 0.003, "rededge1": 0.06, "nir": 0.04,
             "swir16": 0.01}
    out = run_matchups(sample, [scene("A", "2026-04-26", water=water, noise=0.3, seed=1)], cfg)
    assert "heterogeneous_window" not in out.loc[0, "qc_reason"]


def test_scl_class_counts_recorded(cfg, sample):
    out = run_matchups(sample, [scene("A", "2026-04-26", cloud_patch=True)], cfg)
    assert out.loc[0, "qa_class_counts"] == "9:9"
    clean = run_matchups(sample, [scene("B", "2026-04-26")], cfg)
    assert clean.loc[0, "qa_class_counts"] == "6:9"
