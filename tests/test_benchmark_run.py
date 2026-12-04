import numpy as np
import pandas as pd
import pytest

from lakechadwq.benchmark.features import compute_features
from lakechadwq.benchmark.repeatability import repeatability, repeatability_summary
from lakechadwq.benchmark.run import (
    build_dataset,
    load_config,
    run_benchmark,
    write_outputs,
)
from lakechadwq.ingest import build

BANDS = ["blue", "green", "red", "rededge1", "nir", "swir16"]


def synthetic_matchups(field: pd.DataFrame, signal: bool, seed: int = 0) -> pd.DataFrame:
    """Selected, passing match-up per sample; red reflectance tracks turbidity iff `signal`."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in field.itertuples():
        red = 0.04 + 0.006 * (r.turbidity_ntu - 9) if signal else rng.uniform(0.06, 0.14)
        d = {"sample_id": r.sample_id, "scene_id": f"S{r.sample_id}", "platform": "sentinel-2a",
             "level": "L2A", "scene_datetime": f"2026-04-{24 if r.sample_id % 3 else 27}T09:37:00+00:00",
             "dt_days": -2, "qc_pass": True, "selected": True, "qc_reason": ""}
        vals = {"blue": 0.07, "green": red * 1.2, "red": red, "rededge1": red * 0.6,
                "nir": red * 0.4, "swir16": red * 0.7}
        for b in BANDS:
            d[f"{b}_median"] = vals[b] + rng.normal(0, 1e-4)
            d[f"{b}_cv"], d[f"{b}_n_valid"] = 0.02, 9
        d["mndwi_median"] = 0.2
        rows.append(d)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def field():
    return build()


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    c["n_perm"] = 1500
    return c


def test_dataset_is_one_row_per_sample(field):
    ds = build_dataset(field, synthetic_matchups(field, True))
    assert len(ds) == 11 and ds["sample_id"].is_unique


def test_dataset_rejects_two_selected_rows(field):
    m = synthetic_matchups(field, True)
    m = pd.concat([m, m.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        build_dataset(field, m)


def test_planted_signal_is_recovered(field, cfg):
    res = run_benchmark(field, synthetic_matchups(field, True), cfg)
    s = res["summary"]
    row = s[(s.scenario == "all") & (s.approach == "fixed_loo:red")].iloc[0]
    assert row["skill_vs_mean"] > 0.5 and row["rho"] > 0.9
    screen = res["feature_screen"]
    assert screen[(screen.scenario == "all") & (screen.feature == "red")]["p_perm"].iloc[0] < 0.01


def test_no_signal_gives_no_skill(field, cfg):
    skills = []
    for seed in range(8):
        res = run_benchmark(field, synthetic_matchups(field, False, seed), cfg)
        s = res["summary"]
        skills.append(s[(s.scenario == "all") & (s.approach == "nested_selection_loo")]
                      ["skill_vs_mean"].iloc[0])
    assert np.mean(skills) < 0.05


def test_scenarios_exclude_and_report_n(field, cfg):
    res = run_benchmark(field, synthetic_matchups(field, True), cfg)
    n = res["scenarios"].set_index("scenario")["n"].to_dict()
    assert n["all"] == 11 and n["drop_id1"] == 10
    n27 = int((pd.to_datetime(synthetic_matchups(field, True)["scene_datetime"]).dt.day == 27).sum())
    assert n["drop_2026-04-27_scene"] == 11 - n27
    assert n["drop_id1_and_2026-04-27_scene"] <= n["drop_id1"]


def test_scenario_below_min_n_is_skipped_not_run(field, cfg):
    c = dict(cfg)
    c["min_n"] = 11
    res = run_benchmark(field, synthetic_matchups(field, True), c)
    sc = res["scenarios"].set_index("scenario")
    assert bool(sc.loc["all", "ran"]) and not bool(sc.loc["drop_id1", "ran"])
    assert set(res["summary"]["scenario"]) == {"all"}


def test_chla_detection_separates_planted_signal(field, cfg):
    m = synthetic_matchups(field, True)
    detect = ~field.set_index("sample_id")["chla_at_floor"]
    for i, r in m.iterrows():
        m.loc[i, "nir_median"] = 0.01 if detect[r["sample_id"]] else 0.05
        m.loc[i, "red_median"] = 0.05
    res = run_benchmark(field, m, cfg)
    det = res["chla_detection"].set_index("feature")
    assert det.loc["nir_over_red", "n_at_floor"] == 6 and det.loc["nir_over_red", "n_detected"] == 5
    assert det.loc["nir_over_red", "auc"] == pytest.approx(0.0)   # detected = LOWER nir/red
    ok = det["p_perm"].notna()
    assert (det.loc[ok, "p_holm"] >= det.loc[ok, "p_perm"]).all()   # Holm never lowers a p-value


def test_missing_band_skips_feature_with_reason(field):
    m = synthetic_matchups(field, True).drop(columns=["rededge1_median"])
    feats, skipped = compute_features(
        build_dataset(field, m), ["red", "ndci"],
        {"dogliotti2015": {}})
    assert "ndci" in skipped and "missing columns" in skipped["ndci"]
    assert list(feats.columns) == ["red"]


def test_outputs_and_provenance(field, cfg, tmp_path):
    res = run_benchmark(field, synthetic_matchups(field, True), cfg)
    paths = write_outputs(res, tmp_path)
    names = {p.name for p in paths}
    assert {"summary.csv", "provenance.json", "scenarios.csv", "dataset.csv"} <= names
    prov = res["_meta"].iloc[0]
    assert prov["published_coefficients_verified"] in (False, np.False_)
    assert len(prov["dataset_sha256"]) == 64 and prov["seed"] == cfg["seed"]


def test_results_are_reproducible_for_fixed_seed(field, cfg):
    m = synthetic_matchups(field, True)
    a = run_benchmark(field, m, cfg)["feature_screen"]["p_perm"].tolist()
    b = run_benchmark(field, m, cfg)["feature_screen"]["p_perm"].tolist()
    assert a == b


def test_repeatability_same_date_vs_different_date():
    base = {"qc_pass": True}
    rows = []
    for sid in (1, 2):
        for scene, dt, red in (("A", "2026-04-24T09:00:00", 0.100), ("B", "2026-04-24T09:00:00", 0.101),
                               ("C", "2026-04-27T09:00:00", 0.150)):
            d = {**base, "sample_id": sid, "scene_id": f"{scene}{sid}", "scene_datetime": dt}
            for b in BANDS:
                d[f"{b}_median"] = red
            rows.append(d)
    pairs = repeatability(pd.DataFrame(rows), BANDS)
    assert len(pairs) == 6 and int(pairs["same_date"].sum()) == 2
    summ = repeatability_summary(pairs, BANDS).set_index("same_date")
    assert summ.loc[True, "median_reldiff_red"] < 0.02 < summ.loc[False, "median_reldiff_red"]
    assert summ.loc[False, "n_pairs"] == 4


def test_repeatability_ignores_failed_qc_rows():
    rows = [{"qc_pass": ok, "sample_id": 1, "scene_id": s, "scene_datetime": dt,
             **{f"{b}_median": 0.1 for b in BANDS}}
            for s, dt, ok in (("A", "2026-04-24T09:00:00", True),
                              ("B", "2026-04-24T09:00:00", False))]
    assert repeatability(pd.DataFrame(rows), BANDS).empty
