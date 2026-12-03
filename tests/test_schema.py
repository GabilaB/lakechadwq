import pandas as pd
import pytest

from lakechadwq.ingest import build
from lakechadwq.schema import ContractError, validate_table


@pytest.fixture()
def good():
    return build()


def test_locked_inventory_passes(good):
    assert len(good) == 11 and good["sample_id"].is_unique


def test_collection_dates_are_april_2026(good):
    d = pd.to_datetime(good["collection_date"])
    assert d.min() == pd.Timestamp("2026-04-25") and d.max() == pd.Timestamp("2026-04-27")


def test_censored_chla_flag(good):
    assert int(good["chla_at_floor"].sum()) == 6
    assert (good.loc[good["chla_at_floor"], "chla_ugl"] == 0.27).all()


def test_holding_time(good):
    assert good["holding_days"].between(13, 15).all()


def test_rejects_swapped_coordinates(good):
    bad = good.copy()
    bad.loc[0, ["lon", "lat"]] = [bad.loc[0, "lat"], bad.loc[0, "lon"]]
    with pytest.raises(ContractError):
        validate_table(bad)


def test_rejects_wrong_month(good):
    bad = good.copy()
    bad.loc[0, "collection_date"] = pd.Timestamp("2026-05-26").date()
    with pytest.raises(ContractError):
        validate_table(bad)


def test_rejects_duplicate_id(good):
    bad = good.copy()
    bad.loc[1, "sample_id"] = bad.loc[0, "sample_id"]
    with pytest.raises(ContractError):
        validate_table(bad)


def test_rejects_negative_turbidity(good):
    bad = good.copy()
    bad.loc[0, "turbidity_ntu"] = -1.0
    with pytest.raises(ContractError):
        validate_table(bad)


def test_rejects_inconsistent_floor_flag(good):
    bad = good.copy()
    bad.loc[2, "chla_at_floor"] = False
    with pytest.raises(ContractError):
        validate_table(bad)


GEE_SCRIPT_COORDS = {
    1: (15.0597844, 12.06155171), 2: (15.03533196, 12.0822922), 3: (15.02671438, 12.1136663),
    4: (14.99957818, 12.12083701), 5: (14.96529122, 12.0966351), 6: (14.93375456, 12.11976141),
    7: (14.91158964, 12.14556426), 8: (14.55750051, 12.7754952), 9: (14.90706564, 12.3894825),
    10: (14.85167675, 12.53510956), 11: (14.55754809, 12.82156231),
}


def test_coordinates_pinned_to_field_gps(good):
    """Coordinates are authoritative from the GEE site script; an earlier transcription of IDs
    7-11 was wrong. This pins them so a silent change fails CI."""
    for r in good.itertuples():
        lon, lat = GEE_SCRIPT_COORDS[r.sample_id]
        assert abs(r.lon - lon) < 1e-8 and abs(r.lat - lat) < 1e-8, r.sample_id


def test_lake_pool_points_accepted(good):
    pool = good[good["sample_id"].isin([8, 11])]
    assert (pool["lon"] < 14.6).all() and (pool["lat"] > 12.7).all()
