import pandas as pd
import pytest

from lakechadwq.ingest import build
from lakechadwq.schema import ContractError, validate_table


@pytest.fixture()
def good():
    return build()


def test_locked_inventory_passes(good):
    assert len(good) == 11
    assert good["sample_id"].is_unique


def test_collection_dates_are_april_2026(good):
    d = pd.to_datetime(good["collection_date"])
    assert d.min() == pd.Timestamp("2026-04-25") and d.max() == pd.Timestamp("2026-04-27")


def test_censored_chla_flag(good):
    assert int(good["chla_at_floor"].sum()) == 6
    assert (good.loc[good["chla_at_floor"], "chla_ugl"] == 0.27).all()


def test_holding_time_is_two_to_three_weeks(good):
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
