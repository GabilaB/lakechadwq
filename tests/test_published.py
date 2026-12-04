import numpy as np
import pytest

from lakechadwq.benchmark.published import (
    dogliotti_nir,
    dogliotti_red,
    dogliotti_switch,
    load_published,
)

P = load_published()["dogliotti2015"]


def test_coefficients_are_flagged_unverified():
    # Guard: flipping this to true is a deliberate act after checking the source paper.
    assert P["verified"] is False


def test_single_band_term_hand_computed():
    rho = 0.05
    expected = P["red"]["A"] * rho / (1 - rho / P["red"]["C"])
    assert dogliotti_red(rho, P) == pytest.approx(expected)


def test_term_is_nan_beyond_asymptote():
    assert np.isnan(dogliotti_red(P["red"]["C"] + 0.01, P))
    assert np.isnan(dogliotti_nir(P["nir"]["C"] + 0.01, P))


def test_switch_uses_red_when_clear_and_nir_when_turbid():
    clear = dogliotti_switch(0.02, 0.01, P)
    assert clear == pytest.approx(dogliotti_red(0.02, P))
    turbid = dogliotti_switch(0.09, 0.05, P)
    assert turbid == pytest.approx(dogliotti_nir(0.05, P))


def test_switch_blends_between_thresholds_and_is_monotone_in_red():
    mid = dogliotti_switch(0.06, 0.03, P)
    lo, hi = dogliotti_red(0.06, P), dogliotti_nir(0.03, P)
    assert min(lo, hi) - 1e-9 <= mid <= max(lo, hi) + 1e-9
    reds = np.linspace(0.01, 0.04, 6)
    assert (np.diff(dogliotti_red(reds, P)) > 0).all()


def test_scalar_in_gives_python_float_out():
    assert isinstance(dogliotti_switch(0.02, 0.01, P), float)
    assert isinstance(dogliotti_red(0.02, P), float)
    assert dogliotti_red(np.array([0.02, 0.03]), P).shape == (2,)
