import numpy as np
import pandas as pd
import pytest

from lakechadwq.benchmark.loo import fit_line, loo_linear, loo_mean, nested_loo


def test_loo_recovers_exact_line_with_zero_error():
    x = np.arange(1.0, 9.0)
    pred = loo_linear(x, 3.0 * x + 2.0)
    assert np.allclose(pred, 3.0 * x + 2.0)


def test_loo_prediction_never_uses_the_held_out_point():
    """Corrupting y[i] must not change the prediction for i."""
    rng = np.random.default_rng(0)
    x = np.arange(10.0)
    y = x + rng.normal(0, 0.5, 10)
    base = loo_linear(x, y)
    y2 = y.copy()
    y2[4] += 1000.0
    assert loo_linear(x, y2)[4] == pytest.approx(base[4])
    assert loo_linear(x, y2)[3] != pytest.approx(base[3])


def test_loo_mean_matches_definition():
    y = np.array([1.0, 2.0, 3.0, 10.0])
    assert loo_mean(y).tolist() == pytest.approx([5.0, 14 / 3, 13 / 3, 2.0])


def test_loo_rejects_nan_and_tiny_samples():
    with pytest.raises(ValueError):
        loo_linear([1.0, 2.0, float("nan"), 4.0], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        loo_linear([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])


def test_fit_line_known():
    s, i = fit_line(np.array([0.0, 1, 2]), np.array([1.0, 3, 5]))
    assert (round(s, 9), round(i, 9)) == (2.0, 1.0)


def test_nested_selection_picks_informative_predictor():
    rng = np.random.default_rng(3)
    n = 14
    signal = rng.normal(size=n)
    y = 5 * signal + rng.normal(0, 0.1, n)
    feats = pd.DataFrame({"signal": signal, "noise1": rng.normal(size=n),
                          "noise2": rng.normal(size=n)})
    pred, chosen = nested_loo(feats, y, ["noise1", "signal", "noise2"])
    assert chosen.count("signal") == n
    assert np.sqrt(np.mean((pred - y) ** 2)) < 0.6


def test_nested_selection_is_honest_on_pure_noise():
    """With no signal, selecting the 'best' of many noise predictors must not beat the baseline.
    This is the leakage guard: a non-nested selection would look skilful here."""
    rng = np.random.default_rng(11)
    n, k, trials = 11, 6, 40
    skills = []
    for _ in range(trials):
        y = rng.normal(size=n)
        feats = pd.DataFrame(rng.normal(size=(n, k)), columns=[f"f{j}" for j in range(k)])
        pred, _ = nested_loo(feats, y, list(feats.columns))
        base = loo_mean(y)
        skills.append(1 - np.sum((pred - y) ** 2) / np.sum((base - y) ** 2))
    assert np.mean(skills) < 0.02


def test_fit_line_stable_for_tiny_range_predictor():
    x = 0.05 + 1e-3 * np.arange(10.0)             # reflectance-like: range 0.009
    y = 400.0 * x + 3.0
    s, i = fit_line(x, y)
    assert s == pytest.approx(400.0, rel=1e-6) and i == pytest.approx(3.0, rel=1e-6)


def test_fit_line_zero_variance_predictor_gives_mean():
    s, i = fit_line(np.full(5, 0.07), np.array([1.0, 2, 3, 4, 5]))
    assert s == 0.0 and i == pytest.approx(3.0)
