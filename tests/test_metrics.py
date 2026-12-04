import numpy as np
import pytest

from lakechadwq.benchmark.metrics import (
    auc_perm_p,
    bias,
    holm_adjust,
    mae,
    mape_pct,
    rmse,
    spearman_perm_p,
    summarize,
)

OBS = np.array([10.0, 12.0, 14.0, 16.0])


def test_basic_errors_hand_computed():
    pred = np.array([11.0, 11.0, 15.0, 17.0])          # errors +1 -1 +1 +1
    assert rmse(OBS, pred) == pytest.approx(1.0)
    assert mae(OBS, pred) == pytest.approx(1.0)
    assert bias(OBS, pred) == pytest.approx(0.5)


def test_mape_hand_computed_and_zero_guard():
    assert mape_pct([10.0, 20.0], [11.0, 18.0]) == pytest.approx(10.0)
    assert np.isnan(mape_pct([0.0, 1.0], [1.0, 1.0]))


def test_perfect_prediction_summary():
    s = summarize(OBS, OBS.copy())
    assert s["rmse"] == 0 and s["r2"] == pytest.approx(1.0) and s["r"] == pytest.approx(1.0)


def test_skill_zero_for_mean_and_negative_for_worse():
    mean_pred = np.full(4, OBS.mean())
    assert summarize(OBS, mean_pred, baseline_pred=mean_pred)["skill_vs_mean"] == pytest.approx(0)
    worse = OBS[::-1]
    assert summarize(OBS, worse, baseline_pred=mean_pred)["skill_vs_mean"] < 0


def test_constant_prediction_gives_nan_correlation_not_error():
    assert np.isnan(summarize(OBS, np.full(4, 5.0))["r"])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        rmse([1, 2, 3], [1, 2])


def test_spearman_perm_detects_monotone_and_not_noise():
    rng = np.random.default_rng(0)
    x = np.arange(12.0)
    rho, p = spearman_perm_p(x, x * 2 + 1, 5000, rng)
    assert rho == pytest.approx(1.0) and p < 0.001
    y = rng.permutation(x)
    _, p_noise = spearman_perm_p(x, y, 5000, np.random.default_rng(1))
    assert p_noise > 0.01


def test_spearman_perm_p_is_never_zero():
    rng = np.random.default_rng(0)
    x = np.arange(8.0)
    assert spearman_perm_p(x, x, 2000, rng)[1] >= 1 / 2001


def test_spearman_perm_is_seed_reproducible():
    x, y = np.arange(9.0), np.array([3.0, 1, 4, 1.5, 5, 9, 2, 6, 5.5])
    a = spearman_perm_p(x, y, 3000, np.random.default_rng(7))
    b = spearman_perm_p(x, y, 3000, np.random.default_rng(7))
    assert a == b


def test_auc_perfect_and_inverted():
    score = np.arange(12.0)
    lab = score >= 6
    auc, p = auc_perm_p(score, lab, 5000, np.random.default_rng(0))
    assert auc == pytest.approx(1.0) and p < 0.01
    auc_inv, _ = auc_perm_p(-score, lab, 100, np.random.default_rng(0))
    assert auc_inv == pytest.approx(0.0)


def test_auc_p_floor_matches_exact_permutation_for_3_vs_3():
    """With 3 vs 3 the smallest possible two-sided p is exactly 2/20 = 0.10, so no result can
    be 'significant' at 0.05. The Monte Carlo estimate must respect that floor."""
    score = np.array([1.0, 2, 3, 10, 11, 12])
    lab = np.array([False, False, False, True, True, True])
    _, p = auc_perm_p(score, lab, 40000, np.random.default_rng(0))
    assert p == pytest.approx(0.10, abs=0.01)


def test_auc_degenerate_labels_return_nan():
    auc, p = auc_perm_p([1.0, 2.0], [True, True], 100, np.random.default_rng(0))
    assert np.isnan(auc) and np.isnan(p)


def test_holm_known_values_and_monotone():
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert adj.tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(holm_adjust([0.5, float("nan")])[1])
    assert (holm_adjust([0.2, 0.001, 0.05]) >= np.array([0.2, 0.001, 0.05])).all()
