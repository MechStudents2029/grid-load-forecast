import numpy as np
import pandas as pd
import pytest

from gridload.intervals import (conformal_band, conformal_level, coverage, cqr_band, interval_score,
                                pinball_loss, rolling_conformal_q)

TZ = "America/New_York"


def hours(days, start="2026-01-01"):
    return pd.date_range(pd.Timestamp(start, tz=TZ), periods=24 * days, freq="1h").tz_convert("UTC")


def test_pinball_loss_hand_values():
    # y above q: tau * d ; y below q: (1 - tau) * |d|
    assert pinball_loss([10.0], [8.0], 0.9) == pytest.approx(1.8)
    assert pinball_loss([10.0], [12.0], 0.9) == pytest.approx(0.2)
    assert pinball_loss([10.0, 10.0], [8.0, 12.0], 0.5) == pytest.approx(1.0)


def test_pinball_minimised_by_empirical_quantile():
    y = np.random.default_rng(0).normal(size=4000)
    grid = np.linspace(-2, 2, 401)
    best = grid[np.argmin([pinball_loss(y, np.full_like(y, g), 0.9) for g in grid])]
    assert best == pytest.approx(np.quantile(y, 0.9), abs=0.02)


def test_interval_score_and_coverage():
    y = np.array([5.0, 0.0, 12.0])
    lo, hi = np.full(3, 2.0), np.full(3, 10.0)
    assert coverage(y, lo, hi) == pytest.approx(1 / 3)
    # widths 8 each; misses: 2 below (2/0.2*2=20), 2 above (20)
    assert interval_score(y, lo, hi, 0.2) == pytest.approx((24 + 20 + 20) / 3)


def test_conformal_level():
    assert conformal_level(9, 0.2) == pytest.approx(8 / 9)
    assert conformal_level(90, 0.2) == pytest.approx(73 / 90)
    assert conformal_level(2, 0.2) == 1.0


def test_rolling_q_uses_only_previous_days():
    idx = hours(60)
    s = pd.Series(np.random.default_rng(1).random(len(idx)), index=idx)
    q0 = rolling_conformal_q(s, window_days=30, min_days=10)
    s2 = s.copy()
    cut = pd.Timestamp("2026-02-10", tz=TZ).tz_convert("UTC")
    s2[s2.index >= cut] = 100.0     # corrupt the future (and the target day itself)
    q1 = rolling_conformal_q(s2, window_days=30, min_days=10)
    before = idx < cut + pd.Timedelta(days=1)
    pd.testing.assert_series_equal(q0[before], q1[before])
    assert q0.iloc[: 24 * 10].isna().all() and q0.iloc[24 * 10:].notna().all()


def test_conformal_band_reaches_nominal_coverage_on_iid_noise():
    idx = hours(400)
    rng = np.random.default_rng(2)
    point = pd.Series(5000.0, index=idx)
    y = point * np.exp(rng.normal(0, 0.03, len(idx)))
    lo, hi = conformal_band(y, point, window_days=90, alpha=0.2)
    m = lo.notna()
    assert coverage(y[m], lo[m], hi[m]) == pytest.approx(0.8, abs=0.03)
    assert ((hi - lo)[m] > 0).all()


def test_cqr_widens_a_too_narrow_band():
    idx = hours(300)
    rng = np.random.default_rng(3)
    y = pd.Series(5000.0 * np.exp(rng.normal(0, 0.05, len(idx))), index=idx)
    lo, hi = pd.Series(4900.0, index=idx), pd.Series(5100.0, index=idx)   # ~±2%, far too narrow
    assert coverage(y, lo, hi) < 0.4
    clo, chi = cqr_band(y, lo, hi, window_days=90, alpha=0.2)
    m = clo.notna()
    assert coverage(y[m], clo[m], chi[m]) == pytest.approx(0.8, abs=0.04)
