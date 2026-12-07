import numpy as np
import pandas as pd
import pytest

from gridload.baselines import LinearTempModel, naive_at_horizon, seasonal_naive
from gridload.features import degree_hours, design_matrix


def hourly_series(n=24 * 21):
    idx = pd.date_range("2026-01-05", periods=n, freq="1h", tz="UTC")
    return pd.Series(np.arange(n, dtype=float), index=idx)


def test_seasonal_naive_daily_and_weekly():
    y = hourly_series()
    d = seasonal_naive(y, 24)
    w = seasonal_naive(y, 168)
    assert d.iloc[:24].isna().all() and w.iloc[:168].isna().all()
    assert d.iloc[30] == y.iloc[6]
    assert w.iloc[200] == y.iloc[32]


def test_seasonal_naive_respects_time_gaps():
    y = hourly_series().drop(hourly_series().index[10])
    d = seasonal_naive(y, 24)
    target = y.index[0] + pd.Timedelta(hours=34)
    assert np.isnan(d[target])  # t-24h is the dropped hour, not a shifted row
    target2 = y.index[0] + pd.Timedelta(hours=35)
    assert d[target2] == 11.0


@pytest.mark.parametrize("h,lag", [(1, 24), (24, 24), (25, 48), (48, 48), (168, 168)])
def test_naive_at_horizon_lags(h, lag):
    y = hourly_series()
    np.testing.assert_array_equal(naive_at_horizon(y, 24, h).to_numpy(),
                                  seasonal_naive(y, lag).to_numpy())


def test_degree_hours():
    hdd, cdd = degree_hours([50, 65, 80])
    assert hdd.tolist() == [15, 0, 0]
    assert cdd.tolist() == [0, 0, 15]


def make_frame(n=24 * 28, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-06-01", periods=n, freq="1h", tz="UTC")
    df = pd.DataFrame(index=idx)
    df["ts_local"] = idx.tz_convert("America/New_York")
    df["temp_f"] = 65 + 20 * np.sin(np.arange(n) / 9.0) + rng.normal(0, 3, n)
    return df


def test_linear_model_recovers_known_coefficients():
    df = make_frame()
    X = design_matrix(df)
    beta = np.zeros(X.shape[1])
    beta[0] = 5000
    cols = list(X.columns)
    beta[cols.index("cdd")] = 40
    beta[cols.index("hdd")] = 15
    beta[cols.index("hour_17")] = 300
    y = pd.Series(X.to_numpy() @ beta, index=df.index)
    m = LinearTempModel().fit(df, y)
    np.testing.assert_allclose(m.beta_, beta, atol=1e-6)
    np.testing.assert_allclose(m.predict(df).to_numpy(), y.to_numpy(), atol=1e-6)


def test_design_matrix_uses_local_hour():
    df = make_frame(48)
    X = design_matrix(df)
    first_local_hour = df["ts_local"].iloc[0].hour  # 2026-06-01 00:00Z -> 20:00 EDT
    assert first_local_hour == 20
    assert X["hour_20"].iloc[0] == 1.0
    assert X.shape[1] == 1 + 23 + 6 + 23 + 5
