import numpy as np
import pandas as pd
import pytest

from gridload.gbm_features import build_features, forecast_origin, horizon_hours, lag_feature

TZ = "America/New_York"


def frame(start="2026-10-01", end="2026-11-15", seed=0):
    lo = pd.Timestamp(start, tz=TZ).tz_convert("UTC")
    hi = pd.Timestamp(end, tz=TZ).tz_convert("UTC")
    idx = pd.date_range(lo, hi, freq="1h", tz="UTC", inclusive="left")
    rng = np.random.default_rng(seed)
    n = len(idx)
    df = pd.DataFrame(index=idx)
    df["ts_local"] = idx.tz_convert(TZ)
    df["temp_f"] = 60 + 10 * np.sin(np.arange(n) / 24 * 2 * np.pi) + rng.normal(0, 2, n)
    df["load_mw"] = 5000 + 800 * np.sin(np.arange(n) / 24 * 2 * np.pi) + rng.normal(0, 50, n)
    return df


def test_origin_is_local_midnight_across_dst():
    df = frame()
    o = forecast_origin(df.index, 1).tz_convert(TZ)
    assert (o.hour == 0).all() and (o.minute == 0).all()
    assert (o.date == df.index.tz_convert(TZ).date).all()
    o2 = forecast_origin(df.index, 2).tz_convert(TZ)
    assert (o2.hour == 0).all()
    assert ((pd.to_datetime(o.date) - pd.to_datetime(o2.date)).days == 1).all()


def test_horizon_hours_range_and_fall_back_day():
    df = frame()
    h = pd.Series(horizon_hours(df.index, 1), index=df["ts_local"].dt.date)
    assert h.min() == 1 and h.max() == 25           # 25-hour day on 2026-11-01
    assert h.groupby(level=0).max().loc[pd.Timestamp("2026-11-01").date()] == 25
    assert h.groupby(level=0).max().loc[pd.Timestamp("2026-10-15").date()] == 24
    h2 = horizon_hours(df.index, 2)
    assert h2.min() == 25


@pytest.mark.parametrize("lead", [1, 2])
def test_no_future_load_leaks_into_features(lead):
    """Scrambling every load value from a day's origin onward must not change
    that day's features."""
    df = frame()
    X = build_features(df, lead_days=lead)
    for day in ["2026-10-20", "2026-11-01", "2026-11-02"]:
        rows = df["ts_local"].dt.date == pd.Timestamp(day).date()
        origin = forecast_origin(df.index[rows], lead)[0]
        df2 = df.copy()
        df2.loc[df2.index >= origin, "load_mw"] = 1e9
        X2 = build_features(df2, lead_days=lead)
        pd.testing.assert_frame_equal(X.loc[rows], X2.loc[rows])


def test_lag24_masked_on_last_hour_of_fall_back_day():
    df = frame()
    X = build_features(df, lead_days=1)
    day = X[df["ts_local"].dt.date == pd.Timestamp("2026-11-01").date()]
    assert len(day) == 25
    # t - 24h for the 25th hour is 00:00 EDT on the same day -> unknown at origin
    assert np.isnan(day["load_lag24"].iloc[-1])
    assert day["load_lag24"].iloc[:-1].notna().all()


def test_lead_days_controls_available_lags():
    df = frame()
    c1 = set(build_features(df, 1).columns)
    c2 = set(build_features(df, 2).columns)
    assert "load_lag24" in c1 and "load_lag24" not in c2
    assert {"load_lag48", "load_lag168"} <= c2


def test_prevday_stats_match_previous_local_day():
    df = frame()
    X = build_features(df, 1)
    t = pd.Timestamp("2026-10-21 15:00", tz=TZ).tz_convert("UTC")
    prev = df[df["ts_local"].dt.date == pd.Timestamp("2026-10-20").date()]["load_mw"]
    assert X.loc[t, "prevday_load_max"] == pytest.approx(prev.max())
    assert X.loc[t, "prevday_load_mean"] == pytest.approx(prev.mean())


def test_lag_feature_shifts_by_time_not_rows():
    df = frame().drop(index=frame().index[100])  # a gap in the index
    origin = forecast_origin(df.index, 1)
    v = lag_feature(df["load_mw"], 24, origin)
    t = df.index[200]
    src = t - pd.Timedelta(hours=24)
    expected = df["load_mw"].get(src, np.nan)
    assert (np.isnan(v[t]) and np.isnan(expected)) or v[t] == expected
