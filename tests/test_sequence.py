import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gridload.backtest import month_folds
from gridload.gbm_features import forecast_origin, origin_load_features
from gridload.sequence import SequenceMLP, build_day_windows, rolling_sequence_predict, slots_to_hours

TZ = "America/New_York"


def frame(start="2026-09-20", end="2026-11-20", seed=0):
    """Synthetic hourly load with a daily cycle, a weekly dip and a temperature term."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ),
                        freq="1h", inclusive="left").tz_convert("UTC")
    local = idx.tz_convert(TZ)
    n = len(idx)
    temp = 55 + 10 * np.sin(np.arange(n) / (24 * 4.1)) + 5 * np.sin((local.hour - 9) / 24 * 2 * np.pi)
    load = (5000 + 700 * np.sin((local.hour - 8) / 24 * 2 * np.pi) - 400 * (local.day_of_week >= 5)
            + 25 * np.abs(temp - 60) + rng.normal(0, 20, n))
    return pd.DataFrame({"load_mw": load, "temp_f": temp, "dew_point_2m": temp - 8}, index=idx)


def test_window_shapes_and_names():
    df = frame()
    w = build_day_windows(df, 1)
    assert w.X.shape[0] == w.Y.shape[0] == len(w.days) == len(w.level)
    assert w.Y.shape[1] == 24 and w.X.shape[1] == len(w.feature_names)
    # first usable day needs 7 full days of history
    assert w.days[0] == dt.date(2026, 9, 27)
    assert np.isfinite(w.X).all()


@pytest.mark.parametrize("lead", [1, 2])
def test_no_future_load_in_inputs(lead):
    df = frame()
    D = dt.date(2026, 10, 20)
    w0 = build_day_windows(df, lead)
    origin = (pd.Timestamp(D) - pd.Timedelta(days=lead - 1)).tz_localize(TZ).tz_convert("UTC")
    df2 = df.copy()
    df2.loc[df2.index >= origin, "load_mw"] *= 3.0
    w1 = build_day_windows(df2, lead)
    i0, i1 = w0.days.index(D), w1.days.index(D)
    np.testing.assert_allclose(w0.X[i0], w1.X[i1])
    # ...but the target does change
    assert not np.allclose(w0.Y[i0], w1.Y[i1])


def test_lead2_history_ends_a_day_earlier():
    df = frame()
    w1, w2 = build_day_windows(df, 1), build_day_windows(df, 2)
    D = dt.date(2026, 10, 20)
    lvl1 = w1.level[w1.days.index(D)]
    lvl2 = w2.level[w2.days.index(D)]
    prev = df.loc[df.index.tz_convert(TZ).date == dt.date(2026, 10, 19), "load_mw"]
    prev2 = df.loc[df.index.tz_convert(TZ).date == dt.date(2026, 10, 18), "load_mw"]
    assert lvl1 == pytest.approx(np.log(prev).mean())
    assert lvl2 == pytest.approx(np.log(prev2).mean())


def test_dst_days_map_to_24_slots():
    df = frame("2026-10-20", "2026-11-10")
    w = build_day_windows(df, 1)
    fb = dt.date(2026, 11, 1)  # 25-hour day
    i = w.days.index(fb)
    assert np.isfinite(w.Y[i]).all()
    hours = df.index[df.index.tz_convert(TZ).date == fb]
    assert len(hours) == 25
    pred = np.arange(24, dtype=float)[None, :]
    s = slots_to_hours([fb], pred, hours)
    assert s.notna().all()
    assert (s.to_numpy() == hours.tz_convert(TZ).hour).all()   # both 01:00 hours -> slot 1


def test_spring_forward_target_is_interpolated():
    df = frame("2026-02-25", "2026-03-15")
    w = build_day_windows(df, 1)
    i = w.days.index(dt.date(2026, 3, 8))  # 23-hour day, no 02:00
    assert np.isfinite(w.Y[i]).all()
    assert w.Y[i, 2] == pytest.approx(0.5 * (w.Y[i, 1] + w.Y[i, 3]))


def test_mlp_beats_same_hour_yesterday_on_synthetic():
    df = frame("2026-06-01", "2026-11-01", seed=3)
    w = build_day_windows(df, 1)
    folds = month_folds(df.index, "2026-10-01", "2026-10-31")
    p = rolling_sequence_predict(w, folds, df.index, lambda: SequenceMLP(hidden=(16,), seeds=(0,)))
    y = df["load_mw"].reindex(p.index)
    naive = df["load_mw"].shift(freq=pd.Timedelta(hours=24)).reindex(p.index)
    assert p.notna().all()
    mlp = float(np.mean(np.abs(y - p) / y))
    nv = float(np.mean(np.abs(y - naive) / y))
    assert mlp < 0.6 * nv


class Spy:
    calls = []

    def fit(self, X, Y):
        Spy.calls.append(len(X))
        return self

    def predict(self, X):
        return np.zeros((len(X), 24))


def test_rolling_sequence_trains_only_on_finished_days():
    df = frame("2026-08-01", "2026-11-01")
    w = build_day_windows(df, 1)
    folds = month_folds(df.index, "2026-09-01", "2026-10-31")
    Spy.calls = []
    rolling_sequence_predict(w, folds, df.index, Spy)
    first_day = w.days[0]
    assert Spy.calls == [(dt.date(2026, 9, 1) - first_day).days, (dt.date(2026, 10, 1) - first_day).days]


def test_origin_load_features_are_last_observed_hours():
    df = frame("2026-10-01", "2026-10-05")
    y = df["load_mw"]
    o = forecast_origin(df.index, 1)
    f = origin_load_features(y, o, hours=(1, 3))
    day = df.index.tz_convert(TZ).date == dt.date(2026, 10, 3)
    assert f.loc[day, "load_origin-1h"].nunique() == 1
    last = y[df.index.tz_convert(TZ).date == dt.date(2026, 10, 2)].iloc[-1]
    assert f.loc[day, "load_origin-1h"].iloc[0] == last
    assert f.loc[day, "load_origin-3h"].iloc[0] == y[df.index.tz_convert(TZ).date == dt.date(2026, 10, 2)].iloc[-3]
