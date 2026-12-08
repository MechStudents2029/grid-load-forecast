import numpy as np
import pandas as pd
import pytest

from gridload.backtest import daily_peak_errors, month_folds, rolling_origin_predict, summarize
from gridload.gbm import GBMLoadModel
from gridload.gbm_features import build_features

TZ = "America/New_York"


def test_month_folds_cover_span_without_gaps():
    idx = pd.date_range("2025-11-01", "2026-12-01", freq="1h", tz="UTC")
    f = month_folds(idx, "2025-12-01", "2026-11-30")
    assert len(f) == 12
    assert f[0][0] == pd.Timestamp("2025-12-01", tz=TZ)
    assert f[-1][1] == pd.Timestamp("2026-12-01", tz=TZ)
    assert all(a[1] == b[0] for a, b in zip(f[:-1], f[1:]))
    # March fold crosses spring-forward: 31 days minus one hour
    mar = [x for x in f if x[0] == pd.Timestamp("2026-03-01", tz=TZ)][0]
    assert (mar[1] - mar[0]) == pd.Timedelta(hours=31 * 24 - 1)


class SpyModel:
    seen = []

    def fit(self, X, y):
        SpyModel.seen.append(X.index.max())
        self.mean = y.mean()
        return self

    def predict(self, X):
        return pd.Series(self.mean, index=X.index)


def test_rolling_origin_trains_only_on_the_past():
    idx = pd.date_range(pd.Timestamp("2026-01-01", tz=TZ), periods=24 * 120, freq="1h").tz_convert("UTC")
    X = pd.DataFrame({"a": np.arange(len(idx))}, index=idx)
    y = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    folds = month_folds(idx, "2026-03-01", "2026-04-30")
    SpyModel.seen = []
    p = rolling_origin_predict(X, y, folds, SpyModel)
    assert len(SpyModel.seen) == 2
    for (a, _), last_train in zip(folds, SpyModel.seen):
        assert last_train < a
    assert p.index.min() == folds[0][0] and p.index.is_monotonic_increasing


def test_daily_peak_errors_hand_example():
    idx = pd.date_range(pd.Timestamp("2026-07-01", tz=TZ), periods=48, freq="1h").tz_convert("UTC")
    y = pd.Series(100.0, index=idx)
    y.iloc[17] = 200.0          # day 1 peak at 17:00 local
    y.iloc[24 + 15] = 300.0     # day 2 peak at 15:00 local
    p = y.copy()
    p.iloc[17] = 180.0          # under by 20 (10%), same hour
    p.iloc[24 + 15] = 100.0
    p.iloc[24 + 16] = 330.0     # over by 30 (10%), wrong hour
    pk = daily_peak_errors(y, p)
    assert pk["peak_error_mw"].tolist() == [-20.0, 30.0]
    assert pk["peak_ape_%"].tolist() == pytest.approx([10.0, 10.0])
    assert pk["peak_hour_hit"].tolist() == [1.0, 0.0]
    s = summarize(y, p, pd.Series(False, index=idx), top_k=1)
    assert s["top1_peak_days_MAPE_%"] == 10.0 and s["top1_peak_days_bias_MW"] == 30.0
    assert s["hot_day_MAPE_%"] is None


def test_gbm_learns_synthetic_temperature_response():
    """Load = base + daily cycle + steep AC response above 75F. GBM with lagged
    load + weather should beat 'same hour yesterday' clearly on a held-out month."""
    rng = np.random.default_rng(1)
    idx = pd.date_range(pd.Timestamp("2026-04-01", tz=TZ), pd.Timestamp("2026-09-01", tz=TZ),
                        freq="1h", inclusive="left").tz_convert("UTC")
    n = len(idx)
    hour = idx.tz_convert(TZ).hour.to_numpy()
    day_temp = 75 + 12 * np.sin(np.arange(n) / (24 * 3.3)) + rng.normal(0, 1, n)
    temp = day_temp + 6 * np.sin((hour - 9) / 24 * 2 * np.pi)
    load = 5000 + 600 * np.sin((hour - 8) / 24 * 2 * np.pi) + 120 * np.maximum(0, temp - 75) \
        + rng.normal(0, 30, n)
    df = pd.DataFrame({"temp_f": temp, "load_mw": load}, index=idx)
    X = build_features(df, 1)
    y = df["load_mw"]
    folds = month_folds(idx, "2026-08-01", "2026-08-31")
    p = rolling_origin_predict(X, y, folds, lambda: GBMLoadModel(max_iter=150))
    yt = y.loc[p.index]
    naive = y.shift(freq=pd.Timedelta(hours=24)).reindex(p.index)
    gbm_mape = float(np.mean(np.abs(yt - p) / yt))
    naive_mape = float(np.nanmean(np.abs(yt - naive) / yt))
    assert gbm_mape < 0.6 * naive_mape
