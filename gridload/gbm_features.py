"""Leakage-safe feature table for day-ahead gradient boosting.

Forecast setup
--------------
Every target hour t belongs to a local (America/New_York) calendar day D.
The forecast for all hours of D is issued at a single *origin*

    origin(t) = local midnight starting day D  -  (lead_days - 1) days

so ``lead_days=1`` is "issued at 00:00, covering the next 24 h" (horizons
1-24 h) and ``lead_days=2`` is "issued at 00:00 the day before" (horizons
25-48 h, i.e. earlier than NYISO's ~05:00 day-ahead market close).

Load is only known for hours that *ended* by the origin. With hour-beginning
labels, y at hour s is observed iff s + 1h <= origin. A lag-k feature
y(t - k) is therefore set to NaN whenever t - k + 1h > origin -- this matters
on the 25-hour DST fall-back day, where t - 24h for the last hour still lies
inside day D. All lags are >= 24 * lead_days hours, so the mask only bites on
DST days. HistGradientBoosting handles NaN natively.

Weather at the target hour is taken from the reanalysis archive and treated
as a perfect forecast (same assumption as the Day 1 linear model).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import degree_hours
from .holidays import holiday_features

LOCAL_TZ = "America/New_York"
LOAD_LAGS_DAYS = (1, 2, 3, 7, 14)  # multiplied by 24 h; filtered by lead_days


def forecast_origin(ts_utc: pd.DatetimeIndex, lead_days: int = 1) -> pd.DatetimeIndex:
    """UTC forecast-origin instant for each target hour (see module docstring)."""
    local = ts_utc.tz_convert(LOCAL_TZ)
    midnight = local.normalize()  # tz-aware local midnight, DST-correct
    if lead_days > 1:
        midnight = (midnight.tz_localize(None) - pd.Timedelta(days=lead_days - 1)).tz_localize(LOCAL_TZ)
    return midnight.tz_convert("UTC")


def lag_feature(y: pd.Series, lag_hours: int, origin: pd.DatetimeIndex) -> pd.Series:
    """y(t - lag) by time (not row) shift, NaN where not yet observed at the origin."""
    v = y.shift(freq=pd.Timedelta(hours=lag_hours)).reindex(y.index)
    source_end = y.index - pd.Timedelta(hours=lag_hours) + pd.Timedelta(hours=1)
    v[np.asarray(source_end > origin)] = np.nan
    return v


def last_full_day_stats(y: pd.Series, origin: pd.DatetimeIndex) -> pd.DataFrame:
    """Mean / max / min load of the last complete local day before each origin."""
    local = y.index.tz_convert(LOCAL_TZ)
    day = pd.Series(local.date, index=y.index)
    daily = y.groupby(day.values).agg(["mean", "max", "min"])
    prev_day = (origin.tz_convert(LOCAL_TZ).normalize() - pd.Timedelta(hours=12)).date
    out = daily.reindex(prev_day)
    out.index = y.index
    out.columns = ["prevday_load_mean", "prevday_load_max", "prevday_load_min"]
    return out


def build_features(df: pd.DataFrame, lead_days: int = 1) -> pd.DataFrame:
    """Feature matrix for every row of ``df`` (UTC-indexed, columns load_mw,
    temp_f and optionally relative_humidity_2m, dew_point_2m)."""
    if lead_days < 1:
        raise ValueError("lead_days must be >= 1")
    idx = df.index
    local = idx.tz_convert(LOCAL_TZ)
    origin = forecast_origin(idx, lead_days)
    y = df["load_mw"].astype(float)
    temp = df["temp_f"].astype(float)

    X = pd.DataFrame(index=idx)
    # calendar (local time)
    X["hour"] = local.hour
    X["dow"] = local.day_of_week
    X["month"] = local.month
    X["doy"] = local.day_of_year
    X["is_weekend"] = (local.day_of_week >= 5).astype(float)
    hol = holiday_features(local.date)
    hol.index = idx
    X = X.join(hol)
    X["is_offday"] = ((X["is_weekend"] + X["hol_major"] + X["hol_minor"]) > 0).astype(float)

    # weather at the target hour + recent history (weather treated as forecast)
    hdd, cdd = degree_hours(temp.to_numpy())
    X["temp_f"] = temp
    X["hdd"] = hdd
    X["cdd"] = cdd
    for col in ("dew_point_2m", "relative_humidity_2m"):
        if col in df:
            X[col] = df[col].astype(float)
    ts = temp.shift(freq=pd.Timedelta(hours=1))
    X["temp_lag1"] = ts.reindex(idx)
    X["temp_lag3"] = temp.shift(freq=pd.Timedelta(hours=3)).reindex(idx)
    X["temp_lag24"] = temp.shift(freq=pd.Timedelta(hours=24)).reindex(idx)
    X["temp_mean_24h"] = temp.rolling("24h").mean()
    X["temp_mean_72h"] = temp.rolling("72h").mean()
    day_key = pd.Series(local.date, index=idx)
    X["temp_day_max"] = temp.groupby(day_key.values).transform("max").to_numpy()
    X["temp_day_min"] = temp.groupby(day_key.values).transform("min").to_numpy()

    # load lags available at the origin
    for d in LOAD_LAGS_DAYS:
        if d >= lead_days:
            X[f"load_lag{24 * d}"] = lag_feature(y, 24 * d, origin)
    X = X.join(last_full_day_stats(y, origin))
    return X


def horizon_hours(ts_utc: pd.DatetimeIndex, lead_days: int = 1) -> np.ndarray:
    """Hours from the forecast origin to the *end* of each target hour (1-based)."""
    origin = forecast_origin(ts_utc, lead_days)
    return np.asarray((ts_utc - origin) / pd.Timedelta(hours=1)).astype(int) + 1


def origin_load_features(y: pd.Series, origin: pd.DatetimeIndex, hours=(1, 2, 3, 6, 12)) -> pd.DataFrame:
    """Load in the last hours *before the origin*, y(origin - k h), for every target row.

    Unlike ``lag_feature`` (fixed lag from the target hour), these columns are
    the same for all 24 hours of a forecast day: the most recent observations
    available when the forecast is issued. Day 2's GBM did not use them; Day 3
    adds them as an ablation so the GBM sees the same recent history as the
    sequence model.
    """
    out = pd.DataFrame(index=y.index)
    for k in hours:
        src = origin - pd.Timedelta(hours=k)
        out[f"load_origin-{k}h"] = y.reindex(src).to_numpy()
    return out
