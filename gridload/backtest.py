"""Rolling-origin (expanding-window) backtest and day-level error summaries."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .metrics import mae, mape

LOCAL_TZ = "America/New_York"


def month_folds(index: pd.DatetimeIndex, test_start: str, test_end: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive local-calendar-month [start, end) windows (as UTC) covering the test span."""
    s = pd.Timestamp(test_start)
    e = pd.Timestamp(test_end) + pd.Timedelta(days=1)
    starts = pd.date_range(s, e, freq="MS", inclusive="left")
    if len(starts) == 0 or starts[0] != s:
        starts = starts.insert(0, s)
    bounds = list(starts) + [e]
    return [(pd.Timestamp(a, tz=LOCAL_TZ).tz_convert("UTC"), pd.Timestamp(b, tz=LOCAL_TZ).tz_convert("UTC"))
            for a, b in zip(bounds[:-1], bounds[1:])]


def rolling_origin_predict(X: pd.DataFrame, y: pd.Series, folds,
                           make_model: Callable[[], object]) -> pd.Series:
    """For each fold [a, b): fit a fresh model on every row with index < a
    (expanding window), predict rows in [a, b). Training never sees the fold
    or anything after it; within a fold, lag features are already masked to
    what is known at each day's forecast origin."""
    out = []
    for a, b in folds:
        tr = X.index < a
        te = (X.index >= a) & (X.index < b)
        if not te.any():
            continue
        model = make_model().fit(X.loc[tr], y.loc[tr])
        out.append(model.predict(X.loc[te]))
    return pd.concat(out).sort_index()


def daily_peak_errors(y: pd.Series, p: pd.Series) -> pd.DataFrame:
    """Per local day: actual peak, forecast peak, signed error (MW) and
    absolute percentage error of the peak magnitude, and whether the
    forecast peak hour matches the actual peak hour."""
    m = y.notna() & p.notna()
    y, p = y[m], p[m]
    local = y.index.tz_convert(LOCAL_TZ)
    day = local.date
    df = pd.DataFrame({"y": y.to_numpy(), "p": p.to_numpy(), "hour": local.hour, "day": day})
    g = df.groupby("day")
    out = pd.DataFrame({
        "actual_peak_mw": g["y"].max(),
        "forecast_peak_mw": g["p"].max(),
        "actual_peak_hour": g.apply(lambda d: int(d.loc[d["y"].idxmax(), "hour"]), include_groups=False),
        "forecast_peak_hour": g.apply(lambda d: int(d.loc[d["p"].idxmax(), "hour"]), include_groups=False),
    })
    out["peak_error_mw"] = out["forecast_peak_mw"] - out["actual_peak_mw"]
    out["peak_ape_%"] = 100 * out["peak_error_mw"].abs() / out["actual_peak_mw"]
    out["peak_hour_hit"] = (out["actual_peak_hour"] == out["forecast_peak_hour"]).astype(float)
    return out


def summarize(y: pd.Series, p: pd.Series, hot: pd.Series, top_k: int = 10) -> dict:
    """Overall + hot-hour MAPE/MAE and peak-day metrics for one forecast."""
    pk = daily_peak_errors(y, p)
    top = pk.nlargest(top_k, "actual_peak_mw")
    return {
        "MAPE_%": round(mape(y, p), 2),
        "MAE_MW": round(mae(y, p), 1),
        "hot_day_MAPE_%": round(mape(y[hot], p[hot]), 2) if hot.any() else None,
        "daily_peak_MAPE_%": round(float(pk["peak_ape_%"].mean()), 2),
        "daily_peak_MAE_MW": round(float(pk["peak_error_mw"].abs().mean()), 1),
        f"top{top_k}_peak_days_MAPE_%": round(float(top["peak_ape_%"].mean()), 2),
        f"top{top_k}_peak_days_bias_MW": round(float(top["peak_error_mw"].mean()), 1),
        "peak_hour_hit_rate_%": round(100 * float(pk["peak_hour_hit"].mean()), 1),
    }
