"""Calendar and temperature features for the linear baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE_TEMP_F = 65.0  # standard US degree-day base temperature


def degree_hours(temp_f, base: float = BASE_TEMP_F):
    """Heating and cooling degree terms: HDD = max(0, base - T), CDD = max(0, T - base)."""
    t = np.asarray(temp_f, dtype=float)
    return np.maximum(0.0, base - t), np.maximum(0.0, t - base)


def design_matrix(df: pd.DataFrame, base: float = BASE_TEMP_F) -> pd.DataFrame:
    """Build X for least squares: intercept, hour-of-day and day-of-week dummies
    (local time, first level dropped), hour x weekend
    dummies, HDD, CDD, HDD^2, CDD^2, and CDD x weekday-daytime."""
    local = df["ts_local"] if "ts_local" in df else df.index.tz_convert("America/New_York")
    local = pd.DatetimeIndex(local)
    hdd, cdd = degree_hours(df["temp_f"].to_numpy(), base)
    X = pd.DataFrame(index=df.index)
    X["intercept"] = 1.0
    for h in range(1, 24):
        X[f"hour_{h}"] = (local.hour == h).astype(float)
    for d in range(1, 7):
        X[f"dow_{d}"] = (local.day_of_week == d).astype(float)
    weekend = (local.day_of_week >= 5)
    for h in range(1, 24):
        X[f"hour_{h}_x_weekend"] = ((local.hour == h) & weekend).astype(float)
    X["hdd"] = hdd
    X["cdd"] = cdd
    X["hdd2"] = hdd ** 2
    X["cdd2"] = cdd ** 2
    busy = ((local.day_of_week < 5) & (local.hour >= 8) & (local.hour <= 20)).astype(float)
    X["cdd_x_busy"] = cdd * busy
    return X
