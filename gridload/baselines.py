"""Baseline forecasters."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import design_matrix


def seasonal_naive(y: pd.Series, period: int) -> pd.Series:
    """y_hat(t) = y(t - period) on a regular hourly index (period in hours)."""
    if not isinstance(y.index, pd.DatetimeIndex):
        return y.shift(period)
    # Shift by time, not by row, so gaps in the index never misalign values.
    return y.shift(freq=pd.Timedelta(hours=period)).reindex(y.index)


def naive_at_horizon(y: pd.Series, period: int, horizon: int) -> pd.Series:
    """Seasonal-naive forecast made ``horizon`` hours ahead: the most recent
    same-phase value that was already observed at the forecast origin, i.e.
    lag = period * ceil(horizon / period)."""
    lag = period * int(np.ceil(horizon / period))
    return seasonal_naive(y, lag)


class LinearTempModel:
    """Ordinary least squares on degree-hour + calendar features.

    beta = argmin ||y - X beta||^2, solved with numpy.linalg.lstsq (SVD based,
    equivalent to (X^T X)^-1 X^T y when X has full column rank).
    """

    def __init__(self):
        self.beta_: np.ndarray | None = None
        self.columns_: list[str] | None = None

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "LinearTempModel":
        X = design_matrix(df)
        self.columns_ = list(X.columns)
        self.beta_, *_ = np.linalg.lstsq(X.to_numpy(), y.to_numpy(dtype=float), rcond=None)
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        X = design_matrix(df)[self.columns_]
        return pd.Series(X.to_numpy() @ self.beta_, index=df.index)
