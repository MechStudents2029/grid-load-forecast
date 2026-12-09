"""Prediction intervals: quantile gradient boosting and rolling conformal calibration.

All intervals here are nominal 80 % (alpha = 0.2), i.e. a 10 %-90 % band.

* Quantile GBM: one ``HistGradientBoostingRegressor`` per quantile tau,
  trained with the pinball loss on log load.
* Rolling split-conformal: for a point forecast yhat, the nonconformity score
  of a past hour is s = |log y - log yhat|. For a target day D and local hour
  h, q = the ceil((n+1)(1-alpha))/n empirical quantile of the scores of the
  same local hour over the previous ``window_days`` days (all already observed
  at D's origin), and the band is [yhat e^-q, yhat e^q].
* CQR (conformalized quantile regression, Romano et al. 2019): with a raw
  quantile band [lo, hi], s = max(log lo - log y, log y - log hi) and the band
  becomes [lo e^-q, hi e^q] (q may be negative, shrinking an over-wide band).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .gbm import GBMLoadModel

LOCAL_TZ = "America/New_York"


def pinball_loss(y, q_pred, tau: float) -> float:
    """Mean quantile (pinball) loss: tau * (y - q) if y >= q else (1 - tau) * (q - y)."""
    y, q = np.asarray(y, float), np.asarray(q_pred, float)
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def interval_score(y, lo, hi, alpha: float = 0.2) -> float:
    """Mean Winkler / interval score (lower is better): width plus 2/alpha times any miss."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)))


def coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def conformal_level(n: int, alpha: float) -> float:
    """Finite-sample split-conformal quantile level ceil((n+1)(1-alpha))/n, capped at 1."""
    return min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)


def rolling_conformal_q(scores: pd.Series, window_days: int = 90, alpha: float = 0.2,
                        min_days: int = 30) -> pd.Series:
    """Per target hour, the conformal quantile of same-local-hour scores from the
    previous ``window_days`` local days (strictly before the target day).

    ``scores`` is UTC-hourly. Returns q aligned to every local day/hour that
    appears in ``scores`` (NaN until ``min_days`` of history exist)."""
    local = scores.index.tz_convert(LOCAL_TZ)
    frame = pd.DataFrame({"s": scores.to_numpy(), "d": pd.to_datetime(local.date), "h": local.hour})
    grid = frame.pivot_table(index="d", columns="h", values="s", aggfunc="max")
    grid = grid.reindex(pd.date_range(grid.index.min(), grid.index.max(), freq="D"))
    qs = {}
    vals = grid.to_numpy()
    for i in range(len(grid)):
        past = vals[max(0, i - window_days):i]
        row = []
        for h in range(past.shape[1]):
            v = past[:, h]
            v = v[np.isfinite(v)]
            row.append(np.quantile(v, conformal_level(len(v), alpha), method="higher")
                       if len(v) >= min_days else np.nan)
        qs[grid.index[i]] = row
    qgrid = pd.DataFrame.from_dict(qs, orient="index", columns=grid.columns)
    di = qgrid.index.get_indexer(pd.to_datetime(local.date))
    hi = qgrid.columns.get_indexer(local.hour)
    return pd.Series(qgrid.to_numpy()[di, hi], index=scores.index)


def conformal_band(y: pd.Series, point: pd.Series, **kw) -> tuple[pd.Series, pd.Series]:
    s = (np.log(y) - np.log(point)).abs()
    q = rolling_conformal_q(s, **kw)
    return point * np.exp(-q), point * np.exp(q)


def cqr_band(y: pd.Series, lo: pd.Series, hi: pd.Series, **kw) -> tuple[pd.Series, pd.Series]:
    s = np.maximum(np.log(lo) - np.log(y), np.log(y) - np.log(hi))
    q = rolling_conformal_q(s, **kw)
    return lo * np.exp(-q), hi * np.exp(q)


def quantile_gbm(tau: float) -> GBMLoadModel:
    """GBM on log load with the pinball loss at quantile ``tau`` (log is monotone,
    so exp of a log-quantile is the load quantile)."""
    return GBMLoadModel(loss="quantile", quantile=tau)
