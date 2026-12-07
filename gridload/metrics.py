"""Forecast error metrics."""

from __future__ import annotations

import numpy as np


def _clean(y_true, y_pred):
    a = np.asarray(y_true, dtype=float)
    b = np.asarray(y_pred, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m]


def mae(y_true, y_pred) -> float:
    """MAE = (1/n) sum |y - y_hat| (ignores NaN pairs)."""
    a, b = _clean(y_true, y_pred)
    return float(np.mean(np.abs(a - b))) if a.size else float("nan")


def mape(y_true, y_pred) -> float:
    """MAPE = (100/n) sum |y - y_hat| / |y|, in percent (ignores NaN pairs and y == 0)."""
    a, b = _clean(y_true, y_pred)
    m = a != 0
    a, b = a[m], b[m]
    return float(100.0 * np.mean(np.abs(a - b) / np.abs(a))) if a.size else float("nan")
