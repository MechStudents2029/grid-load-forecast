import numpy as np
import pytest

from gridload.metrics import mae, mape


def test_mae():
    assert mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)


def test_mape_percent():
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)


def test_metrics_ignore_nan_and_zero():
    assert mae([1, np.nan, 3], [1, 5, 4]) == pytest.approx(0.5)
    assert mape([0, 100], [5, 50]) == pytest.approx(50.0)


def test_empty_is_nan():
    assert np.isnan(mape([np.nan], [1]))
    assert np.isnan(mae([], []))
