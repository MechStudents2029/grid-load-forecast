"""The Day 4 browser demo reads results/day3_demo_forecasts.json directly, so
check it is complete and agrees with the headline metrics in day3_sequence.json."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = json.loads((ROOT / "results" / "day3_demo_forecasts.json").read_text())
DAY3 = json.loads((ROOT / "results" / "day3_sequence.json").read_text())
SERIES = ("actual", "gbm", "sequence", "ensemble", "band_lo", "band_hi", "temp_f", "hot_day")


def arr(k):
    return np.array(DEMO[k], dtype=float)


def test_all_series_cover_every_test_hour():
    n = DAY3["test_hours"]
    assert len(DEMO["ts_local"]) == n
    for k in SERIES:
        assert len(DEMO[k]) == n and not np.isnan(arr(k)).any(), k
    assert DEMO["ts_local"][0].startswith(DAY3["test"][0][:10])
    assert DEMO["ts_local"][-1].startswith(DAY3["test"][1][:10])


def test_band_contains_its_point_forecast():
    assert (arr("band_lo") <= arr("ensemble")).all() and (arr("ensemble") <= arr("band_hi")).all()


@pytest.mark.parametrize("col,key", [
    ("gbm", "gbm [lead 1d]"),
    ("sequence", "sequence_mlp [lead 1d]"),
    ("ensemble", "mean(gbm, sequence) [lead 1d]"),
])
def test_mape_matches_results(col, key):
    y = arr("actual")
    m = 100 * np.mean(np.abs(y - arr(col)) / y)
    assert m == pytest.approx(DAY3["overall"][key]["MAPE_%"], abs=0.006)


def test_band_coverage_and_width_match_results():
    y, lo, hi = arr("actual"), arr("band_lo"), arr("band_hi")
    b = DAY3["bands_lead1d"]["conformal on mean(GBM, sequence)"]
    assert 100 * np.mean((y >= lo) & (y <= hi)) == pytest.approx(b["coverage_%"], abs=0.06)
    assert np.mean(hi - lo) == pytest.approx(b["mean_width_MW"], abs=0.1)


def test_hot_day_flag_marks_whole_days():
    days = {t[:10] for t, h in zip(DEMO["ts_local"], DEMO["hot_day"]) if h}
    assert len(days) == DAY3["test_hot_days_max_ge_90F"]
