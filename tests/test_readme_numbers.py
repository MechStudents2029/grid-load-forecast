"""Guard against stale or hand-typed metrics: every number in the README
results tables must match the JSON written by the evaluation scripts."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
DAY1 = json.loads((ROOT / "results" / "day1_baselines.json").read_text())["overall"]
DAY2 = json.loads((ROOT / "results" / "day2_gbm.json").read_text())


def pct(x):
    return f"{x:.2f}%"


def section(start, end):
    """README text from the first ``start`` marker up to the next ``end`` marker."""
    a = README.index(start)
    return README[a:README.index(end, a)]


def row(label, text=None):
    lines = [ln.replace("**", "") for ln in (text or README).splitlines()]
    lines = [ln for ln in lines if ln.startswith(f"| {label} |")]
    assert len(lines) == 1, f"expected exactly one README row for {label!r}"
    return lines[0]


@pytest.mark.parametrize("label,key", [
    ("Seasonal naive — same hour yesterday", "naive_yesterday (t-24h)"),
    ("Seasonal naive — same hour last week", "naive_last_week (t-168h)"),
    ("Linear regression (HDD/CDD + calendar)", "linear_regression (HDD/CDD + calendar)"),
])
def test_day1_table_matches_json(label, key):
    r, m = row(label), DAY1[key]
    assert f"| {pct(m['MAPE_%'])} | {m['MAE_MW']:.1f} | {pct(m['hot_day_MAPE_%'])} |" in r


@pytest.mark.parametrize("label,key", [
    ("GBM, lead 1 d", "gbm [lead 1d]"),
    ("GBM, lead 2 d", "gbm [lead 2d]"),
    ("Naive yesterday, lead 1 d ($y_{t-24}$)", "naive_yesterday [lead 1d]"),
    ("Naive yesterday, lead 2 d ($y_{t-48}$)", "naive_yesterday [lead 2d]"),
    ("Naive last week ($y_{t-168}$)", "naive_last_week [lead 1d]"),
    ("Linear regression, monthly re-fit", "linear_regression [rolling refit]"),
    ("Linear regression, Day 1 static fit", "linear_regression [Day 1 static fit]"),
])
def test_day2_table_matches_json(label, key):
    m = DAY2["overall"][key]
    cells = [c.strip() for c in row(label).strip("|").split("|")][1:]
    expected = [pct(m["MAPE_%"]), f"{m['MAE_MW']:.1f}", pct(m["hot_day_MAPE_%"]),
                pct(m["daily_peak_MAPE_%"]), pct(m["top10_peak_days_MAPE_%"]),
                f"{m['top10_peak_days_bias_MW']:.1f}".replace("-", "−"),
                f"{m['peak_hour_hit_rate_%']:.1f}%"]
    assert cells == expected


DAY2_HZ = section("GBM MAPE by hours since the origin", "Takeaways")


def test_day2_horizon_table_matches_json():
    for band, vals in DAY2["mape_by_horizon_%_lead1d"].items():
        label = band.replace("-", "–").replace("h", " h")
        cells = [c.strip() for c in row(label, DAY2_HZ).strip("|").split("|")][1:]
        assert cells == [pct(vals["gbm [lead 1d]"]), pct(vals["naive_yesterday [lead 1d]"]),
                         pct(vals["linear_regression [rolling refit]"])]
