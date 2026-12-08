#!/usr/bin/env python
"""Day 2: gradient boosting vs Day 1 baselines in a rolling-origin day-ahead backtest.

    python scripts/gbm.py            # uses cached data/ from scripts/baselines.py, else downloads

Test year 2025-12-01 .. 2026-11-30 (same as Day 1). Every model is refit at
the start of each test month on all data before that month (expanding
window), then forecasts each day of the month from that day's origin.
Writes results/day2_gbm.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gridload.backtest import daily_peak_errors, month_folds, rolling_origin_predict, summarize  # noqa: E402
from gridload.baselines import LinearTempModel, naive_at_horizon  # noqa: E402
from gridload.gbm import DEFAULT_PARAMS, GBMLoadModel  # noqa: E402
from gridload.gbm_features import build_features, horizon_hours  # noqa: E402
from gridload.metrics import mape  # noqa: E402
from gridload.nyiso import LOCAL_TZ, load_nyc_hourly  # noqa: E402
from gridload.weather import join_weather, load_weather  # noqa: E402

HOT_DAY_F = 90.0


class _LinearOnFrame:
    """Adapter so the Day 1 OLS model fits the same rolling-origin loop."""

    def __init__(self, frame):
        self.frame = frame

    def fit(self, X, y):
        self.m = LinearTempModel().fit(self.frame.loc[X.index], y)
        return self

    def predict(self, X):
        return self.m.predict(self.frame.loc[X.index])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-12-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--test-start", default="2025-12-01")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/day2_gbm.json")
    args = ap.parse_args()

    load = load_nyc_hourly(args.start, args.end, cache_dir=f"{args.data_dir}/nyiso")
    weather = load_weather(args.start, args.end, cache_dir=f"{args.data_dir}/weather")
    df = join_weather(load, weather).dropna(subset=["load_mw", "temp_f"])
    y = df["load_mw"]

    folds = month_folds(df.index, args.test_start, args.end)
    test_mask = df.index >= folds[0][0]
    test = df[test_mask]
    y_test = y[test_mask]
    day_max = test.groupby(test["ts_local"].dt.date)["temp_f"].transform("max")
    hot = day_max >= HOT_DAY_F

    preds, timings = {}, {}
    for lead in (1, 2):
        lo, hi = 24 * (lead - 1) + 1, 24 * lead
        # Baselines at the same lead: naive uses the newest same-phase value
        # observed at the origin (lag 24*lead or 168).
        preds[f"naive_yesterday [lead {lead}d]"] = naive_at_horizon(y, 24, 24 * lead).reindex(test.index)
        preds[f"naive_last_week [lead {lead}d]"] = naive_at_horizon(y, 168, 24 * lead).reindex(test.index)
        X = build_features(df, lead_days=lead)
        t0 = time.time()
        preds[f"gbm [lead {lead}d]"] = rolling_origin_predict(X, y, folds, GBMLoadModel).reindex(test.index)
        timings[f"gbm [lead {lead}d]"] = round(time.time() - t0, 1)
        if lead == 1:
            feature_names = list(X.columns)
            hz = pd.Series(horizon_hours(test.index, 1), index=test.index)
    # Linear regression uses no load lags, so it is lead-independent.
    preds["linear_regression [rolling refit]"] = rolling_origin_predict(
        df[["temp_f"]], y, folds, lambda: _LinearOnFrame(df)).reindex(test.index)
    split = folds[0][0]
    static = LinearTempModel().fit(df[df.index < split], y[df.index < split])
    preds["linear_regression [Day 1 static fit]"] = static.predict(test)

    results = {name: summarize(y_test, p, hot) for name, p in preds.items()}

    by_hz = {}
    for b0, b1 in ((1, 6), (7, 12), (13, 18), (19, 25)):
        m = (hz >= b0) & (hz <= b1)
        by_hz[f"{b0}-{min(b1, 24)}h"] = {k: round(mape(y_test[m], preds[k][m]), 2)
                                       for k in ("gbm [lead 1d]", "naive_yesterday [lead 1d]",
                                                 "linear_regression [rolling refit]")}

    by_month = {}
    month = test["ts_local"].dt.strftime("%Y-%m")
    for mo in sorted(month.unique()):
        m = (month == mo).to_numpy()
        by_month[mo] = {k: round(mape(y_test[m], preds[k][m]), 2)
                        for k in ("gbm [lead 1d]", "gbm [lead 2d]", "naive_yesterday [lead 1d]",
                                  "linear_regression [rolling refit]")}

    pk = daily_peak_errors(y_test, preds["gbm [lead 1d]"])
    pk_lin = daily_peak_errors(y_test, preds["linear_regression [rolling refit]"])
    pk_nv = daily_peak_errors(y_test, preds["naive_yesterday [lead 1d]"])
    top = pk.nlargest(10, "actual_peak_mw")
    top_days = [{
        "date": str(d),
        "actual_peak_MW": round(r.actual_peak_mw, 1),
        "gbm1d_peak_MW": round(r.forecast_peak_mw, 1),
        "linreg_peak_MW": round(pk_lin.loc[d, "forecast_peak_mw"], 1),
        "naive_yday_peak_MW": round(pk_nv.loc[d, "forecast_peak_mw"], 1),
        "day_max_temp_F": round(float(test.loc[test["ts_local"].dt.date == d, "temp_f"].max()), 1),
    } for d, r in top.iterrows()]

    # Permutation-free importance proxy is not exposed by HGB; report a quick
    # permutation importance on the last fold instead.
    from sklearn.inspection import permutation_importance
    X1 = build_features(df, 1)
    a, b = folds[-1]
    tr, te = X1.index < a, (X1.index >= a) & (X1.index < b)
    gm = GBMLoadModel().fit(X1[tr], y[tr])
    pi = permutation_importance(gm.model_, X1[te], np.log(y[te]), n_repeats=5, random_state=0,
                                scoring="neg_mean_absolute_error")
    imp = sorted(zip(X1.columns, pi.importances_mean), key=lambda t: -t[1])[:12]

    info = {
        "test": [str(test["ts_local"].min()), str(test["ts_local"].max())],
        "test_hours": int(len(test)),
        "test_hot_days_max_ge_90F": int(test.loc[hot, "ts_local"].dt.date.nunique()),
        "folds": len(folds),
        "scheme": "expanding window, refit at start of each local month, daily forecast origins",
        "lead_definitions": {
            "lead 1d": "issued 00:00 local on the target day, horizons 1-24 h, load lags >= 24 h",
            "lead 2d": "issued 00:00 local the day before, horizons 25-48 h, load lags >= 48 h",
        },
        "gbm_params": DEFAULT_PARAMS,
        "gbm_features": feature_names,
        "gbm_fit_seconds_all_folds": timings,
        "overall": results,
        "mape_by_horizon_%_lead1d": by_hz,
        "mape_by_month_%": by_month,
        "top10_peak_days": top_days,
        "permutation_importance_last_fold_(log-MAE increase)": {k: round(float(v), 4) for k, v in imp},
    }

    cols = ["MAPE_%", "MAE_MW", "hot_day_MAPE_%", "daily_peak_MAPE_%", "top10_peak_days_MAPE_%",
            "top10_peak_days_bias_MW", "peak_hour_hit_rate_%"]
    print(f"Test {info['test'][0]} .. {info['test'][1]} ({len(test)} h, "
          f"{info['test_hot_days_max_ge_90F']} hot days), {len(folds)} monthly folds")
    print(f"{'model':40s}" + "".join(f"{c[:14]:>15s}" for c in cols))
    for name, r in results.items():
        print(f"{name:40s}" + "".join(f"{str(r[c]):>15s}" for c in cols))
    print("\nMAPE by horizon (lead 1d):", json.dumps(by_hz, indent=1))
    print("\nTop-10 peak days:")
    for t in top_days:
        print(t)
    print("\nImportance:", imp)
    print("fit seconds:", timings)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, default=str) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
