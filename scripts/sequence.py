#!/usr/bin/env python
"""Day 3: sequence model + 80 % prediction bands, same rolling-origin test year as Day 2.

    python scripts/sequence.py       # uses cached data/ (downloads if missing), ~5 min on CPU

Every model is re-fit at the start of each local month on all data before
it (expanding window). The backtest starts 3 months before the test year
(2025-09-01) only so the conformal bands have 90 days of out-of-sample
residuals on 2025-12-01; all reported metrics cover the Day 2 test year
2025-12-01 .. 2026-11-30. Writes results/day3_sequence.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gridload.backtest import month_folds, rolling_origin_predict, summarize  # noqa: E402
from gridload.baselines import naive_at_horizon  # noqa: E402
from gridload.gbm import GBMLoadModel  # noqa: E402
from gridload.gbm_features import build_features, forecast_origin, horizon_hours, origin_load_features  # noqa: E402
from gridload.intervals import (conformal_band, coverage, cqr_band, interval_score,  # noqa: E402
                                pinball_loss, quantile_gbm)
from gridload.metrics import mape  # noqa: E402
from gridload.nyiso import load_nyc_hourly  # noqa: E402
from gridload.sequence import SequenceMLP, build_day_windows, rolling_sequence_predict  # noqa: E402
from gridload.weather import join_weather, load_weather  # noqa: E402

HOT_DAY_F = 90.0
ALPHA = 0.2  # 80 % bands
WINDOW_DAYS = 90


def band_stats(y, lo, hi, hot, lo_q=None, hi_q=None):
    m = y.notna() & lo.notna() & hi.notna()
    y, lo, hi, hot = y[m], lo[m], hi[m], hot[m]
    out = {
        "coverage_%": round(100 * coverage(y, lo, hi), 1),
        "hot_day_coverage_%": round(100 * coverage(y[hot], lo[hot], hi[hot]), 1),
        "below_band_%": round(100 * float((y < lo).mean()), 1),
        "above_band_%": round(100 * float((y > hi).mean()), 1),
        "mean_width_MW": round(float((hi - lo).mean()), 1),
        "mean_width_%_of_load": round(100 * float(((hi - lo) / y).mean()), 2),
        "hot_day_mean_width_MW": round(float((hi[hot] - lo[hot]).mean()), 1),
        "interval_score_MW": round(interval_score(y, lo, hi, ALPHA), 1),
        "pinball_q10_MW": round(pinball_loss(y, lo, 0.1), 2),
        "pinball_q90_MW": round(pinball_loss(y, hi, 0.9), 2),
    }
    return out


def main() -> None:
    warnings.filterwarnings("ignore", message=".*Maximum iterations.*")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-12-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--warmup-start", default="2025-09-01")
    ap.add_argument("--test-start", default="2025-12-01")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/day3_sequence.json")
    ap.add_argument("--demo-out", default="results/day3_demo_forecasts.json",
                    help="hourly test-year forecasts + band for the Day 4 browser demo ('' to skip)")
    args = ap.parse_args()

    load = load_nyc_hourly(args.start, args.end, cache_dir=f"{args.data_dir}/nyiso")
    weather = load_weather(args.start, args.end, cache_dir=f"{args.data_dir}/weather")
    df = join_weather(load, weather).dropna(subset=["load_mw", "temp_f"])
    y = df["load_mw"]

    folds = month_folds(df.index, args.warmup_start, args.end)
    run = df.index >= folds[0][0]
    test_start = month_folds(df.index, args.test_start, args.end)[0][0]
    test_mask = df.index >= test_start
    test = df[test_mask]
    y_test = y[test_mask]
    day_max = test.groupby(test["ts_local"].dt.date)["temp_f"].transform("max")
    hot = day_max >= HOT_DAY_F

    preds, timings = {}, {}
    for lead in (1, 2):
        win = build_day_windows(df, lead_days=lead)
        t0 = time.time()
        preds[f"sequence_mlp [lead {lead}d]"] = rolling_sequence_predict(win, folds, df.index, SequenceMLP)
        timings[f"sequence_mlp [lead {lead}d]"] = round(time.time() - t0, 1)
        X = build_features(df, lead_days=lead)
        t0 = time.time()
        preds[f"gbm [lead {lead}d]"] = rolling_origin_predict(X, y, folds, GBMLoadModel)
        timings[f"gbm [lead {lead}d]"] = round(time.time() - t0, 1)
        # Ablation: same GBM plus the last hours observed before the origin,
        # i.e. the recent history the sequence model gets.
        Xr = X.join(origin_load_features(y, forecast_origin(df.index, lead)))
        preds[f"gbm + origin-recent load [lead {lead}d]"] = rolling_origin_predict(Xr, y, folds, GBMLoadModel)
        if lead == 1:
            n_seq_features = win.X.shape[1]
            X1 = X
    preds["naive_yesterday [lead 1d]"] = naive_at_horizon(y, 24, 24)
    for lead in (1, 2):
        preds[f"mean(gbm, sequence) [lead {lead}d]"] = 0.5 * (preds[f"gbm [lead {lead}d]"]
                                                              + preds[f"sequence_mlp [lead {lead}d]"])
    preds = {k: v.reindex(df.index[run]) for k, v in preds.items()}

    # quantile GBM (lead 1 d)
    t0 = time.time()
    qp = {tau: rolling_origin_predict(X1, y, folds, lambda tau=tau: quantile_gbm(tau)).reindex(df.index[run])
          for tau in (0.1, 0.5, 0.9)}
    timings["quantile_gbm x3 [lead 1d]"] = round(time.time() - t0, 1)
    preds["quantile_gbm median [lead 1d]"] = qp[0.5]

    yr = y[run]
    bands = {
        "quantile GBM 10-90% (raw)": (qp[0.1], qp[0.9]),
        "conformal on GBM": conformal_band(yr, preds["gbm [lead 1d]"], window_days=WINDOW_DAYS, alpha=ALPHA),
        "conformal on sequence MLP": conformal_band(yr, preds["sequence_mlp [lead 1d]"],
                                                    window_days=WINDOW_DAYS, alpha=ALPHA),
        "conformal on mean(GBM, sequence)": conformal_band(yr, preds["mean(gbm, sequence) [lead 1d]"],
                                                           window_days=WINDOW_DAYS, alpha=ALPHA),
        "CQR (conformalized quantile GBM)": cqr_band(yr, qp[0.1], qp[0.9], window_days=WINDOW_DAYS, alpha=ALPHA),
    }
    band_results = {k: band_stats(y_test, lo.reindex(test.index), hi.reindex(test.index), hot)
                    for k, (lo, hi) in bands.items()}

    pt = {k: v.reindex(test.index) for k, v in preds.items()}
    results = {name: summarize(y_test, p, hot) for name, p in pt.items()}

    hz = pd.Series(horizon_hours(test.index, 1), index=test.index)
    hz_models = ("sequence_mlp [lead 1d]", "gbm [lead 1d]", "mean(gbm, sequence) [lead 1d]",
                 "gbm + origin-recent load [lead 1d]", "naive_yesterday [lead 1d]")
    by_hz = {}
    for b0, b1 in ((1, 6), (7, 12), (13, 18), (19, 25)):
        m = (hz >= b0) & (hz <= b1)
        by_hz[f"{b0}-{min(b1, 24)}h"] = {k: round(mape(y_test[m], pt[k][m]), 2) for k in hz_models}

    month = test["ts_local"].dt.strftime("%Y-%m")
    by_month = {}
    for mo in sorted(month.unique()):
        m = (month == mo).to_numpy()
        lo, hi = (b.reindex(test.index) for b in bands["conformal on GBM"])
        by_month[mo] = {
            **{k: round(mape(y_test[m], pt[k][m]), 2) for k in hz_models[:3]},
            "conformal_GBM_coverage_%": round(100 * coverage(y_test[m], lo[m], hi[m]), 1),
            "conformal_GBM_width_MW": round(float((hi[m] - lo[m]).mean()), 1),
        }

    info = {
        "test": [str(test["ts_local"].min()), str(test["ts_local"].max())],
        "test_hours": int(len(test)),
        "test_hot_days_max_ge_90F": int(test.loc[hot, "ts_local"].dt.date.nunique()),
        "backtest_folds_incl_warmup": len(folds),
        "warmup_start": args.warmup_start,
        "scheme": "expanding window, refit at start of each local month, one origin per day",
        "sequence_model": {
            "inputs": "168 h log-load relative to last-24h level, level, 7x daily temp mean/max/min, "
                      "target-day 24 h temp + dew point, day-of-week, holiday flags, day-of-year sin/cos",
            "n_features": int(n_seq_features),
            "outputs": "24 local-hour slots of log-load relative to level",
            "net": "MLPRegressor hidden=(32,), relu, alpha(L2)=1.0, adam lr=1e-3, early stopping (15%), "
                   "mean of 5 seeds",
            "hyperparameter_selection": "small grid on pre-test validation Jun-Nov 2025 only",
        },
        "band": {"nominal_coverage_%": 100 * (1 - ALPHA), "conformal_window_days": WINDOW_DAYS,
                 "conformal_scores": "per local hour, |log y - log yhat| (CQR: max(log lo - log y, log y - log hi))"},
        "fit_seconds_all_folds": timings,
        "overall": results,
        "bands_lead1d": band_results,
        "mape_by_horizon_%_lead1d": by_hz,
        "by_month": by_month,
    }

    cols = ["MAPE_%", "MAE_MW", "hot_day_MAPE_%", "daily_peak_MAPE_%", "top10_peak_days_MAPE_%",
            "top10_peak_days_bias_MW", "peak_hour_hit_rate_%"]
    print(f"Test {info['test'][0]} .. {info['test'][1]} ({len(test)} h, "
          f"{info['test_hot_days_max_ge_90F']} hot days)")
    print(f"{'model':40s}" + "".join(f"{c[:14]:>15s}" for c in cols))
    for name, r in results.items():
        print(f"{name:40s}" + "".join(f"{str(r[c]):>15s}" for c in cols))
    print("\nBands:")
    for k, v in band_results.items():
        print(f"  {k:36s} {v}")
    print("\nMAPE by horizon:", json.dumps(by_hz, indent=1))
    print("\nBy month:", json.dumps(by_month, indent=1))
    print("fit seconds:", timings)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, default=str) + "\n")
    print(f"Wrote {out}")
    if args.demo_out:
        lo, hi = (b.reindex(test.index) for b in bands["conformal on mean(GBM, sequence)"])

        def col(v, nd=1):
            return [None if not np.isfinite(x) else round(float(x), nd) for x in np.asarray(v, float)]

        demo = {
            "description": "NYISO N.Y.C. zone hourly load, test year, lead-1-day forecasts (issued 00:00 local "
                           "for the next 24 h). band = 80% rolling conformal interval around 'ensemble'.",
            "units": {"load": "MW", "temp_f": "degF"},
            "hot_day_threshold_F": HOT_DAY_F,
            "ts_local": [t.strftime("%Y-%m-%dT%H:%M%z") for t in test["ts_local"]],
            "actual": col(y_test),
            "gbm": col(pt["gbm [lead 1d]"]),
            "sequence": col(pt["sequence_mlp [lead 1d]"]),
            "ensemble": col(pt["mean(gbm, sequence) [lead 1d]"]),
            "band_lo": col(lo),
            "band_hi": col(hi),
            "temp_f": col(test["temp_f"]),
            "hot_day": [int(h) for h in hot],
        }
        dp = Path(args.demo_out)
        dp.write_text(json.dumps(demo, separators=(",", ":")) + "\n")
        print(f"Wrote {dp} ({dp.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
