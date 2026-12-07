#!/usr/bin/env python
"""Day 1: download real NYISO NYC load + Open-Meteo weather, evaluate baselines.

    python scripts/baselines.py                       # defaults below
    python scripts/baselines.py --start 2023-12-01 --end 2026-11-30 --test-start 2025-12-01

Prints measured metrics and writes results/day1_baselines.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gridload.baselines import LinearTempModel, naive_at_horizon, seasonal_naive  # noqa: E402
from gridload.metrics import mae, mape  # noqa: E402
from gridload.nyiso import LOCAL_TZ, load_nyc_hourly  # noqa: E402
from gridload.weather import join_weather, load_weather  # noqa: E402

HORIZONS = (1, 24, 48, 168)
HOT_DAY_F = 90.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-12-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--test-start", default="2025-12-01")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/day1_baselines.json")
    args = ap.parse_args()

    load = load_nyc_hourly(args.start, args.end, cache_dir=f"{args.data_dir}/nyiso")
    weather = load_weather(args.start, args.end, cache_dir=f"{args.data_dir}/weather")
    df = join_weather(load, weather)

    n_hours = len(df)
    n_missing = int(df["load_mw"].isna().sum())
    n_interp = int(df["interpolated"].sum())
    n_integrated = int((df["source"] == "palIntegrated").sum())
    df = df.dropna(subset=["load_mw", "temp_f"])

    split = pd.Timestamp(args.test_start, tz=LOCAL_TZ).tz_convert("UTC")
    train, test = df[df.index < split], df[df.index >= split]
    y = df["load_mw"]
    y_test = test["load_mw"]

    preds = {
        "naive_yesterday (t-24h)": seasonal_naive(y, 24).reindex(test.index),
        "naive_last_week (t-168h)": seasonal_naive(y, 168).reindex(test.index),
    }
    model = LinearTempModel().fit(train, train["load_mw"])
    preds["linear_regression (HDD/CDD + calendar)"] = model.predict(test)

    daily_max = test.groupby(test["ts_local"].dt.date)["temp_f"].transform("max")
    hot = daily_max >= HOT_DAY_F
    n_hot_days = int(test.loc[hot, "ts_local"].dt.date.nunique())

    overall = {}
    for name, p in preds.items():
        overall[name] = {
            "MAPE_%": round(mape(y_test, p), 2),
            "MAE_MW": round(mae(y_test, p), 1),
            "hot_day_MAPE_%": round(mape(y_test[hot], p[hot]), 2) if hot.any() else None,
        }

    by_horizon = {}
    for h in HORIZONS:
        row = {
            "naive_yesterday": round(mape(y_test, naive_at_horizon(y, 24, h).reindex(test.index)), 2),
            "naive_last_week": round(mape(y_test, naive_at_horizon(y, 168, h).reindex(test.index)), 2),
            # Uses observed temperature at the target hour, so it does not
            # degrade with horizon here (see README limitations).
            "linear_regression": overall["linear_regression (HDD/CDD + calendar)"]["MAPE_%"],
        }
        by_horizon[f"{h}h"] = row

    info = {
        "data_range_local": [args.start, args.end],
        "train": [str(train["ts_local"].min()), str(train["ts_local"].max())],
        "test": [str(test["ts_local"].min()), str(test["ts_local"].max())],
        "hours_joined": n_hours,
        "hours_missing_after_resample": n_missing,
        "hours_interpolated": n_interp,
        "hours_from_palIntegrated_fallback": n_integrated,
        "train_hours": len(train),
        "test_hours": len(test),
        "test_hot_days_max_ge_90F": n_hot_days,
        "test_mean_load_MW": round(float(y_test.mean()), 1),
        "test_peak_load_MW": round(float(y_test.max()), 1),
        "overall": overall,
        "mape_by_horizon_%": by_horizon,
        "linear_coefficients": dict(zip(model.columns_, [round(float(b), 3) for b in model.beta_])),
    }

    print(f"Data: {args.start} .. {args.end} (America/New_York), zone N.Y.C.")
    print(f"Train: {info['train'][0]} .. {info['train'][1]}  ({len(train)} h)")
    print(f"Test:  {info['test'][0]} .. {info['test'][1]}  ({len(test)} h)")
    print(f"Missing hours: {n_missing}, interpolated: {n_interp}, "
          f"filled from palIntegrated: {n_integrated}, "
          f"hot test days (max >= {HOT_DAY_F:.0f}F): {n_hot_days}")
    print(f"\n{'model':42s} {'MAPE %':>8s} {'MAE MW':>8s} {'hot MAPE %':>11s}")
    for name, m in overall.items():
        print(f"{name:42s} {m['MAPE_%']:8.2f} {m['MAE_MW']:8.1f} {str(m['hot_day_MAPE_%']):>11s}")
    print("\nMAPE % by forecast horizon:")
    print(f"{'horizon':>8s} {'naive_yday':>11s} {'naive_week':>11s} {'linreg':>8s}")
    for h, r in by_horizon.items():
        print(f"{h:>8s} {r['naive_yesterday']:11.2f} {r['naive_last_week']:11.2f} "
              f"{r['linear_regression']:8.2f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2) + "\n")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
