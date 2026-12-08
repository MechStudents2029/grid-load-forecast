# Changelog

## 0.2.0 — 2026-12-08 (Day 2)

### Added
- `gridload.holidays`: rule-based US federal + NY State holiday calendar
  (observed-date rules; major/minor/NY-only/bridge categories; days adjacent
  to major holidays).
- `gridload.gbm_features`: per-origin feature table with no look-ahead:
  lagged load (≥ 24 h for lead 1 d, ≥ 48 h for lead 2 d), masked when not yet
  observed at the origin (DST fall-back day), last-full-day load stats,
  weather and calendar features.
- `gridload.gbm`: `HistGradientBoostingRegressor` on log load.
- `gridload.backtest`: monthly expanding-window rolling-origin backtest and
  daily-peak metrics.
- `scripts/gbm.py`, writing `results/day2_gbm.json`.
- Docs: Day 2 error analysis (`docs/results-day2.md`).
- Tests: holiday rules, leakage checks, fold boundaries, peak metrics, a
  synthetic GBM check, and a test that README tables match the results JSON.

### Changed
- New dependency: `scikit-learn>=1.3`; `pandas>=2.2`.

### Measured
- Test year 2025-12-01 → 2026-11-30: GBM lead 1 d 2.11% MAPE / 128.2 MW MAE
  (hot days 3.01%); GBM lead 2 d 2.47% / 148.4 MW. Day 1 baselines on the
  same hours: naive yesterday 6.19%, linear regression 6.17%.

## 0.1.0 — 2026-12-07 (Day 1)

### Added
- `gridload.nyiso`: cached download of NYISO `pal` (5-minute) monthly zips,
  EDT/EST-aware UTC conversion, hourly mean resampling, short-gap
  interpolation, and fallback to NYISO `palIntegrated` for hours with no
  5-minute readings.
- `gridload.weather`: cached Open-Meteo archive client (°F, GMT) and a
  UTC-hour join with load.
- `gridload.features`: HDD/CDD degree hours (65°F base) and calendar design
  matrix.
- `gridload.baselines`: seasonal naive (24 h, 168 h), horizon-aware naive,
  OLS linear model.
- `gridload.metrics`: MAE and MAPE.
- `scripts/baselines.py`: end-to-end evaluation on real data, writing
  `results/day1_baselines.json`.
- Offline pytest suite and GitHub Actions CI (Python 3.10, 3.12).
- Docs: data notes (zones, DST, missing November 2026 data) and Day 1 error
  analysis.

### Measured
- Test year 2025-12-01 → 2026-11-30: linear regression 6.17% MAPE /
  363.5 MW MAE; naive yesterday 6.19% / 372.0 MW; naive last week 8.80% /
  538.5 MW.
