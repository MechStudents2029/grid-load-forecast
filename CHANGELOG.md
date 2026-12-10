# Changelog

## 0.4.0 — 2026-12-10 (Day 4)

### Added
- `web/`: a static browser demo (Vite + TypeScript, no runtime dependencies, no API keys),
  deployed at <https://grid-load-forecast.vercel.app>. It plots actual vs next-day forecast load
  for the whole test year, with toggles for GBM / sequence MLP / ensemble, the 80% conformal
  band, hot-day (≥ 90°F) shading and a temperature overlay. Navigation: wheel zoom, drag pan,
  Day/Week/Month/Year presets, a date picker, a slider and a list to jump to any hot day.
  Hover tooltips show each hour's values.
- Headline cards are read from `results/day3_sequence.json`. Window metrics (MAPE, MAE, band
  coverage and width) are recomputed live in the browser.
- `web/test/metrics.test.ts` (vitest): the TypeScript metrics reproduce the Python results, and
  `web/public/` JSON stays byte-identical to `results/`.
- `tests/test_demo_export.py`: the demo export covers all 8,760 test hours and matches the Day 3
  headline MAPE, band coverage and width, and hot-day count.
- CI `demo` job (`npm ci`, typecheck, test, build). README demo section, badges, screenshot,
  and `docs/web-demo.md`.

### Changed
- Version bumped to 0.4.0. No change to the Python models or results.

## 0.3.0 — 2026-12-09 (Day 3)

### Added
- `gridload.sequence`: an MLP that reads the past week (168 h of log load relative to the last
  day's level, daily temperature stats, target-day temperature and dew point, calendar) and
  predicts all 24 local-hour slots of the next day. DST-safe slots; refit monthly.
- `gridload.intervals`: pinball loss, interval score, quantile GBM, rolling per-hour conformal
  bands and CQR.
- `scripts/sequence.py`, writing `results/day3_sequence.json` and the hourly demo export
  `results/day3_demo_forecasts.json`.
- Docs: Day 3 error analysis (`docs/results-day3.md`).
- Tests: sequence windows and slots, interval metrics and conformal calibration, README Day 3
  tables vs JSON.

### Measured
- Test year 2025-12-01 → 2026-11-30, lead 1 d: sequence MLP 1.65% MAPE, GBM 2.11%, mean of both
  1.62%. The conformal 80% band on the mean covers 81.6% of hours (64.7% on hot days), with a
  mean width of 318.7 MW. The raw quantile-GBM 10–90% band covers only 56.4%.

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
