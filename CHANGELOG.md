# Changelog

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
