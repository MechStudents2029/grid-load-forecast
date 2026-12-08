# Day 2 error analysis: gradient boosting

All numbers below were measured with `python scripts/gbm.py` (GBM, lead 1 d:
issued at 00:00 local on the target day, load lags ≥ 24 h). The test year is
2025-12-01 → 2026-11-30 and folds are monthly with an expanding window.
`random_state=0`, and re-running gives the same predictions.

## By month (MAPE)

| Month | GBM lead 1 d | GBM lead 2 d | Naive yesterday | Linear (monthly re-fit) |
|---|---:|---:|---:|---:|
| 2025-12 | 2.09% | 2.33% | 5.71% | 5.95% |
| 2026-01 | 2.57% | 3.27% | 4.96% | 5.95% |
| 2026-02 | 3.00% | 3.24% | 4.36% | 5.95% |
| 2026-03 | 1.92% | 2.30% | 5.22% | 4.13% |
| 2026-04 | 1.57% | 1.81% | 5.17% | 6.99% |
| 2026-05 | 1.97% | 2.43% | 7.84% | 9.70% |
| 2026-06 | 2.50% | 3.53% | 7.87% | 6.82% |
| 2026-07 | 2.43% | 2.46% | 8.28% | 7.21% |
| 2026-08 | 1.95% | 2.25% | 6.75% | 7.66% |
| 2026-09 | 2.66% | 2.76% | 8.09% | 5.58% |
| 2026-10 | 1.38% | 1.67% | 5.54% | 4.95% |
| 2026-11 | 1.37% | 1.62% | 4.35% | 3.92% |

(The linear model's identical 5.95% in Dec, Jan and Feb is a coincidence of
rounding: 5.948%, 5.946% and 5.945%.)

The GBM does worst in **winter** (Jan–Feb), not summer. Its worst days are
cold weekends and storm days: 2026-02-15 (7.03%, max 36.5°F), 2026-01-25
(6.71%, 23.5°F), 2026-01-31 (6.30%, 19.0°F), 2026-01-24 (5.87%, 18.7°F) and
2026-02-08 (5.42%, 13.7°F). NYC heating is mostly gas or oil, so the
electric response to cold is weak and noisy. Snow days probably change
behaviour in ways one temperature point can't see, but that's an untested
hypothesis; snowfall isn't a feature yet.

## Highest-load days (daily peak, MW)

| Date | Max temp | Actual peak | GBM | Linear (static) | Naive yesterday |
|---|---:|---:|---:|---:|---:|
| 2026-07-02 | 105.2°F | 10,468.3 | 9,954.2 | 10,418.1 | 9,727.2 |
| 2026-07-15 | 98.3°F | 10,313.2 | 10,192.9 | 9,599.1 | 9,331.4 |
| 2026-07-03 | 103.9°F | 10,065.9 | 8,983.3 | 10,203.7 | 10,468.3 |
| 2026-08-07 | 95.4°F | 10,047.1 | 9,971.9 | 9,134.1 | 9,741.7 |
| 2026-06-12 | 92.7°F | 10,014.4 | 9,795.5 | 8,887.0 | 9,789.0 |
| 2026-06-11 | 95.7°F | 9,789.0 | 9,102.1 | 9,319.2 | 8,092.8 |
| 2026-08-06 | 90.6°F | 9,741.7 | 9,323.8 | 8,845.6 | 8,391.5 |
| 2026-07-01 | 96.4°F | 9,727.2 | 9,833.8 | 9,326.5 | 8,969.8 |
| 2026-05-20 | 94.3°F | 9,413.5 | 9,202.2 | 9,151.8 | 8,938.2 |
| 2026-08-10 | 90.7°F | 9,384.1 | 9,453.2 | 8,601.1 | 8,573.6 |

The GBM is closest on 7 of these 10 days. On the other three (07-02, 07-03
and 06-11, where it was 687 MW low) the static linear model is closer. The
two biggest misses are both extremes:

- **2026-07-03** (−1,083 MW, −10.8%). Independence Day was observed that
  Friday, so the major-holiday flag pulls the forecast down. In this case the
  103.9°F heat mattered more than the holiday. The training data has only two
  observed Independence Days (2024 and 2025, max 86.9°F and 82.9°F), so the
  model has no example of a holiday combined with extreme heat.
- **2026-07-02**, the annual peak (−514 MW, −4.9%). The linear model's
  explicit CDD² term extrapolates better here.

## Holidays

Over the 16 holiday and bridge days in the test year, the GBM's MAPE is
**2.32%**, against 2.10% on all other days and 5.06% for the naive-yesterday
forecast on the same holiday days. Some examples (GBM vs naive yesterday):
Christmas 1.66% vs 6.94%, Thanksgiving 2.77% vs 6.93%, Juneteenth 2.79% vs
11.16%, Columbus Day 2.13% vs 7.43%. As expected, NY-only holidays (Lincoln's
Birthday, Election Day) and Veterans Day hardly move load, and naive
yesterday is as good there (1.11%, 0.75%, 1.51%).

## What the model leans on

Permutation importance on the last fold (Nov 2026; increase in MAE of log
load when a feature is shuffled, 5 repeats). The top features are
`load_lag24` 0.046, `hour` 0.038, `dow` 0.011, `is_offday` 0.010,
`load_lag168` 0.009, `load_lag336` 0.004, `temp_day_max` 0.0035 and
`dew_point_2m` 0.0022. November is a mild month, so weather ranks low here.
In a summer fold the ranking would likely differ; that hasn't been measured.

## Implications for Day 3

- Peak days need either a monotonic constraint on temperature or a
  hybrid model (linear CDD terms plus trees on the residual) so the
  forecast keeps rising with heat beyond what the trees have seen.
- Winter errors suggest adding snowfall and wind chill from Open-Meteo.
- Prediction intervals should be wider on hot and holiday days. A
  conformal or quantile approach can be checked on exactly these days.
