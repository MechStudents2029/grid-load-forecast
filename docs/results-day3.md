# Day 3 error analysis: sequence model and 80% bands

All numbers below were measured with `python scripts/sequence.py` on the
Day 2 test year (2025-12-01 → 2026-11-30, lead 1 d: issued 00:00 local for
the next 24 h, monthly expanding-window re-fit). The per-day and per-bin
figures are computed from
[`results/day3_demo_forecasts.json`](../results/day3_demo_forecasts.json);
the band is the rolling conformal 80% band around the mean of the GBM and
the sequence MLP unless stated otherwise. Seeds are fixed, and re-running on
the same machine gives the same predictions.

## By month (MAPE, and coverage of the conformal band on the GBM)

| Month | Sequence MLP | GBM (Day 2) | Mean GBM + seq | Conformal-GBM coverage | Width (MW) |
|---|---:|---:|---:|---:|---:|
| 2025-12 | 1.79% | 2.09% | 1.72% | 72.4% | 345.5 |
| 2026-01 | 1.48% | 2.57% | 1.74% | 64.5% | 362.4 |
| 2026-02 | 1.97% | 3.00% | 2.25% | 72.8% | 495.6 |
| 2026-03 | 1.79% | 1.92% | 1.65% | 91.7% | 460.2 |
| 2026-04 | 1.49% | 1.57% | 1.31% | 95.0% | 428.5 |
| 2026-05 | 1.55% | 1.97% | 1.48% | 81.2% | 323.8 |
| 2026-06 | 1.93% | 2.50% | 1.74% | 68.3% | 404.2 |
| 2026-07 | 1.96% | 2.43% | 1.88% | 76.6% | 503.1 |
| 2026-08 | 1.75% | 1.95% | 1.53% | 87.2% | 534.4 |
| 2026-09 | 1.60% | 2.66% | 1.90% | 74.0% | 449.3 |
| 2026-10 | 1.17% | 1.38% | 1.05% | 95.2% | 366.0 |
| 2026-11 | 1.31% | 1.37% | 1.18% | 91.1% | 317.1 |

The sequence model wins every month, by the most in **January–February**
(1.48% vs 2.57%, 1.97% vs 3.00%) — exactly where Day 2 found the GBM weakest.
In Jan, Feb and Sep it is good enough that averaging with the GBM *hurts*
(the mean is worse than the sequence model alone); over the full year the
average still wins narrowly (1.62% vs 1.65%).

Coverage pattern: under-covers when the regime changes (Dec–Feb as heating
starts, June as cooling starts), over-covers in shoulder months right after
a volatile period (Mar–Apr, Oct–Nov), because the 90-day calibration window
still remembers it. That is the price of calibrating on a trailing window
instead of on comparable weather.

## Where the sequence model wins and loses (daily MAPE)

Biggest wins vs the GBM — the GBM's cold-weekend misses from Day 2:

| Date | Max temp | GBM | Sequence |
|---|---:|---:|---:|
| 2026-02-15 | 36.5°F | 7.03% | 1.38% |
| 2026-01-31 | 19.0°F | 6.30% | 0.83% |
| 2026-01-25 | 23.5°F | 6.71% | 1.51% |
| 2026-02-02 | 30.5°F | 4.95% | 0.70% |
| 2026-01-30 | 15.3°F | 5.09% | 0.87% |

The GBM sees yesterday's load only through lags at fixed offsets and a few
daily stats; the sequence model sees the full last week relative to its
latest level, so when a cold snap has already raised the load the evening
before, it carries that level forward.

Biggest losses vs the GBM:

| Date | Max temp | GBM | Sequence |
|---|---:|---:|---:|
| 2026-03-11 | 72.1°F | 1.26% | 3.63% |
| 2026-06-12 | 92.7°F | 1.42% | 3.42% |
| 2026-04-07 | 53.2°F | 1.13% | 3.13% |
| 2026-02-23 | 34.6°F | 3.24% | 5.18% |
| 2026-07-04 | 96.7°F | 1.67% | 3.49% |

These are mostly days whose weather differs sharply from the previous
day (an early-March warm spell, the first 90°F+ day after a mild spell,
Independence Day). There the "carry yesterday's level" bias hurts and the
GBM, which leans more on the target-hour temperature, does better. The two
models' hourly errors are only moderately correlated (ρ = 0.45), which is
why averaging helps.

## Highest-load days (daily peak, MW)

| Date | Max temp | Actual peak | GBM | Sequence | Mean | Band coverage that day |
|---|---:|---:|---:|---:|---:|---:|
| 2026-07-02 | 105.2°F | 10,468.3 | 9,954.2 | 11,564.0 | 10,753.2 | 62.5% |
| 2026-07-15 | 98.3°F | 10,313.2 | 10,192.9 | 10,106.1 | 10,149.5 | 75.0% |
| 2026-07-03 | 103.9°F | 10,065.9 | 8,983.3 | 9,731.6 | 9,355.4 | 12.5% |
| 2026-08-07 | 95.4°F | 10,047.1 | 9,971.9 | 9,620.9 | 9,766.3 | 91.7% |
| 2026-06-12 | 92.7°F | 10,014.4 | 9,795.5 | 9,400.1 | 9,597.8 | 70.8% |
| 2026-06-11 | 95.7°F | 9,789.0 | 9,102.1 | 9,088.6 | 9,025.1 | 8.3% |
| 2026-08-06 | 90.6°F | 9,741.7 | 9,323.8 | 9,514.5 | 9,419.1 | 50.0% |
| 2026-07-01 | 96.4°F | 9,727.2 | 9,833.8 | 10,334.9 | 10,084.4 | 70.8% |
| 2026-05-20 | 94.3°F | 9,413.5 | 9,202.2 | 8,632.7 | 8,899.7 | 54.2% |
| 2026-08-10 | 90.7°F | 9,384.1 | 9,453.2 | 9,165.0 | 9,309.1 | 75.0% |

The sequence model is less biased on peak days (−180.6 MW vs −315.2 MW
averaged over these 10) but much noisier: on the year's peak day it
*over*-forecast by 1,096 MW (+10.5%), after load had already been high on
July 1, while the GBM was 514 MW low. Its top-10 peak-day MAPE (5.25%) is
worse than the GBM's (3.52%). For peak days specifically the GBM is still
the safer single model.

The two days where the band failed worst (2026-06-11, 8.3%; 2026-07-03,
12.5%) are both "surprise" days: an early-season 95.7°F day and
the observed July 4 holiday with 103.9°F heat.

## Coverage by temperature (conformal band on the mean)

| Hour temperature | Hours | Coverage | Mean width (MW) | MAPE (mean model) |
|---|---:|---:|---:|---:|
| ≤ 32°F | 1,406 | 67.8% | 306.7 | 2.01% |
| 32–50°F | 2,111 | 86.5% | 288.0 | 1.40% |
| 50–65°F | 1,959 | 89.8% | 271.9 | 1.30% |
| 65–80°F | 2,487 | 80.4% | 339.3 | 1.65% |
| 80–90°F | 666 | 77.8% | 458.0 | 2.03% |
| > 90°F | 131 | 66.4% | 545.2 | 2.83% |

(Bins are on the temperature of each hour; "hot days" elsewhere are whole
days with a max ≥ 90°F.) Coverage is a U-shape mirror of error: the band is
wider at the extremes, but not wide enough. A natural next step is to
condition the conformal quantile on temperature (e.g. separate calibration
sets for HDD/CDD bins) rather than only on the hour of day.

Coverage by hour of day is flat (80.6%, 80.7%, 82.8%, 82.1% for 00–05,
06–11, 12–17 and 18–23 local); the per-hour calibration already handles the
daily cycle, with widths growing from 200 MW overnight to 413 MW in the
afternoon.
