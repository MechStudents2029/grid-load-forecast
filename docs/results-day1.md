# Day 1 results: error analysis

All numbers below were measured with `scripts/baselines.py` (train
2023-12-01 → 2025-11-30, test 2025-12-01 → 2026-11-30, zone N.Y.C.).
Headline table: see the [README](../README.md#results-measured).

## Test MAPE by month (%)

| Month | Linear regression | Naive yesterday |
|---|---:|---:|
| Dec 2025 | 5.95 | 5.71 |
| Jan 2026 | 6.31 | 4.96 |
| Feb 2026 | 6.63 | 4.36 |
| Mar 2026 | 4.54 | 5.22 |
| Apr 2026 | 6.63 | 5.17 |
| May 2026 | 9.92 | 7.84 |
| Jun 2026 | 6.67 | 7.87 |
| Jul 2026 | 6.31 | 8.28 |
| Aug 2026 | 7.08 | 6.75 |
| Sep 2026 | 5.50 | 8.09 |
| Oct 2026 | 4.68 | 5.54 |
| Nov 2026 | 3.85 | 4.35 |

What this shows:

- **Winter goes to the naive model.** Winter load in NYC barely depends on
  temperature (much of the heating is gas, oil or district steam rather than electric), so "same as yesterday"
  captures the calendar and occupancy patterns better than a fixed seasonal
  profile does.
- **Summer goes to the regression.** In June, July and September,
  temperature-driven AC load swings a lot from day to day, and the
  regression beats naive-yesterday by 1–2.6 points.
- **May is the worst month for both** (9.92% / 7.84%). Shoulder-season
  weather flips between heating, nothing and early AC. A single 65°F base
  and one set of coefficients for the whole year can't capture that.

## Peak day

The highest test-period load was **10,468.3 MW on 2026-07-02** (grid-cell max
temperature 105.2°F). That day:

| Model | MAPE | Predicted daily peak (MW) |
|---|---:|---:|
| Linear regression | 4.87% | 10,648.1 |
| Naive yesterday | 12.07% | 9,727.2 |

On the day that matters most, the persistence forecast under-forecast the
peak by about 740 MW. The regression overshot it by about 180 MW.

## Implications for Day 2

- Mix the two signals: give gradient boosting both the lagged load
  (`y[t-24]`, `y[t-168]`) and the degree-hour features. The month table
  shows the two are complementary.
- Add a holiday calendar and month or season interactions so the
  shoulder-season months stop dominating the error.
- The training set has 45 hot days (max ≥ 90°F) and the test set has 23.
  That is enough to report hot-day error but thin for training on, so
  boosting should be checked carefully for overfitting on those days.
