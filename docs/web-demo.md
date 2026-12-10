# Reading the Day 4 web demo

Live: <https://grid-load-forecast.vercel.app> · source: [`web/`](../web)

## What is on the chart

| Element | Meaning |
|---|---|
| White line | Actual hourly load of NYISO zone N.Y.C. (MW). Each hour is the mean of the ~5-minute `pal` readings in that hour. |
| Orange line | **Gradient boosting** (`gbm [lead 1d]`): Day 2 model, refit monthly. |
| Purple line | **Sequence MLP** (`sequence_mlp [lead 1d]`): Day 3 model that reads the past week (168 h) and outputs all 24 hours of the next day. |
| Teal line | **Ensemble**: the plain mean of the two. |
| Teal shaded area | **80% prediction band** around the ensemble: rolling conformal, calibrated per local hour on the previous 90 days of out-of-sample errors. Roughly 8 hours in 10 should fall inside it. |
| Red background | **Hot day**: local calendar day whose maximum hourly temperature is ≥ 90°F. The whole day is shaded, not just the hot hours. |
| Dashed red line, right axis | Hourly temperature (°F) at the Open-Meteo grid point for lower Manhattan. The faint horizontal line marks 90°F. |

Every forecast is **lead 1 day**. It is issued at 00:00 New York time and covers the next 24
hours, using only load observed before that origin. So the 23:00 forecast was made 23 hours
earlier. Times are New York wall-clock (EST/EDT, shown bottom right). The 23-hour spring-forward
day and the 25-hour fall-back day are handled, and the chart's x-axis is true elapsed time.

## Controls

- **Forecast** checkboxes: show or hide each model. Window metrics update to match.
- **Layers**: band, temperature and hot-day shading.
- **Window**: Day / Week / Month / Year presets, a start-date picker, and ◀ ▶ buttons that move
  one window. The slider under the controls scrolls through the year. The mouse wheel zooms
  around the cursor (12 hours to the full year), dragging pans, and ← → nudge by a quarter window.
- **Jump to hot day**: centres a week on any of the 23 hot days, listed with their max
  temperature and peak load.
- **Hover**: the hour's actual load, each forecast with its signed % error, the band limits
  (inside or outside), and the temperature.
- URL: `?d=2026-07-14` opens the week starting that date; `?d=year` opens the full year.

## Precomputed vs computed live

| Shown | Source |
|---|---|
| Hourly actuals, forecasts, band, temperature, hot-day flag | **Precomputed** by `scripts/sequence.py` into `results/day3_demo_forecasts.json` (8,760 test hours, Dec 2025 – Nov 2026). |
| Headline cards (MAPE, MAE, hot-day MAPE, naive baseline, band coverage/width) | **Precomputed**: read from `results/day3_sequence.json` (`overall`, `bands_lead1d`). |
| "browser recompute" under each card | **Live**: the same metric recomputed in TypeScript from the hourly file, as a visible check. |
| Window line under the chart (MAPE, MAE, hot-hour MAPE, band coverage/width, peak, max temperature) | **Live**: computed in the browser for the visible range. |
| MAPE by month | **Precomputed**: `by_month` in `results/day3_sequence.json`. |

No model runs in the browser and nothing is fetched from a third party. The page loads two
static JSON files (~650 kB) from the same origin. `web/public/` holds byte-identical copies of
the two results files. `web/test/metrics.test.ts` fails if they drift, or if the TypeScript
metrics stop reproducing the Python numbers (MAPE, MAE, hot-day MAPE, band coverage overall and
on hot days, band width, MAPE by month, number of hot days).

## Things to look at

- **Default view: the week of 2026-06-29.** The test year's peak, 10,468 MW, came at 15:00 EDT
  on 2026-07-02. Five of the seven days are hot. The GBM misses the two biggest daily peaks by
  -514 MW (Jul 2) and -1,083 MW (Jul 3), because trees cannot extrapolate. The sequence model
  overshoots Jul 2 by +1,096 MW. Their mean (+285 MW, -711 MW) partly cancels
  the two errors. The band covers only ~60% of that week's hours: the 90-day calibration window is dominated by milder days, so the band is too
  narrow exactly when errors are largest. Over the year it covers 81.6% overall and 64.7% on
  hot days.
- **Year view** shows the seasonal shape: a winter heating hump, a mild spring and autumn, and
  summer peaks, with hot days falling between April and August, mostly in June–August.
- **Month bars**: GBM error is highest in Jan–Feb 2026 (2.57%, 3.00%). The sequence model is
  more even across the year.

## Caveats

The weather inputs are reanalysis values used as if they were perfect forecasts, so all
weather-driven models, and their bands, look better than they would in live use. See
*Limitations* in the [README](../README.md#limitations).
