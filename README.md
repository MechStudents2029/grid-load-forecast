# grid-load-forecast

**Forecasting New York City's hourly electricity demand from free, public data.**

NYC's grid zone ("N.Y.C.", NYISO Zone J) draws roughly 4–11 GW depending on the
hour and the weather. Getting tomorrow's load right matters to:

- **Grid operators (NYISO)** — scheduling generation and reserves a day ahead;
  under-forecasting a heat wave means expensive last-minute peakers or worse.
- **Utilities (Con Edison) and planners** — staffing, demand-response calls,
  and sizing infrastructure for peak days.
- **NYC residents during heat waves** — the hottest days are when demand peaks,
  networks are most stressed, and outages are most dangerous. A forecast that
  is good on average but bad on 90°F+ days is not good enough, so this project
  reports hot-day error separately.

This repo builds the forecasting stack step by step, with honest baselines
first. **Status: in progress — Day 1 (data pipeline + baselines).**

## Data

| Source | What | Access | Licence / terms |
|---|---|---|---|
| [NYISO real-time actual load (`pal`)](https://mis.nyiso.com/public/P-58Blist.htm) | ~5-minute load per zone, monthly zips at `https://mis.nyiso.com/public/csv/pal/YYYYMM01pal_csv.zip` | public, no key | Publicly posted by NYISO; use subject to the [NYISO website terms](https://www.nyiso.com/legal-notice) |
| [NYISO integrated actual load (`palIntegrated`)](https://mis.nyiso.com/public/P-58Blist.htm) | hourly integrated load per zone — used **only** to fill hours missing from `pal` | public, no key | same as above |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | hourly temperature (°F), relative humidity, dew point for lat 40.71, lon −74.01 | public, no key | [CC BY 4.0](https://open-meteo.com/en/license) — weather data by Open-Meteo.com |

Downloads are cached in `data/` (gitignored). Notes:

- NYISO timestamps are Eastern wall-clock with an explicit `EDT`/`EST` column.
  Every row is converted to an exact UTC instant using that flag, so the
  25-hour fall-back day and the 23-hour spring-forward day are handled without
  guessing. All joins happen on UTC hours; local time is only used for
  calendar features.
- `pal` timestamps are not exactly on a 5-minute grid (e.g. `00:03:22`), so
  each hour's load is the **mean of all readings whose timestamp falls in
  that hour** (hour-beginning label).
- Hours with no readings are left missing; gaps of ≤ 3 h are linearly
  interpolated, longer gaps are filled from NYISO's own hourly
  `palIntegrated` file when available, otherwise dropped.
- **Source quirk found:** NYISO's November 2026 `pal` zip only contains
  Nov 19–30 (Nov 1–18 is absent and the daily CSVs 404). Those 433 hours were
  filled from `palIntegrated`. On October 2026, where both exist, hourly
  means of `pal` and `palIntegrated` agree to 0.39% MAPE (18.8 MW MAE).
- Open-Meteo is requested in GMT rather than `America/New_York` because
  local-time output repeats/skips an hour at DST transitions; the API snaps
  the point to its nearest grid cell (40.74, −74.04).

## Baselines (Day 1)

**Seasonal naive.** With hourly load $y_t$:

- *same hour yesterday:* $\hat y_t = y_{t-24}$
- *same hour last week:* $\hat y_t = y_{t-168}$

For a forecast made $h$ hours ahead, only values already observed at the
forecast origin can be used, so the lag becomes $p \lceil h/p \rceil$ for
period $p \in \{24, 168\}$ (e.g. a 48 h-ahead "yesterday" forecast uses $y_{t-48}$).

**Degree hours.** With temperature $T_t$ in °F and the standard base $b = 65$°F:

$$\mathrm{HDD}_t = \max(0,\ b - T_t), \qquad \mathrm{CDD}_t = \max(0,\ T_t - b)$$

Demand rises on both sides of ~65°F (heating, then much more steeply, air
conditioning), which a single linear temperature term can't capture.

**Linear regression.** Features $x_t$: intercept, local hour-of-day dummies
(23), day-of-week dummies (6), hour × weekend dummies (23), HDD, CDD, HDD²,
CDD², and CDD × weekday-business-hours (8:00–20:00). Coefficients by
ordinary least squares:

$$\hat\beta = \arg\min_\beta \lVert y - X\beta \rVert_2^2 = (X^\top X)^{-1} X^\top y$$

solved with `numpy.linalg.lstsq` (SVD, numerically safer than forming
$(X^\top X)^{-1}$).

**Metrics.** Over $n$ test hours,

$$\mathrm{MAE} = \frac{1}{n}\sum_t |y_t - \hat y_t| \ \text{(MW)}, \qquad
\mathrm{MAPE} = \frac{100\%}{n}\sum_t \frac{|y_t - \hat y_t|}{|y_t|}$$

**Hot days** = local calendar days whose maximum hourly temperature is ≥ 90°F.

## Results (measured)

Run: `python scripts/baselines.py` (downloads real data; output also saved to
[`results/day1_baselines.json`](results/day1_baselines.json)).

- Data: 2023-12-01 → 2026-11-30 (America/New_York), zone N.Y.C., 26,304 hours.
- Train: 2023-12-01 → 2025-11-30 (17,544 h). Test: 2025-12-01 → 2026-11-30 (8,760 h).
- Test set: mean load 5,827.3 MW, peak 10,468.3 MW, 23 hot days (max ≥ 90°F).

| Model | MAPE | MAE (MW) | Hot-day MAPE |
|---|---:|---:|---:|
| Seasonal naive — same hour yesterday | 6.19% | 372.0 | 8.54% |
| Seasonal naive — same hour last week | 8.80% | 538.5 | 19.51% |
| Linear regression (HDD/CDD + calendar) | **6.17%** | **363.5** | **8.01%** |

MAPE by forecast horizon:

| Horizon | Naive yesterday | Naive last week | Linear regression* |
|---:|---:|---:|---:|
| 1 h | 6.19% | 8.80% | 6.17% |
| 24 h | 6.19% | 8.80% | 6.17% |
| 48 h | 9.53% | 8.80% | 6.17% |
| 168 h | 8.80% | 8.80% | 6.17% |

\*The regression uses the **observed** temperature at the target hour, so it
does not degrade with horizon here; in real use it would consume a weather
forecast and be somewhat worse. Naive-yesterday is identical for 1 h and 24 h
because both must use the value from 24 h earlier.

Takeaways: the weekly naive falls apart on hot days (19.5% MAPE) because a
heat wave rarely lines up with last week's weather; a temperature-aware model
is the obvious fix, and even a linear one already edges out "same as
yesterday" while not needing yesterday's load at all.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                       # offline, synthetic-data tests
python scripts/baselines.py     # downloads ~28 MB of public data, prints metrics
```

## Layout

```
gridload/
  nyiso.py      download, parse (EDT/EST -> UTC), hourly resample, gap handling
  weather.py    Open-Meteo archive client (cached), UTC join
  features.py   degree hours + calendar design matrix
  baselines.py  seasonal naive, horizon-aware naive, OLS model
  metrics.py    MAE, MAPE
scripts/baselines.py   end-to-end Day 1 evaluation on real data
tests/                 pytest, synthetic data only (no network)
```

## Roadmap

- **Day 1 (done):** data pipeline, DST-safe resampling, seasonal-naive + linear baselines, CI.
- **Day 2:** gradient boosting (lagged load, rolling temperature, holidays) with a proper rolling-origin day-ahead evaluation.
- **Day 3:** small sequence model + uncertainty bands (quantile loss / conformal intervals).
- **Day 4:** browser demo chart (actual vs forecast, hot-day highlight) deployed on Vercel.

## Limitations

- Weather is ERA5-based reanalysis at a single grid point, used as if it were
  a perfect forecast; real day-ahead skill will be lower.
- No holiday calendar yet (holidays look like weekdays to the linear model).
- One train/test split, not a rolling-origin backtest; one zone (N.Y.C.) only.
- Behind-the-meter solar and other structural changes are not modelled.
- Not affiliated with NYISO or Con Edison; for research/education only.

## License

MIT — see [LICENSE](LICENSE). Data remain subject to their providers' terms.
