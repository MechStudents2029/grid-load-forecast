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
first. **Status: in progress — Day 2 (gradient boosting + rolling-origin backtest).**

**Headline (measured, test year Dec 2025 – Nov 2026):** a gradient-boosted
tree model with lagged load, weather and a holiday calendar forecasts the
next day's hourly load at **2.11% MAPE** vs **6.19%** for "same hour
yesterday" and 6.17% for the Day 1 linear model; on 90°F+ days **3.01%**
vs 8.01–8.54%.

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

## Gradient boosting (Day 2)

**Model.** Gradient boosting builds an additive model of $M$ small
regression trees,

$$F_M(x) = F_0 + \sum_{m=1}^{M} \nu\, f_m(x),$$

where each new tree $f_m$ is fit to the negative gradient of the loss at the
current predictions (for squared error, simply the residuals
$r_i = z_i - F_{m-1}(x_i)$), and $\nu$ is the learning rate. We use
scikit-learn's `HistGradientBoostingRegressor` (features bucketed into ≤255
histogram bins, so each split search is $O(\text{bins})$ instead of
$O(n)$; it also routes missing values natively). The target is
$z = \log y$, so trees model *relative* deviations — closer to what MAPE
scores — and the forecast is $\hat y = e^{F_M(x)}$.
Fixed hyper-parameters (not tuned on the test year): $\nu=0.05$, $M=600$,
≤31 leaves per tree, ≥20 samples per leaf, L2 = 1.0. CPU fit: ~2 s per fold.

**Forecast setup (no look-ahead).** All hours of local day $D$ share one
origin: 00:00 local on $D$ (*lead 1 d*, horizons 1–24 h) or 00:00 on $D-1$
(*lead 2 d*, horizons 25–48 h — earlier than NYISO's ~05:00 day-ahead market
close). Load at hour $s$ is known iff it ended by the origin; any lag that
isn't is set to missing (this matters on the 25-hour DST fall-back day). So
lead 1 d only uses lags ≥ 24 h and lead 2 d only lags ≥ 48 h.

**Features** (`gridload/gbm_features.py`):

- load: $y_{t-24}$, $y_{t-48}$, $y_{t-72}$, $y_{t-168}$, $y_{t-336}$
  (subject to the lead) and mean/max/min load of the last complete day;
- weather at the target hour: temperature, HDD, CDD, dew point, humidity,
  temperature 1 h / 3 h / 24 h earlier, 24 h and 72 h rolling means, the
  target day's max/min temperature;
- calendar (local): hour, day of week, month, day of year, weekend, and a
  rule-based **US federal + NY State holiday calendar**
  (`gridload/holidays.py`: observed-date rules, major/minor/NY-only flags,
  bridge days like the Friday after Thanksgiving, and days adjacent to major
  holidays).

**Rolling-origin backtest.** Expanding window: at the start of each of the
12 test months every model is re-fit on all data before that month, then
forecasts every day of the month from that day's origin. The linear model
is evaluated both re-fit monthly and as the Day 1 static fit.

**Peak-day metrics.** For each local day, compare the forecast daily maximum
with the actual daily maximum: daily-peak MAPE, mean absolute peak error,
the same over the 10 highest-load days of the test year (with mean signed
bias: negative = under-forecast), and how often the forecast peak lands in
the right hour.

## Results (measured)

Run: `python scripts/gbm.py` (≈1 min on 8 CPU cores; output in
[`results/day2_gbm.json`](results/day2_gbm.json)). Same test year and data as
Day 1: 2025-12-01 → 2026-11-30, 8,760 h, 23 hot days.

| Model | MAPE | MAE (MW) | Hot-day MAPE | Daily-peak MAPE | Top-10 peak days MAPE | Top-10 bias (MW) | Peak-hour hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GBM, lead 1 d** | **2.11%** | **128.2** | **3.01%** | **2.19%** | **3.52%** | −315.2 | 56.2% |
| GBM, lead 2 d | 2.47% | 148.4 | 3.69% | 2.44% | 4.90% | −439.5 | 52.6% |
| Naive yesterday, lead 1 d ($y_{t-24}$) | 6.19% | 372.0 | 8.54% | 6.71% | 7.85% | −694.1 | 44.4% |
| Naive yesterday, lead 2 d ($y_{t-48}$) | 9.53% | 570.2 | 15.35% | 10.53% | 15.76% | −1560.9 | 40.8% |
| Naive last week ($y_{t-168}$) | 8.80% | 538.5 | 19.51% | 9.18% | 23.58% | −2334.7 | 51.2% |
| Linear regression, monthly re-fit | 6.24% | 367.6 | 8.48% | 6.58% | 5.84% | −547.8 | 35.3% |
| Linear regression, Day 1 static fit | 6.17% | 363.5 | 8.01% | 6.59% | 5.17% | −404.5 | 34.8% |

GBM MAPE by hours since the origin (lead 1 d):

| Horizon | GBM | Naive yesterday | Linear (re-fit) |
|---:|---:|---:|---:|
| 1–6 h | 1.99% | 4.66% | 6.33% |
| 7–12 h | 2.05% | 7.39% | 5.58% |
| 13–18 h | 2.31% | 7.26% | 7.51% |
| 19–24 h | 2.10% | 5.45% | 5.54% |

(With one origin per day, horizon is confounded with time of day: 13–18 h
is the afternoon peak.)

Takeaways:

- Lagged load + weather + calendar cuts MAPE by about two thirds versus
  every Day 1 baseline, and holds up on hot days (3.0%).
- Moving the origin a day earlier (lead 2 d) costs only ~0.36 pp, because the
  weather features carry most of the day-specific signal — which also means
  real-world skill depends heavily on the weather forecast (see limitations).
- All models **under-forecast the highest peaks**: on the 10 highest-load days
  GBM is 315 MW low on average. Its worst miss is 2026-07-03 (actual peak
  10,066 MW at 103.9°F, forecast 8,983 MW): Independence Day was *observed*
  that Friday, the holiday flag pulls the forecast down, but the heat kept
  load near record. On the year's peak day, 2026-07-02 (10,468 MW, 105.2°F),
  GBM forecast 9,954 MW (−4.9%), while the linear model got 10,418 MW.
  Trees predict leaf averages, so rare extremes get shrunk toward typical
  hot days: the training window has only a few hours above 100°F (max
  104.7°F, June 2025), and peak days are exactly those extremes.
- Per-month errors, the 10 highest-load days, holiday-day errors and feature
  importance are in [`docs/results-day2.md`](docs/results-day2.md).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                       # offline, synthetic-data tests
python scripts/baselines.py     # downloads ~28 MB of public data, prints metrics
python scripts/gbm.py           # Day 2 rolling-origin backtest (~1 min, CPU)
```

## Layout

```
gridload/
  nyiso.py      download, parse (EDT/EST -> UTC), hourly resample, gap handling
  weather.py    Open-Meteo archive client (cached), UTC join
  features.py   degree hours + calendar design matrix
  baselines.py  seasonal naive, horizon-aware naive, OLS model
  holidays.py   rule-based US federal + NY State holiday calendar
  gbm_features.py  leakage-safe lag/weather/calendar features per forecast origin
  gbm.py        HistGradientBoostingRegressor on log load
  backtest.py   monthly expanding-window rolling origin, daily-peak metrics
  metrics.py    MAE, MAPE
scripts/baselines.py   end-to-end Day 1 evaluation on real data
scripts/gbm.py         end-to-end Day 2 backtest on real data
tests/                 pytest, synthetic data only (no network)
```

## Roadmap

- **Day 1 (done):** data pipeline, DST-safe resampling, seasonal-naive + linear baselines, CI.
- **Day 2 (done):** gradient boosting (lagged load, rolling temperature, holidays) with a rolling-origin day-ahead backtest.
- **Day 3:** small sequence model + uncertainty bands (quantile loss / conformal intervals).
- **Day 4:** browser demo chart (actual vs forecast, hot-day highlight) deployed on Vercel.

## Limitations

- Weather is ERA5-based reanalysis at a single grid point, used as if it were
  a perfect forecast; real day-ahead skill will be lower. This flatters every
  weather-driven model (GBM and linear) relative to the naive baselines, and
  the small lead-1 d vs lead-2 d gap mostly reflects it.
- The holiday calendar is used by the GBM only; the linear baseline still
  treats holidays as ordinary weekdays.
- Monthly re-fits, one test year, one zone (N.Y.C.); GBM hyper-parameters
  are fixed defaults, not tuned, and there is no uncertainty estimate yet.
- Trees cannot extrapolate and shrink rare extremes toward leaf averages:
  the GBM under-forecasts the hottest days' peaks (see 2026-07-02/03).
- Behind-the-meter solar and other structural changes are not modelled.
- Not affiliated with NYISO or Con Edison; for research/education only.

## License

MIT — see [LICENSE](LICENSE). Data remain subject to their providers' terms.
