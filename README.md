# grid-load-forecast

[![CI](https://github.com/MechStudents2029/grid-load-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/grid-load-forecast/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-grid--load--forecast.vercel.app-4cc3c3)](https://grid-load-forecast.vercel.app)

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
first. **Status: Day 4: [live browser demo](https://grid-load-forecast.vercel.app) of the test-year forecasts.**

**Headline (measured, test year Dec 2025 – Nov 2026):** a gradient-boosted
tree model with lagged load, weather and a holiday calendar forecasts the
next day's hourly load at **2.11% MAPE** vs **6.19%** for "same hour
yesterday" and 6.17% for the Day 1 linear model; on 90°F+ days **3.01%**
vs 8.01–8.54%. Day 3 adds a small neural sequence model that reads the past
week and predicts the whole next day: **1.65% MAPE** on its own, **1.62%**
averaged with the GBM, with a conformal **80% band that covers 81.6%** of
actual hours (mean width 319 MW) — but only ~65% on 90°F+ days.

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

## Sequence model + 80% prediction bands (Day 3)

### Sequence model

Instead of hand-picked lags, a small neural network reads the **whole last
week** and emits the **whole next day** in one shot
(`gridload/sequence.py`). One sample per local target day $D$, issued at
origin $o$ (00:00 local on $D$ for lead 1 d, on $D-1$ for lead 2 d):

- **input** $x_D$ (253 numbers): the 168 hourly log-loads observed in
  $[o-168\text{ h}, o)$ written relative to their last-24-h mean
  $\ell_D = \frac{1}{24}\sum_{k=1}^{24}\log y_{o-k}$; $\ell_D$ itself and the
  week's mean relative to it; daily mean/max/min temperature of the 7 history
  days; the target day's 24 hourly temperatures and dew points (weather is
  again treated as a perfect forecast); day-of-week one-hot, holiday flags,
  $\sin/\cos$ of day-of-year;
- **output** $\hat z_D \in \mathbb{R}^{24}$, one value per local-hour slot,
  with $\hat y_{D,h} = \exp(\ell_D + \hat z_{D,h})$. Predicting the *shape*
  relative to the current level, rather than raw MW, lets one network serve
  winter (~5 GW) and summer (~10 GW) days.

DST: the 25-hour day's two 01:00 hours share slot 1; on the 23-hour day the
missing 02:00 slot is interpolated for training only.

The network is a one-hidden-layer MLP (multi-output regression):

$$\hat z = W_2\,\mathrm{ReLU}(W_1 \tilde x + b_1) + b_2,\qquad W_1\in\mathbb{R}^{32\times 253},$$

trained on standardised inputs/targets $\tilde x, \tilde z$ with
$\min_W \frac{1}{2n}\sum_D \lVert \tilde z_D - \hat z_D\rVert^2 + \frac{\lambda}{2n}\lVert W\rVert^2$
($\lambda = 1$), Adam (lr $10^{-3}$), early stopping on the last 15% of
training days, averaged over 5 random seeds (scikit-learn `MLPRegressor`; no
GPU or PyTorch needed — ~4 s per monthly re-fit on CPU). With only ~700–1,050
training days the model has to be small: the width (32) and $\lambda$ were
picked from a 7-config grid on a **pre-test validation window
(Jun–Nov 2025)**, never on the test year (3 seeds per config there,
5 in the final model). A wider net, hidden layers (256, 128) with
$\lambda = 0.01$, overfit: 2.61% vs 2.05% validation MAPE for (32,), $\lambda = 1$.

### Prediction bands

All bands are nominal **80%** (a 10%–90% band), evaluated on the same test
hours. Three ways to build them:

1. **Quantile GBM.** Fit the Day 2 GBM with the *pinball loss* instead of
   squared error. For quantile level $\tau$,
   $$\rho_\tau(u) = \max(\tau u,\ (\tau-1)u),\qquad u = y - q,$$
   whose expected value is minimised exactly at the $\tau$-quantile of $y$.
   One model each for $\tau = 0.1, 0.5, 0.9$ (on log load; log is monotone,
   so quantiles carry over).
2. **Rolling split-conformal** around any point forecast $\hat y$. Score
   past hours by $s_t = |\log y_t - \log \hat y_t|$. For target day $D$ and
   local hour $h$, take the $n=90$ scores of the same hour on days
   $D-90 \dots D-1$ (all observed by $D$'s origin; the backtest starts
   2025-09-01 so 90 out-of-sample days exist on 2025-12-01) and
   $$q_{D,h} = \text{the } \lceil (n+1)(1-\alpha)\rceil / n \text{ empirical quantile},\qquad [\hat y\,e^{-q},\ \hat y\,e^{q}].$$
   If scores are exchangeable this guarantees $\ge 1-\alpha$ coverage with
   no distributional assumption; load errors are not exchangeable
   (seasons, heat waves), so coverage is only approximately nominal — which
   is why it is measured below.
3. **CQR** (conformalized quantile regression): with the raw quantile band
   $[l, u]$, score $s_t = \max(\log l_t - \log y_t,\ \log y_t - \log u_t)$
   and widen (or shrink) both ends by the same rolling quantile $q$.

Band quality: **coverage** (share of actual hours inside, target 80%),
**mean width**, and the **interval score** (lower is better), which
rewards narrow bands but charges $2/\alpha$ per MW of miss:
$$\mathrm{IS} = (u-l) + \tfrac{2}{\alpha}(l-y)\,\mathbb 1[y<l] + \tfrac{2}{\alpha}(y-u)\,\mathbb 1[y>u].$$

### Results (measured)

Run: `python scripts/sequence.py` (≈5–10 min on 8 CPU cores, 15 monthly
re-fits of 9 models; output in
[`results/day3_sequence.json`](results/day3_sequence.json)). Same test year
and hours as Day 2 (2025-12-01 → 2026-11-30, 8,760 h, 23 hot days); the GBM
rows reproduce Day 2 exactly.

| Model | MAPE | MAE (MW) | Hot-day MAPE | Daily-peak MAPE | Top-10 peak days MAPE | Top-10 bias (MW) | Peak-hour hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mean of GBM + sequence, lead 1 d** | **1.62%** | **98.7** | **2.35%** | **1.79%** | 3.94% | −260.5 | 59.5% |
| Sequence MLP, lead 1 d | 1.65% | 101.1 | 2.39% | 2.02% | 5.25% | −180.6 | 56.2% |
| GBM + origin-recent load, lead 1 d | 1.99% | 121.1 | 2.86% | 2.13% | 3.58% | −312.1 | 55.9% |
| GBM (Day 2), lead 1 d | 2.11% | 128.2 | 3.01% | 2.19% | 3.52% | −315.2 | 56.2% |
| Quantile GBM median, lead 1 d | 2.22% | 133.9 | 2.98% | 2.26% | 3.06% | −253.6 | 54.8% |
| Mean of GBM + sequence, lead 2 d | 2.05% | 123.3 | 3.15% | 2.00% | 4.53% | −337.4 | 57.3% |
| Sequence MLP, lead 2 d | 2.34% | 139.2 | 3.17% | 2.32% | 5.28% | −210.8 | 57.8% |
| GBM (Day 2), lead 2 d | 2.47% | 148.4 | 3.69% | 2.44% | 4.90% | −439.5 | 52.6% |
| GBM + origin-recent load, lead 2 d | 2.47% | 148.7 | 3.52% | 2.42% | 4.75% | −450.7 | 53.4% |
| Naive yesterday, lead 1 d | 6.19% | 372.0 | 8.54% | 6.71% | 7.85% | −694.1 | 44.4% |

MAPE by hours since the origin (lead 1 d):

| Hours ahead | Sequence MLP | GBM (Day 2) | GBM + origin-recent | Mean GBM + seq | Naive yesterday |
|---:|---:|---:|---:|---:|---:|
| 1–6 h | 0.84% | 1.99% | 1.71% | 1.21% | 4.66% |
| 7–12 h | 1.61% | 2.05% | 1.93% | 1.54% | 7.39% |
| 13–18 h | 2.20% | 2.31% | 2.26% | 1.95% | 7.26% |
| 19–24 h | 1.94% | 2.10% | 2.07% | 1.76% | 5.45% |

80% bands (lead 1 d):

| Band (nominal 80%) | Coverage | Hot-day coverage | Below / above | Mean width (MW) | Width / load | Interval score (MW) |
|---|---:|---:|---:|---:|---:|---:|
| Quantile GBM 10–90% (raw) | 56.4% | 48.6% | 19.5% / 24.1% | 279.1 | 4.70% | 727.6 |
| Conformal on GBM | 80.9% | 62.3% | 7.1% / 12.0% | 415.3 | 7.10% | 621.0 |
| Conformal on sequence MLP | 81.5% | 65.9% | 9.1% / 9.4% | 334.2 | 5.55% | 471.3 |
| **Conformal on mean GBM + seq** | **81.6%** | 64.7% | 7.5% / 10.9% | **318.7** | **5.39%** | **463.4** |
| CQR (conformalized quantile GBM) | 81.9% | **72.3%** | 7.7% / 10.4% | 468.0 | 7.94% | 642.7 |

Takeaways:

- **The sequence model beats the Day 2 GBM** on overall MAPE (1.65% vs
  2.11%), hot days (2.39% vs 3.01%) and at both leads — but it **loses on
  the highest-load days** (top-10 peak MAPE 5.25% vs 3.52%), and much of its
  edge sits in the first hours after the origin (0.84% vs 1.99% for 1–6 h).
- Part of that edge is *information*, not architecture: the Day 2 GBM
  only uses lags ≥ 24 h from each target hour, while the sequence model sees
  the last hours before midnight. Giving the GBM the same last-observed
  loads (`load_origin-{1,2,3,6,12}h`) closes about a quarter of the gap
  (2.11% → 1.99%), so the rest comes from reading the whole week jointly
  and predicting the day's shape relative to the current level.
- The two models make different mistakes: their plain average is the best
  point forecast (1.62%) and gives the tightest well-calibrated band.
- **Raw quantile GBM bands are badly over-confident** (56% coverage for a
  nominal 80%): trees fit to the training years understate out-of-sample
  error. Conformal calibration on rolling out-of-sample residuals fixes
  overall coverage for every method (80.9–81.9%).
- **Coverage on hot days is still only 62–72%**: the 90-day calibration
  window mixes in mild days, so the bands are too narrow exactly when errors
  are largest. CQR does best there because the quantile model already widens
  its band on hot hours. Monthly coverage of the GBM band ranges from 64.5%
  (Jan 2026) to 95.2% (Oct 2026).
- Per-month results, where the sequence model wins/loses, the top-10 peak
  days and coverage by temperature are in
  [`docs/results-day3.md`](docs/results-day3.md).
- For the Day 4 demo, [`results/day3_demo_forecasts.json`](results/day3_demo_forecasts.json)
  holds every test hour: actual, GBM, sequence, ensemble, band, temperature
  and a hot-day flag.

## Live demo (Day 4)

**<https://grid-load-forecast.vercel.app>** is a static page (Vite + TypeScript, no runtime
dependencies, no API keys) that charts every hour of the test year. It shows the actual load,
the next-day forecasts (GBM, sequence MLP and their mean, each toggleable), the 80% conformal
band, shaded hot days (max ≥ 90°F) and a temperature overlay. Zoom with the wheel, pan by
dragging, or use the Day/Week/Month/Year presets, the date picker, the slider or the hot-day list.
Hovering shows each hour's actual, forecasts, % errors, band and temperature.

[![Demo screenshot: week of 2026-06-29, the heat wave with the test year's peak load](docs/img/demo.png)](https://grid-load-forecast.vercel.app)

- The forecasts are **precomputed** by `scripts/sequence.py` and stored in
  [`results/day3_demo_forecasts.json`](results/day3_demo_forecasts.json). The headline cards
  come from [`results/day3_sequence.json`](results/day3_sequence.json). `web/public/` holds
  byte-identical copies, and a vitest test fails if they drift.
- The browser **recomputes** MAPE, MAE, band coverage and width for whatever window is visible.
  It also recomputes the full-year numbers shown under each card. Vitest checks that the
  TypeScript metrics reproduce the Python results: all three models' MAPE, MAE and hot-day MAPE;
  band coverage overall and on hot days; band width; MAPE by month; and the 23 hot days.
- The default view is the week of the test year's peak hour (10,468 MW, 2026-07-02 15:00 EDT).
  In that week the 80% band covers only 60.1% of hours, which shows the hot-day under-coverage
  noted above.
- How to read the chart: [`docs/web-demo.md`](docs/web-demo.md).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                       # offline, synthetic-data tests
python scripts/baselines.py     # downloads ~28 MB of public data, prints metrics
python scripts/gbm.py           # Day 2 rolling-origin backtest (~1 min, CPU)
python scripts/sequence.py      # Day 3 sequence model + bands (~5-10 min, CPU)
cd web && npm ci && npm test && npm run dev   # Day 4 demo at http://localhost:5173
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
  sequence.py   7-day window -> next-day 24 h MLP (DST-safe slots), rolling re-fit
  intervals.py  pinball loss, interval score, quantile GBM, rolling conformal + CQR
scripts/baselines.py   end-to-end Day 1 evaluation on real data
scripts/gbm.py         end-to-end Day 2 backtest on real data
scripts/sequence.py    end-to-end Day 3 backtest + bands + demo JSON export
tests/                 pytest, synthetic data only (no network)
web/                   Day 4 browser demo (Vite + TS); src/metrics.ts, test/ (vitest), public/ = results copies
```

## Roadmap

- **Day 1 (done):** data pipeline, DST-safe resampling, seasonal-naive + linear baselines, CI.
- **Day 2 (done):** gradient boosting (lagged load, rolling temperature, holidays) with a rolling-origin day-ahead backtest.
- **Day 3 (done):** small sequence model (MLP over the past week) + 80% bands (quantile GBM, rolling conformal, CQR).
- **Day 4 (done):** browser demo chart (actual vs forecast, 80% band, hot-day highlight, temperature) deployed on Vercel: <https://grid-load-forecast.vercel.app>.

## Limitations

- Weather is ERA5-based reanalysis at a single grid point, used as if it were
  a perfect forecast; real day-ahead skill will be lower. This flatters every
  weather-driven model (GBM and linear) relative to the naive baselines, and
  the small lead-1 d vs lead-2 d gap mostly reflects it.
- The holiday calendar is used by the GBM only; the linear baseline still
  treats holidays as ordinary weekdays.
- Monthly re-fits, one test year, one zone (N.Y.C.); GBM hyper-parameters
  are fixed defaults, not tuned; the sequence MLP was tuned only on a
  pre-test window (Jun–Nov 2025) with a 7-config grid.
- Trees cannot extrapolate and shrink rare extremes toward leaf averages:
  the GBM under-forecasts the hottest days' peaks (see 2026-07-02/03).
- The bands are calibrated on the last 90 days of residuals: they hit 80%
  over the year but under-cover hot days (62–72%) and swing between 64% and
  95% by month. Seasonal or temperature-conditioned calibration is untested.
- The sequence model is fed perfect-hindsight weather like the GBM, so its
  bands also exclude weather-forecast error; real-world bands must be wider.
- The sequence model is a plain MLP on a flattened week (no recurrence or
  convolution); with ~3 years of data a GRU/CNN was not tried.
- Behind-the-meter solar and other structural changes are not modelled.
- Not affiliated with NYISO or Con Edison; for research/education only.

## License

MIT — see [LICENSE](LICENSE). Data remain subject to their providers' terms.
