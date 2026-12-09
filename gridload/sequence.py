"""Day-ahead sequence model: past 7 days of hourly load + weather -> next day's 24 hours.

One sample per local (America/New_York) target day D. With forecast origin
``o = local midnight of D - (lead_days - 1) days`` the inputs are

* the 168 hourly log-loads observed in ``[o - 168 h, o)``, expressed relative
  to their last-24 h mean ``level`` (so the network learns *shape*, and the
  absolute level is re-added afterwards),
* ``level`` itself (standardised) and the mean of the 168 h window,
* daily mean / max / min temperature for each of the 7 history days,
* the target day's 24 hourly temperatures and dew points (weather treated
  as a perfect forecast, exactly as for the GBM),
* calendar flags of D: day-of-week one-hot, holiday flags, day-of-year sin/cos.

The target is the vector ``log y_{D,h} - level`` for the 24 *local-hour
slots* h = 0..23. DST days are mapped onto slots: on the 25-hour fall-back
day both 01:00 hours share slot 1 (training target = their mean, prediction
copied to both); on the 23-hour spring-forward day slot 2 does not exist and
is linearly interpolated from slots 1 and 3 for training only.

The network is a small multi-output MLP (scikit-learn ``MLPRegressor``,
squared error on standardised targets, Adam, L2 penalty, early stopping on
the last 15 % of training days) averaged over a few random seeds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .holidays import holiday_features

LOCAL_TZ = "America/New_York"
HISTORY_HOURS = 168
SLOTS = 24


@dataclass
class DayWindows:
    days: list            # local target dates (datetime.date), one per row
    X: np.ndarray         # (n_days, n_features)
    Y: np.ndarray         # (n_days, 24) log-load relative to level; NaN if target unknown
    level: np.ndarray     # (n_days,) mean log-load of the last 24 observed hours
    feature_names: list


def _day_slots(values: pd.Series, local: pd.DatetimeIndex) -> pd.DataFrame:
    """Average a UTC-hourly series into (local date x local hour) slots."""
    frame = pd.DataFrame({"v": values.to_numpy(), "d": local.date, "h": local.hour})
    return frame.groupby(["d", "h"])["v"].mean().unstack("h").reindex(columns=range(SLOTS))


def build_day_windows(df: pd.DataFrame, lead_days: int = 1, history_hours: int = HISTORY_HOURS) -> DayWindows:
    """Build one (X, Y) row per local day of ``df`` that has a full history window.

    ``df`` is UTC-hourly with columns load_mw, temp_f and optionally dew_point_2m.
    Only load observed strictly before the origin enters X.
    """
    if lead_days < 1:
        raise ValueError("lead_days must be >= 1")
    full = pd.date_range(df.index.min(), df.index.max(), freq="1h")
    d = df.reindex(full)
    logy = np.log(d["load_mw"].astype(float)).interpolate(limit=3)
    temp = d["temp_f"].astype(float).interpolate(limit_direction="both")
    dew = (d["dew_point_2m"] if "dew_point_2m" in d else d["temp_f"]).astype(float).interpolate(limit_direction="both")
    local = full.tz_convert(LOCAL_TZ)

    y_slots = _day_slots(logy, local)
    t_slots = _day_slots(temp, local).interpolate(axis=1, limit_direction="both")
    w_slots = _day_slots(dew, local).interpolate(axis=1, limit_direction="both")
    pos = pd.Series(np.arange(len(full)), index=full)

    dates = list(y_slots.index)
    hol = holiday_features(dates)
    rows, ys, levels, kept = [], [], [], []
    for i, D in enumerate(dates):
        origin = (pd.Timestamp(D) - pd.Timedelta(days=lead_days - 1)).tz_localize(LOCAL_TZ)
        o = origin.tz_convert("UTC")
        if o not in pos.index:
            continue
        j = int(pos[o])
        if j < history_hours:
            continue
        hist = logy.iloc[j - history_hours:j].to_numpy()
        if np.isnan(hist).any():
            continue
        htemp = temp.iloc[j - history_hours:j].to_numpy().reshape(-1, 24)
        level = hist[-24:].mean()
        doy = pd.Timestamp(D).day_of_year
        dow = np.zeros(7)
        dow[pd.Timestamp(D).day_of_week] = 1.0
        x = np.concatenate([
            hist - level,
            [level, hist.mean() - level],
            htemp.mean(1), htemp.max(1), htemp.min(1),
            t_slots.loc[D].to_numpy(), w_slots.loc[D].to_numpy(),
            dow, hol.iloc[i].to_numpy(dtype=float),
            [np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)],
        ])
        if np.isnan(x).any():
            continue
        target = y_slots.loc[D].interpolate(limit_area="inside").to_numpy() - level
        rows.append(x)
        ys.append(target)
        levels.append(level)
        kept.append(D)
    nd = history_hours // 24
    names = ([f"load_rel_t-{history_hours - k}h" for k in range(history_hours)] + ["level", "week_mean_rel"]
             + [f"temp_{s}_day-{nd - k}" for s in ("mean", "max", "min") for k in range(nd)]
             + [f"temp_h{h}" for h in range(SLOTS)] + [f"dew_h{h}" for h in range(SLOTS)]
             + [f"dow_{k}" for k in range(7)] + list(hol.columns) + ["doy_sin", "doy_cos"])
    X = np.array(rows) if rows else np.empty((0, len(names)))
    Y = np.array(ys) if ys else np.empty((0, SLOTS))
    return DayWindows(kept, X, Y, np.array(levels), names)


def slots_to_hours(days, pred_slots: np.ndarray, index: pd.DatetimeIndex) -> pd.Series:
    """Map per-day slot predictions (already in MW) back onto UTC hours of ``index``."""
    local = index.tz_convert(LOCAL_TZ)
    lut = pd.DataFrame(pred_slots, index=pd.Index(days))
    dd, hh = local.date, local.hour
    known = pd.Index(days)
    out = np.full(len(index), np.nan)
    ok = known.get_indexer(dd)
    m = ok >= 0
    out[m] = lut.to_numpy()[ok[m], hh[m]]
    return pd.Series(out, index=index)


class SequenceMLP:
    """Seed-averaged multi-output MLP on standardised windows."""

    def __init__(self, hidden=(32,), alpha=1.0, seeds=(0, 1, 2, 3, 4), max_iter=400, lr=1e-3):
        self.hidden, self.alpha, self.seeds, self.max_iter, self.lr = hidden, alpha, seeds, max_iter, lr

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "SequenceMLP":
        m = np.isfinite(Y).all(1)
        X, Y = X[m], Y[m]
        self.xs_ = StandardScaler().fit(X)
        self.ys_ = StandardScaler().fit(Y)
        Xs, Ys = self.xs_.transform(X), self.ys_.transform(Y)
        self.nets_ = []
        for s in self.seeds:
            net = MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha, learning_rate_init=self.lr,
                               max_iter=self.max_iter, early_stopping=True, validation_fraction=0.15,
                               n_iter_no_change=25, random_state=s, shuffle=True)
            self.nets_.append(net.fit(Xs, Ys))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self.xs_.transform(X)
        z = np.mean([n.predict(Xs).reshape(len(X), -1) for n in self.nets_], axis=0)
        return self.ys_.inverse_transform(z)


def rolling_sequence_predict(win: DayWindows, folds, index: pd.DatetimeIndex, make_model=SequenceMLP) -> pd.Series:
    """Monthly expanding-window refit (same folds as the GBM backtest).

    A day is in fold [a, b) if its local midnight is; the model for that
    fold is trained on days whose *whole target day* ended by ``a``.
    """
    days = pd.DatetimeIndex([pd.Timestamp(d).tz_localize(LOCAL_TZ) for d in win.days]).tz_convert("UTC")
    day_end = pd.DatetimeIndex([(pd.Timestamp(d) + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
                                for d in win.days]).tz_convert("UTC")
    preds = []
    for a, b in folds:
        tr = np.asarray(day_end <= a)
        te = np.asarray((days >= a) & (days < b))
        if not te.any():
            continue
        model = make_model().fit(win.X[tr], win.Y[tr])
        rel = model.predict(win.X[te])
        mw = np.exp(rel + win.level[te][:, None])
        hours = index[(index >= a) & (index < b)]
        preds.append(slots_to_hours([d for d, k in zip(win.days, te) if k], mw, hours))
    return pd.concat(preds).sort_index()
