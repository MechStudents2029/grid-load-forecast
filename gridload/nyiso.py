"""NYISO real-time actual load ("pal") download, parsing and hourly resampling.

Source: NYISO MIS public CSVs, https://mis.nyiso.com/public/P-58Blist.htm
Monthly zips live at https://mis.nyiso.com/public/csv/pal/YYYYMM01pal_csv.zip and
contain one CSV per day with ~5-minute rows per zone:

    "Time Stamp","Time Zone","Name","PTID","Load"
    "10/01/2026 00:03:22","EDT","N.Y.C.",61761,4901.2

Timestamps are local Eastern wall-clock time; the "Time Zone" column (EDT/EST)
disambiguates the repeated hour on the November DST fall-back day, so we convert
every row to UTC using that column instead of guessing.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://mis.nyiso.com/public/csv/pal"
INTEGRATED_URL = "https://mis.nyiso.com/public/csv/palIntegrated"
NYC_ZONE = "N.Y.C."
TZ_OFFSETS_HOURS = {"EDT": -4, "EST": -5}
LOCAL_TZ = "America/New_York"


def month_starts(start: str, end: str) -> list[pd.Timestamp]:
    """First-of-month timestamps covering [start, end]."""
    s = pd.Timestamp(start).to_period("M")
    e = pd.Timestamp(end).to_period("M")
    return [p.to_timestamp() for p in pd.period_range(s, e, freq="M")]


def download_month(month: pd.Timestamp, cache_dir: str | Path = "data/nyiso",
                   session: requests.Session | None = None,
                   integrated: bool = False) -> Path:
    """Download one monthly zip into cache_dir (skips if already cached).

    ``integrated=False`` -> 5-minute "pal" file; ``True`` -> hourly
    "palIntegrated" file (used as a fallback when pal days are missing).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    kind, base = ("palIntegrated", INTEGRATED_URL) if integrated else ("pal", BASE_URL)
    name = f"{month:%Y%m}01{kind}_csv.zip"
    path = cache_dir / name
    if path.exists() and path.stat().st_size > 0:
        return path
    sess = session or requests.Session()
    resp = sess.get(f"{base}/{name}", timeout=60)
    resp.raise_for_status()
    tmp = path.with_suffix(".part")
    tmp.write_bytes(resp.content)
    tmp.replace(path)
    return path


def read_zip(path: str | Path) -> pd.DataFrame:
    """Read every daily CSV inside a monthly pal zip into one raw DataFrame."""
    frames = []
    with zipfile.ZipFile(path) as zf:
        for member in sorted(zf.namelist()):
            if member.lower().endswith(".csv"):
                frames.append(pd.read_csv(io.BytesIO(zf.read(member))))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def parse_pal(raw: pd.DataFrame, zone: str | None = NYC_ZONE) -> pd.DataFrame:
    """Normalise raw pal rows to columns [ts_utc, zone, load_mw].

    Local wall-clock time + EDT/EST flag -> exact UTC instant. Rows with an
    unknown zone flag or non-numeric load are dropped.
    """
    df = raw.rename(columns={"Time Stamp": "ts_local", "Time Zone": "tz",
                             "Name": "zone", "Load": "load_mw",
                             "Integrated Load": "load_mw"})
    if zone is not None:
        df = df[df["zone"] == zone]
    df = df[df["tz"].isin(TZ_OFFSETS_HOURS)].copy()
    local = pd.to_datetime(df["ts_local"], format="%m/%d/%Y %H:%M:%S")
    offset = pd.to_timedelta(df["tz"].map(TZ_OFFSETS_HOURS), unit="h")
    df["ts_utc"] = (local - offset).dt.tz_localize("UTC")
    df["load_mw"] = pd.to_numeric(df["load_mw"], errors="coerce")
    df = df.dropna(subset=["load_mw"])
    return df[["ts_utc", "zone", "load_mw"]].sort_values("ts_utc").reset_index(drop=True)


def to_hourly(df: pd.DataFrame, max_gap_hours: int = 3,
              min_samples: int = 1) -> pd.DataFrame:
    """Resample ~5-minute load to hourly mean MW on a complete UTC hourly index.

    * Each hour is labelled by its start (interval-beginning) in UTC.
    * Hours with fewer than ``min_samples`` readings are treated as missing.
    * Gaps of up to ``max_gap_hours`` consecutive hours are linearly
      interpolated; longer gaps stay NaN (and are dropped later by callers).
    Returns columns: load_mw, n_samples, interpolated, ts_local.
    """
    s = df.set_index("ts_utc")["load_mw"]
    hourly = s.resample("1h").agg(["mean", "count"])
    hourly.columns = ["load_mw", "n_samples"]
    full = pd.date_range(hourly.index.min(), hourly.index.max(), freq="1h", tz="UTC")
    hourly = hourly.reindex(full)
    hourly["n_samples"] = hourly["n_samples"].fillna(0).astype(int)
    hourly.loc[hourly["n_samples"] < min_samples, "load_mw"] = np.nan
    missing = hourly["load_mw"].isna()
    # Only interpolate runs of NaN no longer than max_gap_hours.
    run_id = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(run_id).transform("sum")
    fillable = missing & (run_len <= max_gap_hours)
    interp = hourly["load_mw"].interpolate(method="linear", limit_area="inside")
    hourly.loc[fillable, "load_mw"] = interp[fillable]
    hourly["interpolated"] = fillable & hourly["load_mw"].notna()
    hourly.index.name = "ts_utc"
    hourly["source"] = np.where(hourly["n_samples"] >= min_samples, "pal", "")
    hourly["ts_local"] = hourly.index.tz_convert(LOCAL_TZ)
    return hourly


def fill_from_integrated(hourly: pd.DataFrame, integrated: pd.DataFrame) -> pd.DataFrame:
    """Fill hours that have *no* 5-minute readings with NYISO's own hourly
    integrated load (palIntegrated, hour-beginning timestamps). Hours that were
    only linearly interpolated are replaced too, since a measured value beats
    an interpolated one."""
    out = hourly.copy()
    integ = integrated.set_index("ts_utc")["load_mw"]
    integ = integ[~integ.index.duplicated()].reindex(out.index)
    need = (out["n_samples"] == 0) & integ.notna()
    out.loc[need, "load_mw"] = integ[need]
    out.loc[need, "interpolated"] = False
    out.loc[need, "source"] = "palIntegrated"
    return out


def load_nyc_hourly(start: str, end: str, cache_dir: str | Path = "data/nyiso",
                    zone: str = NYC_ZONE, fallback: bool = True) -> pd.DataFrame:
    """Download (cached) + parse + resample NYC zone load between start and end.

    If ``fallback`` is set, any month whose 5-minute file is missing days is
    patched from the hourly palIntegrated file for the same month.
    """
    session = requests.Session()
    months = month_starts(start, end)
    parts = [parse_pal(read_zip(download_month(m, cache_dir, session)), zone) for m in months]
    hourly = to_hourly(pd.concat(parts, ignore_index=True))
    lo = pd.Timestamp(start, tz=LOCAL_TZ).tz_convert("UTC")
    hi = (pd.Timestamp(end, tz=LOCAL_TZ) + pd.Timedelta(days=1)).tz_convert("UTC")
    full = pd.date_range(lo, hi, freq="1h", tz="UTC", inclusive="left")
    hourly = hourly.reindex(full)
    hourly["n_samples"] = hourly["n_samples"].fillna(0).astype(int)
    hourly["interpolated"] = hourly["interpolated"].fillna(False).astype(bool)
    hourly["source"] = hourly["source"].fillna("")
    hourly["ts_local"] = hourly.index.tz_convert(LOCAL_TZ)
    hourly.index.name = "ts_utc"
    if fallback:
        gap_months = sorted({pd.Timestamp(t.year, t.month, 1)
                             for t in hourly.loc[hourly["n_samples"] == 0, "ts_local"]})
        if gap_months:
            integ = pd.concat([parse_pal(read_zip(download_month(m, cache_dir, session, True)), zone)
                               for m in gap_months], ignore_index=True)
            hourly = fill_from_integrated(hourly, integ)
    return hourly
