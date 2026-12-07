import numpy as np
import pandas as pd
import pytest

from gridload.nyiso import fill_from_integrated, parse_pal, to_hourly


def make_raw(start_local: str, periods: int, tz_flag: str, value=100.0, zone="N.Y.C.",
             step_min=5):
    ts = pd.date_range(start_local, periods=periods, freq=f"{step_min}min")
    vals = value if np.ndim(value) else [value] * periods
    return pd.DataFrame({
        "Time Stamp": ts.strftime("%m/%d/%Y %H:%M:%S"),
        "Time Zone": tz_flag,
        "Name": zone,
        "PTID": 61761,
        "Load": vals,
    })


def test_parse_filters_zone_and_converts_to_utc():
    raw = pd.concat([make_raw("2026-07-01 00:00", 2, "EDT"),
                     make_raw("2026-07-01 00:00", 2, "EDT", zone="WEST")])
    df = parse_pal(raw)
    assert set(df["zone"]) == {"N.Y.C."}
    assert df["ts_utc"].iloc[0] == pd.Timestamp("2026-07-01 04:00", tz="UTC")


def test_parse_handles_integrated_column_name():
    raw = make_raw("2026-01-01 00:00", 1, "EST").rename(columns={"Load": "Integrated Load"})
    df = parse_pal(raw)
    assert df["load_mw"].iloc[0] == 100.0
    assert df["ts_utc"].iloc[0] == pd.Timestamp("2026-01-01 05:00", tz="UTC")


def test_parse_drops_bad_rows():
    raw = make_raw("2026-01-01 00:00", 3, "EST")
    raw["Load"] = raw["Load"].astype(object)
    raw.loc[1, "Load"] = "n/a"
    raw.loc[2, "Time Zone"] = "XYZ"
    assert len(parse_pal(raw)) == 1


def test_resample_hourly_mean():
    vals = list(range(12)) + [100] * 12
    df = parse_pal(make_raw("2026-01-01 00:00", 24, "EST", value=vals))
    h = to_hourly(df)
    assert len(h) == 2
    assert h["load_mw"].iloc[0] == pytest.approx(np.mean(range(12)))
    assert h["load_mw"].iloc[1] == 100
    assert (h["n_samples"] == 12).all()


def test_resample_irregular_timestamps_bucket_by_hour():
    raw = pd.DataFrame({
        "Time Stamp": ["01/01/2026 00:00:00", "01/01/2026 00:03:22", "01/01/2026 00:59:59",
                       "01/01/2026 01:00:00"],
        "Time Zone": "EST", "Name": "N.Y.C.", "PTID": 1, "Load": [10, 20, 30, 50],
    })
    h = to_hourly(parse_pal(raw))
    assert h["load_mw"].tolist() == [20, 50]


def test_dst_fall_back_day_has_25_distinct_hours():
    # 2026-11-01: 01:00-01:59 occurs twice (EDT then EST).
    a = make_raw("2026-11-01 00:00", 24, "EDT", value=1.0)   # 00:00-01:55 EDT
    b = make_raw("2026-11-01 01:00", 23 * 12, "EST", value=2.0)  # 01:00 EST .. 23:55 EST
    h = to_hourly(parse_pal(pd.concat([a, b])))
    assert len(h) == 25
    local = h["ts_local"]
    assert (local.dt.hour == 1).sum() == 2
    assert h["load_mw"].isna().sum() == 0
    # The two 01:00 hours keep their own values rather than being merged.
    ones = h.loc[local.dt.hour == 1, "load_mw"].tolist()
    assert ones == [1.0, 2.0]


def test_dst_spring_forward_day_has_23_hours():
    # 2026-03-08: 02:00 local does not exist.
    a = make_raw("2026-03-08 00:00", 24, "EST")          # 00:00-01:55 EST
    b = make_raw("2026-03-08 03:00", 21 * 12, "EDT")      # 03:00-23:55 EDT
    h = to_hourly(parse_pal(pd.concat([a, b])))
    assert len(h) == 23
    assert h["load_mw"].isna().sum() == 0
    assert 2 not in set(h["ts_local"].dt.hour)


def test_short_gaps_interpolated_long_gaps_left_missing():
    hours = pd.date_range("2026-01-01", periods=12, freq="1h")
    keep = [0, 1, 3, 4, 10, 11]  # gap of 1 (hour 2) and gap of 5 (hours 5-9)
    raw = pd.concat([make_raw(hours[i], 12, "EST", value=float(i)) for i in keep])
    h = to_hourly(parse_pal(raw), max_gap_hours=3)
    assert len(h) == 12
    assert h["load_mw"].iloc[2] == pytest.approx(2.0)
    assert bool(h["interpolated"].iloc[2])
    assert h["load_mw"].iloc[5:10].isna().all()
    assert not h["interpolated"].iloc[5:10].any()


def test_fill_from_integrated_only_fills_empty_hours():
    raw = make_raw("2026-01-01 00:00", 12, "EST", value=10.0)
    raw2 = make_raw("2026-01-01 03:00", 12, "EST", value=40.0)
    h = to_hourly(parse_pal(pd.concat([raw, raw2])), max_gap_hours=0)
    assert h["load_mw"].isna().sum() == 2
    integ = parse_pal(make_raw("2026-01-01 00:00", 4, "EST", value=99.0, step_min=60))
    out = fill_from_integrated(h, integ)
    assert out["load_mw"].tolist() == [10.0, 99.0, 99.0, 40.0]
    assert out["source"].tolist() == ["pal", "palIntegrated", "palIntegrated", "pal"]
