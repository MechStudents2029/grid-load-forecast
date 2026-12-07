import pandas as pd

from gridload.weather import join_weather, parse_weather


def payload(start="2026-07-01T00:00", n=4):
    times = pd.date_range(start, periods=n, freq="1h").strftime("%Y-%m-%dT%H:%M").tolist()
    return {"hourly": {"time": times, "temperature_2m": [70.0 + i for i in range(n)],
                       "relative_humidity_2m": [50] * n}}


def test_parse_weather_utc_index_and_rename():
    w = parse_weather(payload())
    assert str(w.index.tz) == "UTC"
    assert "temp_f" in w.columns and "temperature_2m" not in w.columns
    assert w["temp_f"].tolist() == [70.0, 71.0, 72.0, 73.0]


def test_join_on_utc_hour_inner():
    w = parse_weather(payload("2026-07-01T04:00", 4))  # 00:00-03:00 EDT
    idx = pd.date_range("2026-07-01 05:00", periods=5, freq="1h", tz="UTC")
    load = pd.DataFrame({"load_mw": range(5)}, index=idx)
    j = join_weather(load, w)
    assert len(j) == 3
    assert j["temp_f"].tolist() == [71.0, 72.0, 73.0]
    assert j["load_mw"].tolist() == [0, 1, 2]
