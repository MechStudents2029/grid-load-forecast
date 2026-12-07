"""Open-Meteo historical weather (ERA5-based archive), no API key required.

API docs: https://open-meteo.com/en/docs/historical-weather-api
Data licence: CC BY 4.0 (attribution: "Weather data by Open-Meteo.com").

We request hourly data in GMT (UTC) rather than America/New_York: local-time
output has a duplicated 01:00 on the fall-back day and a missing 02:00 in
spring, which makes joins ambiguous. UTC hours join 1:1 with the UTC-indexed
NYISO load.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
NYC_LAT, NYC_LON = 40.71, -74.01
DEFAULT_VARS = ("temperature_2m", "relative_humidity_2m", "dew_point_2m")


def fetch_weather_json(start: str, end: str, lat: float = NYC_LAT, lon: float = NYC_LON,
                       variables=DEFAULT_VARS, cache_dir: str | Path = "data/weather") -> dict:
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "hourly": ",".join(variables),
        "temperature_unit": "fahrenheit",
        "timezone": "GMT",
    }
    key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
    cache = Path(cache_dir) / f"openmeteo_{start}_{end}_{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    resp = requests.get(ARCHIVE_URL, params=params, timeout=120)
    resp.raise_for_status()
    payload = resp.json()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload))
    return payload


def parse_weather(payload: dict) -> pd.DataFrame:
    """Open-Meteo JSON (timezone=GMT) -> DataFrame indexed by UTC hour."""
    hourly = dict(payload["hourly"])
    times = pd.to_datetime(hourly.pop("time")).tz_localize("UTC")
    df = pd.DataFrame(hourly, index=times)
    df.index.name = "ts_utc"
    if "temperature_2m" in df:
        df = df.rename(columns={"temperature_2m": "temp_f"})
    return df


def load_weather(start: str, end: str, **kw) -> pd.DataFrame:
    # Pad by a day on each side so local-day boundaries are fully covered in UTC.
    s = (pd.Timestamp(start) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    e = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return parse_weather(fetch_weather_json(s, e, **kw))


def join_weather(load: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Inner-join hourly load and weather on the UTC hour index."""
    out = load.join(weather, how="inner")
    return out
