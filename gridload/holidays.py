"""US federal + New York State holiday calendar, rule-based (no dependency, no network).

Observed-date rule (5 U.S.C. 6103 / NY practice): a holiday falling on a
Saturday is observed on the preceding Friday, one on a Sunday on the following
Monday. Load drops on the *observed* weekday, so that is what we flag.

Categories used as model features:

- ``major``  : New Year's Day, Memorial Day, Independence Day, Labor Day,
               Thanksgiving, Christmas -- offices and most businesses close.
- ``minor``  : MLK Day, Presidents' Day, Juneteenth, Columbus Day, Veterans
               Day -- government/banks close, much of the economy does not.
- ``ny``     : NY State-only holidays: Lincoln's Birthday (Feb 12) and
               general Election Day (Tuesday after the first Monday in Nov).
- ``bridge`` : not holidays, but days with holiday-like demand: the Friday
               after Thanksgiving and Christmas Eve / New Year's Eve weekdays.
"""

from __future__ import annotations

import datetime as dt
from typing import Iterable

import pandas as pd

MAJOR = "major"
MINOR = "minor"
NY = "ny"
BRIDGE = "bridge"


def nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th (1-based) given weekday (Mon=0) of a month; n=-1 means the last one."""
    if n > 0:
        d = dt.date(year, month, 1)
        d += dt.timedelta(days=(weekday - d.weekday()) % 7)
        return d + dt.timedelta(weeks=n - 1)
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    d = nxt - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def observed(d: dt.date) -> dt.date:
    """Saturday -> Friday before, Sunday -> Monday after, else unchanged."""
    if d.weekday() == 5:
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def _year_rules(year: int) -> list[tuple[dt.date, str, str]]:
    thanksgiving = nth_weekday(year, 11, 3, 4)
    election = nth_weekday(year, 11, 0, 1) + dt.timedelta(days=1)
    rules = [
        (observed(dt.date(year, 1, 1)), "New Year's Day", MAJOR),
        (nth_weekday(year, 1, 0, 3), "Martin Luther King Jr. Day", MINOR),
        (observed(dt.date(year, 2, 12)), "Lincoln's Birthday (NY)", NY),
        (nth_weekday(year, 2, 0, 3), "Presidents' Day", MINOR),
        (nth_weekday(year, 5, 0, -1), "Memorial Day", MAJOR),
        (observed(dt.date(year, 7, 4)), "Independence Day", MAJOR),
        (nth_weekday(year, 9, 0, 1), "Labor Day", MAJOR),
        (nth_weekday(year, 10, 0, 2), "Columbus Day", MINOR),
        (election, "Election Day (NY)", NY),
        (observed(dt.date(year, 11, 11)), "Veterans Day", MINOR),
        (thanksgiving, "Thanksgiving Day", MAJOR),
        (thanksgiving + dt.timedelta(days=1), "Day after Thanksgiving", BRIDGE),
        (observed(dt.date(year, 12, 25)), "Christmas Day", MAJOR),
    ]
    if year >= 2021:  # Juneteenth became a federal holiday in 2021
        rules.append((observed(dt.date(year, 6, 19)), "Juneteenth", MINOR))
    for d, name in ((dt.date(year, 12, 24), "Christmas Eve"),
                    (dt.date(year, 12, 31), "New Year's Eve")):
        if d.weekday() < 5:
            rules.append((d, name, BRIDGE))
    return rules


def holiday_calendar(years: Iterable[int]) -> pd.DataFrame:
    """DataFrame with columns date, name, kind for every holiday in ``years``.

    A real holiday always wins over a bridge day on the same date (e.g. when
    Christmas on a Saturday is observed on Friday Dec 24). New Year's Day of
    year+1 observed on Dec 31 is included under the year it lands in.
    """
    years = sorted(set(int(y) for y in years))
    rows = []
    for y in range(years[0] - 1, years[-1] + 2):
        rows += _year_rules(y)
    df = pd.DataFrame(rows, columns=["date", "name", "kind"])
    df = df[df["date"].map(lambda d: d.year).isin(years)]
    rank = {MAJOR: 0, MINOR: 1, NY: 2, BRIDGE: 3}
    df = (df.assign(r=df["kind"].map(rank)).sort_values(["date", "r"])
            .drop_duplicates("date").drop(columns="r"))
    return df.reset_index(drop=True)


def holiday_features(local_dates) -> pd.DataFrame:
    """Per-row holiday flags for an array of local calendar dates.

    Columns: hol_major, hol_minor, hol_ny, hol_bridge (0/1), and
    hol_adjacent (1 on the weekday right before/after a major holiday).
    """
    dates = pd.to_datetime(pd.Series(local_dates)).dt.date
    if len(dates) == 0:
        return pd.DataFrame(columns=["hol_major", "hol_minor", "hol_ny", "hol_bridge", "hol_adjacent"])
    years = {d.year for d in dates}
    cal = holiday_calendar(years | {min(years) - 1, max(years) + 1})
    kind = dict(zip(cal["date"], cal["kind"]))
    majors = {d for d, k in kind.items() if k == MAJOR}
    adjacent = {d + dt.timedelta(days=s) for d in majors for s in (-1, 1)} - set(kind)
    out = pd.DataFrame({
        "hol_major": [float(kind.get(d) == MAJOR) for d in dates],
        "hol_minor": [float(kind.get(d) == MINOR) for d in dates],
        "hol_ny": [float(kind.get(d) == NY) for d in dates],
        "hol_bridge": [float(kind.get(d) == BRIDGE) for d in dates],
        "hol_adjacent": [float(d in adjacent and d.weekday() < 5) for d in dates],
    })
    return out
