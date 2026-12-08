import datetime as dt

import pytest

from gridload.holidays import holiday_calendar, holiday_features, nth_weekday, observed

D = dt.date


@pytest.mark.parametrize("args,expected", [
    ((2026, 1, 0, 3), D(2026, 1, 19)),   # MLK Day: 3rd Monday of January
    ((2026, 5, 0, -1), D(2026, 5, 25)),  # Memorial Day: last Monday of May
    ((2026, 11, 3, 4), D(2026, 11, 26)), # Thanksgiving: 4th Thursday
    ((2026, 9, 0, 1), D(2026, 9, 7)),    # Labor Day
    ((2026, 12, 4, -1), D(2026, 12, 25)),
])
def test_nth_weekday(args, expected):
    assert nth_weekday(*args) == expected


def test_observed_weekend_shift():
    assert observed(D(2026, 7, 4)) == D(2026, 7, 3)    # Saturday -> Friday
    assert observed(D(2027, 7, 4)) == D(2027, 7, 5)    # Sunday -> Monday
    assert observed(D(2026, 12, 25)) == D(2026, 12, 25)


def test_known_2026_calendar():
    cal = holiday_calendar([2026])
    got = dict(zip(cal["date"], cal["kind"]))
    assert got[D(2026, 7, 3)] == "major"           # Independence Day observed
    assert got[D(2026, 11, 26)] == "major"         # Thanksgiving
    assert got[D(2026, 11, 27)] == "bridge"        # day after
    assert got[D(2026, 11, 3)] == "ny"             # NY Election Day
    assert got[D(2026, 6, 19)] == "minor"          # Juneteenth
    assert cal["date"].is_unique


def test_real_holiday_beats_bridge_day():
    # Christmas 2027 is a Saturday -> observed Fri Dec 24, which must be
    # "major", not the Christmas Eve bridge day.
    got = dict(zip(*holiday_calendar([2027])[["date", "kind"]].T.values))
    assert got[D(2027, 12, 24)] == "major"
    # New Year's Day 2028 (Saturday) is observed on Fri Dec 31, 2027.
    assert got[D(2027, 12, 31)] == "major"


def test_no_juneteenth_before_2021():
    cal = holiday_calendar([2019])
    assert "Juneteenth" not in set(cal["name"])


def test_holiday_features_flags_and_adjacency():
    dates = [D(2026, 11, 25), D(2026, 11, 26), D(2026, 11, 27), D(2026, 11, 28), D(2026, 12, 1)]
    f = holiday_features(dates)
    assert f["hol_major"].tolist() == [0, 1, 0, 0, 0]
    assert f["hol_bridge"].tolist() == [0, 0, 1, 0, 0]
    # Wednesday before Thanksgiving is adjacent; Friday after is a bridge day instead.
    assert f["hol_adjacent"].tolist() == [1, 0, 0, 0, 0]
