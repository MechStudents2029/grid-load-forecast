# Data notes: NYISO load and Open-Meteo weather

Things discovered while building the Day 1 pipeline. Useful if you reuse these
feeds for anything else.

## NYISO zones

NYISO publishes load for 11 load zones (A–K). The `Name` column in the `pal`
files uses short names, not letters:

| Letter | `Name` in CSV | Area |
|---|---|---|
| A | `WEST` | Buffalo / Western NY |
| B | `GENESE` | Genesee (Rochester) |
| C | `CENTRL` | Central (Syracuse) |
| D | `NORTH` | North Country |
| E | `MHK VL` | Mohawk Valley (Utica) |
| F | `CAPITL` | Capital (Albany) |
| G | `HUD VL` | Hudson Valley |
| H | `MILLWD` | Millwood |
| I | `DUNWOD` | Dunwoodie (Westchester) |
| J | `N.Y.C.` | New York City (all five boroughs) |
| K | `LONGIL` | Long Island |

This project uses only `N.Y.C.` (PTID 61761). Note the dots: filtering on
`"NYC"` silently returns nothing.

## Timestamps and DST

- Rows carry Eastern wall-clock time plus a `Time Zone` column of `EDT` or
  `EST`. On the November fall-back day, `01:00`–`01:59` appears twice: first
  flagged `EDT`, then `EST`. Converting with that flag (EDT = UTC−4,
  EST = UTC−5) gives unique UTC instants, so the day has 25 hours. On the
  March spring-forward day there are no `02:xx` rows and the day has 23 hours.
- Checked on real data: 2024-03-10, 2025-03-09 and 2026-03-08 resample to
  23 hours; 2024-11-03 and 2025-11-02 resample to 25 hours, with no gaps.
- `pal` rows are *roughly* every 5 minutes but not on a fixed grid
  (e.g. `00:00:00`, `00:03:22`, ...). Most hours have 12 readings, and a few
  have 14–20. So resampling uses the mean of all readings in each hour, not
  "take the :00, :05, ... samples".
- `palIntegrated` (hourly) uses hour-beginning timestamps with the same
  `EDT`/`EST` flag.

## Missing data

- The November 2026 `pal` monthly zip (fetched 2026-12-07) only contains
  daily files for Nov 19–30. Nov 1–18 is missing, and the individual daily
  CSVs for those dates return 404. The `palIntegrated` zip for the same month
  has all 30 days, so those 433 hours are filled from it (`source` column =
  `palIntegrated`).
- To check that the two feeds agree: for October 2026, where both are
  complete, the hourly means of `pal` and `palIntegrated` differ by 18.8 MW
  MAE / 0.39% MAPE (max 78 MW) over 744 hours. That is small next to the
  roughly 370 MW baseline error.
- The `http://` URLs for `mis.nyiso.com` returned HTTP 500 from this machine,
  but `https://` worked, so the downloader uses HTTPS.

## Open-Meteo

- Requested with `timezone=GMT`. With `timezone=America/New_York` the API
  returns local times, which repeat or skip an hour at DST changes and make
  the join ambiguous.
- The archive snaps (40.71, −74.01) to grid cell (40.74, −74.04), which is
  across the Hudson. The highest test-period value there was 105.2°F on
  2026-07-02. Treat it as a regional temperature signal, not a Central Park
  reading.
- Requested in °F (`temperature_unit=fahrenheit`) so the degree-hour base of
  65°F applies directly.
