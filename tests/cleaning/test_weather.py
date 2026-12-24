from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from ttcdelay.cleaning.schemas import WEATHER_SCHEMA
from ttcdelay.cleaning.weather import WEATHER_COLUMNS, load_weather, lst_to_local

HEADER = (
    '"Longitude (x)","Latitude (y)","Station Name","Climate ID","Date/Time (LST)",'
    '"Year","Month","Day","Time (LST)","Flag","Temp (°C)","Temp Flag",'
    '"Dew Point Temp (°C)","Dew Point Temp Flag","Rel Hum (%)","Rel Hum Flag",'
    '"Precip. Amount (mm)","Precip. Amount Flag","Wind Dir (10s deg)","Wind Dir Flag",'
    '"Wind Spd (km/h)","Wind Spd Flag","Visibility (km)","Visibility Flag",'
    '"Stn Press (kPa)","Stn Press Flag","Hmdx","Hmdx Flag","Wind Chill","Wind Chill Flag",'
    '"Weather"'
)
NOW = datetime(2030, 1, 1)


def _row(ts: str, temp: str = "5.0", precip: str = "0.0") -> str:
    cells = [""] * 31
    cells[4] = ts
    cells[10] = temp
    cells[12] = "1.0"
    cells[14] = "70"
    cells[16] = precip
    cells[24] = "101.2"
    return ",".join(f'"{c}"' for c in cells)


def _write(tmp_path: Path, name: str, timestamps: list[str], **kw: str) -> Path:
    station = tmp_path / "31688"
    station.mkdir(exist_ok=True)
    text = "\n".join([HEADER, *(_row(t, **kw) for t in timestamps)]) + "\n"
    (station / name).write_text(text, encoding="utf-8-sig")
    return tmp_path


def _month(year: int, month: int) -> list[str]:
    start = pd.Timestamp(year, month, 1)
    hours = pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="h", inclusive="left")
    return [h.strftime("%Y-%m-%d %H:%M") for h in hours]


def test_weather_lst_to_local_summer_shift():
    assert lst_to_local(pd.Series(["2024-07-01 00:00"])).iloc[0] == pd.Timestamp("2024-07-01 01:00")


def test_weather_lst_to_local_winter_unchanged():
    assert lst_to_local(pd.Series(["2024-01-01 00:00"])).iloc[0] == pd.Timestamp("2024-01-01 00:00")


def test_weather_fall_back_hour_deduplicated(tmp_path):
    _write(tmp_path, "2024-11.csv", ["2024-11-03 00:00", "2024-11-03 01:00", "2024-11-03 02:00"])
    df, report = load_weather(tmp_path, 31688, now=NOW)
    assert report.counts["weather_dst_duplicates_dropped"] == 1
    assert df["ts_local"].is_unique
    assert list(df["ts_local"]) == [
        pd.Timestamp("2024-11-03 01:00"),
        pd.Timestamp("2024-11-03 02:00"),
    ]
    # first row kept: the EDT hour, i.e. LST 00:00
    assert df["ts_lst"].iloc[0] == pd.Timestamp("2024-11-03 00:00")


def test_load_weather_reads_bom_and_renames(tmp_path):
    _write(tmp_path, "2024-01.csv", _month(2024, 1))
    df, _ = load_weather(tmp_path, 31688, now=NOW)
    assert list(df.columns) == ["ts_local", "ts_lst", "date", "hour", *WEATHER_COLUMNS.values()]
    assert not any("\ufeff" in c for c in df.columns)
    assert len(df) == 31 * 24
    assert df["temp_c"].iloc[0] == 5.0
    assert df["date"].iloc[0] == date(2024, 1, 1)
    assert df["ts_local"].is_monotonic_increasing


def test_load_weather_summer_row_shifted(tmp_path):
    _write(tmp_path, "2024-07.csv", ["2024-07-01 00:00"])
    df, _ = load_weather(tmp_path, 31688, now=NOW)
    assert df["ts_local"].iloc[0] == pd.Timestamp("2024-07-01 01:00")
    assert df["ts_lst"].iloc[0] == pd.Timestamp("2024-07-01 00:00")
    assert df["hour"].iloc[0] == 1


def test_load_weather_reports_missing_hours(tmp_path):
    _write(tmp_path, "2024-01.csv", _month(2024, 1))
    _write(tmp_path, "2024-03.csv", _month(2024, 3))
    _, report = load_weather(tmp_path, 31688, now=datetime(2024, 4, 1, 0, 30))
    assert report.counts["weather_missing_hours"] == 29 * 24
    assert report.examples["weather_missing_hours"] == ["2024-02"]


def test_load_weather_all_null_wind_is_valid(tmp_path):
    _write(tmp_path, "2024-01.csv", _month(2024, 1))
    df, report = load_weather(tmp_path, 31688, now=NOW)
    WEATHER_SCHEMA.validate(df)
    assert report.counts["weather_null_share_wind_kmh"] == 1.0
    assert report.counts["weather_null_share_temp_c"] == 0.0


def test_load_weather_drops_future_rows(tmp_path):
    _write(tmp_path, "2024-01.csv", _month(2024, 1), temp="")
    df, report = load_weather(tmp_path, 31688, now=datetime(2024, 1, 10, 12, 30))
    assert df["ts_lst"].max() == pd.Timestamp("2024-01-10 12:00")
    assert report.counts["weather_future_rows_dropped"] == 31 * 24 - (9 * 24 + 13)
    # past hours with null values are kept
    assert report.counts["weather_null_share_temp_c"] == 1.0
    assert report.counts["weather_missing_hours"] == 0
    assert report.counts["weather_rows"] == len(df)


def test_weather_schema_rejects_out_of_range_temp(tmp_path):
    _write(tmp_path, "2024-01.csv", ["2024-01-01 00:00"], temp="99")
    with pytest.raises(Exception, match="temp_c"):
        load_weather(tmp_path, 31688, now=NOW)


def test_load_weather_missing_station_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_weather(tmp_path, 31688)


def test_load_weather_empty_station_dir_raises(tmp_path):
    (tmp_path / "31688").mkdir()
    with pytest.raises(FileNotFoundError):
        load_weather(tmp_path, 31688)


def test_dst_duplicate_is_not_counted_as_missing_hour(tmp_path):
    _write(tmp_path, "2024-11.csv", _month(2024, 11))
    _, report = load_weather(tmp_path, 31688, now=datetime(2024, 11, 30, 23, 30))
    assert report.counts["weather_dst_duplicates_dropped"] == 1
    assert report.counts["weather_missing_hours"] == 0


def test_load_weather_future_cutoff_uses_local_clock_in_summer(tmp_path):
    # 12:30 EDT is 11:30 LST: LST 12:00 is local 13:00 and must be dropped.
    _write(tmp_path, "2024-07.csv", _month(2024, 7))
    now = datetime(2024, 7, 10, 12, 30)
    df, report = load_weather(tmp_path, 31688, now=now)
    assert df["ts_local"].max() == pd.Timestamp("2024-07-10 12:00")
    assert df["ts_lst"].max() == pd.Timestamp("2024-07-10 11:00")
    assert (df["ts_local"] <= now).all()
    assert report.counts["weather_missing_hours"] == 0


def test_load_weather_counts_missing_latest_month(tmp_path):
    # The 2024-03 download failed: hours up to the time of the run are missing.
    _write(tmp_path, "2024-01.csv", _month(2024, 1))
    _write(tmp_path, "2024-02.csv", _month(2024, 2))
    _, report = load_weather(tmp_path, 31688, now=datetime(2024, 3, 3, 0, 30))
    # now = 2024-03-03 00:30 EST -> last expected LST hour 2024-03-03 00:00
    assert report.counts["weather_missing_hours"] == 2 * 24 + 1
    assert report.examples["weather_missing_hours"] == ["2024-03"]


def test_load_weather_counts_missing_first_months(tmp_path):
    # The configured start is 2024-01 but the 2024-01 download failed.
    _write(tmp_path, "2024-02.csv", _month(2024, 2))
    _, report = load_weather(
        tmp_path, 31688, now=datetime(2024, 2, 29, 23, 30), expected_start=datetime(2024, 1, 1)
    )
    assert report.counts["weather_missing_hours"] == 31 * 24
    assert report.examples["weather_missing_hours"] == ["2024-01"]
