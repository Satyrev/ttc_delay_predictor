"""Pandera schemas for the clean tables."""

import pandas as pd
import pandera.pandas as pa

from ttcdelay.cleaning.codes import CODE_GROUPS
from ttcdelay.cleaning.lines import LINES

BOUNDS = ("N", "S", "E", "W", "B")


TS_MIN = pd.Timestamp("2014-01-01")
MAX_MINUTES = 1440


def ts_in_range(ts: pd.Series) -> pd.Series:
    """True where ``ts`` lies between 2014-01-01 and tomorrow (data cannot be from the future)."""
    upper = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    return (ts >= TS_MIN) & (ts <= upper)


DELAYS_SCHEMA = pa.DataFrameSchema(
    {
        "incident_id": pa.Column("int64"),
        "ts": pa.Column("datetime64[ns]", pa.Check(ts_in_range, element_wise=False)),
        "date": pa.Column(nullable=False),
        "hour": pa.Column("int8", pa.Check.in_range(0, 23)),
        "line": pa.Column(str, pa.Check.isin(LINES)),
        "multi_line": pa.Column(bool),
        "station": pa.Column(str, nullable=True),
        "station_raw": pa.Column(str),
        "code": pa.Column(str, nullable=True),
        "code_group": pa.Column(str, pa.Check.isin(CODE_GROUPS)),
        "code_description": pa.Column(str, nullable=True),
        "code_in_lookup": pa.Column(bool),
        "min_delay": pa.Column("int64", pa.Check.in_range(0, MAX_MINUTES)),
        "min_gap": pa.Column("int64", pa.Check.in_range(0, MAX_MINUTES)),
        "bound": pa.Column(str, pa.Check.isin(BOUNDS), nullable=True),
        "vehicle": pa.Column("Int64", nullable=True),
        "source": pa.Column(str),
    },
    strict=True,
    ordered=True,
    unique=["incident_id", "line"],
)

CODES_SCHEMA = pa.DataFrameSchema(
    {
        "code": pa.Column(str, unique=True, nullable=False),
        "code_group": pa.Column(str, pa.Check.isin(CODE_GROUPS)),
        "description": pa.Column(str, nullable=False),
    }
)

# Value columns may be entirely null (wind, visibility, weather text are empty at
# station 31688), so there is deliberately no non-null check on them.
WEATHER_SCHEMA = pa.DataFrameSchema(
    {
        "ts_local": pa.Column("datetime64[ns]", unique=True),
        "ts_lst": pa.Column("datetime64[ns]"),
        "date": pa.Column(nullable=False),
        "hour": pa.Column("int8", pa.Check.in_range(0, 23)),
        "temp_c": pa.Column(float, pa.Check.in_range(-50, 50), nullable=True),
        "dew_point_c": pa.Column(float, nullable=True),
        "rel_hum_pct": pa.Column(float, pa.Check.in_range(0, 100), nullable=True),
        "precip_mm": pa.Column(float, pa.Check.ge(0), nullable=True),
        "wind_kmh": pa.Column(float, nullable=True),
        "visibility_km": pa.Column(float, nullable=True),
        "pressure_kpa": pa.Column(float, nullable=True),
        "weather_text": pa.Column(nullable=True),
    },
    strict=True,
    ordered=True,
)
