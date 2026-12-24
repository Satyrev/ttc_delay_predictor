"""The line-hour grid shared by the EDA and the feature table.

The grid is ``weather_hourly`` hours x the four lines, so hours without any delay count as
zeros. ``line_hours_sql`` builds it as a plain SELECT; callers wrap it in a view or a query.
The subway is closed overnight, so ``is_service_hour`` marks the hours the feature table keeps.
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

SIGNIFICANT_MINUTES = 10
MAJOR_MINUTES = 30
LINES = ("1", "2", "3", "4")
# Lines not listed here run to the end of the grid, max(delays.date).
LINE_LAST_DAY: dict[str, date] = {"3": date(2023, 7, 24)}

# Hours with no service every day, and the extra hours closed on (calendar) Sundays.
CLOSED_HOURS = frozenset({2, 3, 4})
SUNDAY_CLOSED_HOURS = frozenset({5, 6})

ALLOWED_WEATHER_COLUMNS = frozenset({"temp_c", "precip_mm", "rel_hum_pct", "pressure_kpa"})


def _grid_end_case() -> str:
    whens = " ".join(
        f"WHEN '{line}' THEN DATE '{day.isoformat()}'" for line, day in LINE_LAST_DAY.items()
    )
    return f"CASE l.line {whens} ELSE e.last_day END"


def line_hours_sql(weather_cols: tuple[str, ...] = ("temp_c", "precip_mm")) -> str:
    """SELECT for the grid: one row per line per weather hour.

    Columns: ``line, date, hour, ts_local, *weather_cols, max_delay, hit``.
    """
    unknown = [c for c in weather_cols if c not in ALLOWED_WEATHER_COLUMNS]
    if unknown:
        raise ValueError(
            f"unknown weather column(s) {unknown}; choose from {sorted(ALLOWED_WEATHER_COLUMNS)}"
        )
    values = ", ".join(f"('{line}')" for line in LINES)
    weather = "".join(f", w.{c}" for c in weather_cols)
    return f"""
        WITH ends AS (SELECT max(date) AS last_day FROM delays),
        l(line) AS (VALUES {values}),
        h AS (
            SELECT line, date, hour, max(min_delay) AS max_delay FROM delays GROUP BY ALL
        )
        SELECT l.line, w.date, w.hour, w.ts_local{weather},
               coalesce(h.max_delay, 0) AS max_delay,
               CAST(coalesce(h.max_delay, 0) >= {SIGNIFICANT_MINUTES} AS INTEGER) AS hit
        FROM weather_hourly w
        CROSS JOIN l CROSS JOIN ends e
        LEFT JOIN h ON h.line = l.line AND h.date = w.date AND h.hour = w.hour
        WHERE w.date <= {_grid_end_case()}
    """


def is_service_hour(date: pd.Series, hour: pd.Series) -> pd.Series:
    """True where the subway runs. ``date`` is datetime64; Sunday is the calendar day."""
    closed = hour.isin(CLOSED_HOURS) | ((date.dt.day_of_week == 6) & hour.isin(SUNDAY_CLOSED_HOURS))
    return ~closed


def hits_outside_grid(con: duckdb.DuckDBPyConnection) -> int:
    """Count in-service ``(line, date, hour)`` hits in ``delays`` that the grid lacks."""
    closed = ", ".join(str(h) for h in sorted(CLOSED_HOURS))
    sunday_closed = ", ".join(str(h) for h in sorted(SUNDAY_CLOSED_HOURS))
    return con.execute(
        f"""
        WITH g AS (SELECT line, date, hour FROM ({line_hours_sql()})),
        h AS (
            SELECT DISTINCT line, date, hour FROM delays
            WHERE min_delay >= {SIGNIFICANT_MINUTES}
              AND hour NOT IN ({closed})
              AND NOT (isodow(date) = 7 AND hour IN ({sunday_closed}))
        )
        SELECT count(*) FROM h ANTI JOIN g USING (line, date, hour)
        """
    ).fetchone()[0]
