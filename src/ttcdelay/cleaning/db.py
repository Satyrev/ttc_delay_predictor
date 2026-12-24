"""Atomic DuckDB build with explicit column types, and CSV export."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import duckdb
import pandas as pd

_TEXT = "VARCHAR"
_DELAYS = {
    "incident_id": "BIGINT",
    "ts": "TIMESTAMP",
    "date": "DATE",
    "hour": "INTEGER",
    "line": _TEXT,
    "multi_line": "BOOLEAN",
    "station": _TEXT,
    "station_raw": _TEXT,
    "code": _TEXT,
    "code_group": _TEXT,
    "code_description": _TEXT,
    "code_in_lookup": "BOOLEAN",
    "min_delay": "BIGINT",
    "min_gap": "BIGINT",
    "bound": _TEXT,
    "vehicle": "BIGINT",
    "source": _TEXT,
}
_WEATHER = {
    "ts_local": "TIMESTAMP",
    "ts_lst": "TIMESTAMP",
    "date": "DATE",
    "hour": "INTEGER",
    **dict.fromkeys(
        [
            "temp_c",
            "dew_point_c",
            "rel_hum_pct",
            "precip_mm",
            "wind_kmh",
            "visibility_km",
            "pressure_kpa",
        ],
        "DOUBLE",
    ),
    "weather_text": _TEXT,
}
COLUMN_TYPES: dict[str, dict[str, str]] = {
    "delays": _DELAYS,
    "delay_codes": dict.fromkeys(["code", "description", "source", "code_group"], _TEXT),
    "weather_hourly": _WEATHER,
    "data_quality": {"check_name": _TEXT, "value": "DOUBLE", "detail": _TEXT},
}


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _select(name: str, df: pd.DataFrame) -> str:
    types = COLUMN_TYPES.get(name, {})
    cols = [f"CAST({_q(c)} AS {types[c]}) AS {_q(c)}" if c in types else _q(c) for c in df.columns]
    return f"SELECT {', '.join(cols)} FROM df"


def write_tables(db_path: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Build all tables in a temp file, then atomically replace ``db_path``."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".duckdb.tmp")
    wal = Path(f"{tmp}.wal")
    tmp.unlink(missing_ok=True)
    wal.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    try:
        for name, df in tables.items():
            con.register("df", df)
            con.execute(f"CREATE TABLE {_q(name)} AS {_select(name, df)}")
            con.unregister("df")
        con.close()
        try:
            os.replace(tmp, db_path)
        except OSError as exc:
            raise RuntimeError(
                f"cannot replace {db_path}: is it open in a notebook or another program?"
            ) from exc
    except BaseException:
        try:
            con.close()
        except duckdb.Error:
            pass
        tmp.unlink(missing_ok=True)
        wal.unlink(missing_ok=True)
        raise
    _remove_target_wal(db_path)


def _remove_target_wal(db_path: Path) -> None:
    """Remove a leftover WAL of the old target after the replace has succeeded.

    A WAL left by a crashed read-write session would be replayed against the new
    file and make it unopenable. The new database is already in place, so a locked
    WAL is a warning with instructions, not a failure.
    """
    target_wal = Path(f"{db_path}.wal")
    try:
        target_wal.unlink(missing_ok=True)
    except OSError as exc:
        warnings.warn(
            f"new database written to {db_path}, but could not remove the stale "
            f"{target_wal} ({exc}). Close any program using it and delete it before "
            "opening the database.",
            stacklevel=3,
        )


def export_csv(db_path: Path, out_dir: Path) -> list[Path]:
    """Write every table to ``out_dir/<table>.csv`` (with header); read-only."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=True)
    paths: list[Path] = []
    try:
        names = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        for name in names:
            path = out_dir / f"{name}.csv"
            try:
                target = path.as_posix().replace("'", "''")
                con.execute(f"COPY {_q(name)} TO '{target}' (HEADER)")
            except (duckdb.Error, OSError) as exc:
                raise RuntimeError(
                    f"cannot write {path}: is it open in Excel or another program?"
                ) from exc
            paths.append(path)
    finally:
        con.close()
    return paths
