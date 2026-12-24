import duckdb
import pandas as pd
import pytest

from ttcdelay.cleaning import db
from ttcdelay.cleaning.db import export_csv, write_tables


def _count(path, table):
    con = duckdb.connect(str(path), read_only=True)
    try:
        return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


def _types(path, table):
    con = duckdb.connect(str(path), read_only=True)
    try:
        return {r[0]: r[1] for r in con.execute(f"DESCRIBE {table}").fetchall()}
    finally:
        con.close()


def test_write_tables_creates_db_with_tables(tmp_path):
    path = tmp_path / "sub" / "x.duckdb"
    write_tables(path, {"a": pd.DataFrame({"x": [1, 2, 3]}), "b": pd.DataFrame({"y": ["p"]})})
    assert _count(path, "a") == 3
    assert _count(path, "b") == 1
    assert not path.with_suffix(".duckdb.tmp").exists()


def test_write_tables_keeps_old_db_when_build_fails(tmp_path):
    path = tmp_path / "x.duckdb"
    write_tables(path, {"t": pd.DataFrame({"x": [1]})})
    with pytest.raises(Exception):  # noqa: B017
        write_tables(path, {"t": pd.DataFrame({"x": [1, 2]}), "bad": object()})
    assert _count(path, "t") == 1
    assert not path.with_suffix(".duckdb.tmp").exists()


def test_write_tables_locked_target_raises_clear_error(tmp_path, monkeypatch):
    def locked(src, dst):
        raise PermissionError("locked")

    monkeypatch.setattr(db.os, "replace", locked)
    with pytest.raises(RuntimeError, match="open in a notebook"):
        write_tables(tmp_path / "x.duckdb", {"t": pd.DataFrame({"x": [1]})})


def test_export_csv_writes_one_csv_per_table(tmp_path):
    path = tmp_path / "x.duckdb"
    write_tables(path, {"a": pd.DataFrame({"x": [1, 2]}), "b": pd.DataFrame({"y": ["p"]})})
    out = tmp_path / "data"
    paths = export_csv(path, out)
    assert sorted(p.name for p in paths) == ["a.csv", "b.csv"]
    lines = (out / "a.csv").read_text().splitlines()
    assert lines[0] == "x"
    assert len(lines) == 3
    assert len((out / "b.csv").read_text().splitlines()) == 2


def test_export_csv_locked_file_raises_clear_error(tmp_path, monkeypatch):
    path = tmp_path / "x.duckdb"
    write_tables(path, {"a": pd.DataFrame({"x": [1]})})
    real_connect = duckdb.connect

    class Wrapper:
        def __init__(self, con):
            self.con = con

        def execute(self, sql, *a):
            if sql.startswith("COPY"):
                raise duckdb.IOException("cannot open file: used by another process")
            return self.con.execute(sql, *a)

        def close(self):
            self.con.close()

    monkeypatch.setattr(db.duckdb, "connect", lambda *a, **k: Wrapper(real_connect(*a, **k)))
    with pytest.raises(RuntimeError, match="open in Excel"):
        export_csv(path, tmp_path / "data")


def test_typed_tables_have_explicit_types_even_when_all_null(tmp_path):
    path = tmp_path / "x.duckdb"
    ts = pd.to_datetime(["2024-01-01 10:00"])
    delays = pd.DataFrame(
        {
            "incident_id": pd.array([1], dtype="int64"),
            "ts": ts,
            "date": [ts[0].date()],
            "hour": pd.array([10], dtype="int8"),
            "line": ["1"],
            "multi_line": [False],
            "station": pd.Series([None], dtype=object),
            "station_raw": ["X"],
            "code": pd.Series([None], dtype=object),
            "code_group": ["unknown"],
            "code_description": pd.Series([None], dtype=object),
            "code_in_lookup": [False],
            "min_delay": [0],
            "min_gap": [0],
            "bound": pd.Series([None], dtype=object),
            "vehicle": pd.array([None], dtype="Int64"),
            "source": ["s"],
        }
    )
    codes = pd.DataFrame(
        {"code": ["A"], "description": ["d"], "source": ["csv"], "code_group": ["other"]}
    )
    weather = pd.DataFrame(
        {
            "ts_local": ts,
            "ts_lst": ts,
            "date": [ts[0].date()],
            "hour": pd.array([10], dtype="int8"),
            **{
                c: [float("nan")]
                for c in [
                    "temp_c",
                    "dew_point_c",
                    "rel_hum_pct",
                    "precip_mm",
                    "wind_kmh",
                    "visibility_km",
                    "pressure_kpa",
                ]
            },
            "weather_text": pd.Series([None], dtype=object),
        }
    )
    quality = pd.DataFrame({"check_name": ["a"], "value": [1.0], "detail": [""]})
    write_tables(
        path,
        {
            "delays": delays,
            "delay_codes": codes,
            "weather_hourly": weather,
            "data_quality": quality,
        },
    )
    d = _types(path, "delays")
    for c in ["station", "station_raw", "bound", "code", "code_description", "source", "line"]:
        assert d[c] == "VARCHAR", c
    assert d["code_group"] == "VARCHAR"
    assert d["ts"] == "TIMESTAMP"
    assert d["date"] == "DATE"
    assert d["incident_id"] == "BIGINT"
    assert d["hour"] == "INTEGER"
    assert d["min_delay"] == "BIGINT" and d["min_gap"] == "BIGINT"
    assert d["vehicle"] == "BIGINT"
    assert d["multi_line"] == "BOOLEAN" and d["code_in_lookup"] == "BOOLEAN"
    c = _types(path, "delay_codes")
    assert set(c.values()) == {"VARCHAR"}
    w = _types(path, "weather_hourly")
    assert w["ts_local"] == "TIMESTAMP" and w["ts_lst"] == "TIMESTAMP"
    assert w["date"] == "DATE" and w["hour"] == "INTEGER"
    assert w["weather_text"] == "VARCHAR"
    for col in ["temp_c", "wind_kmh", "visibility_km", "pressure_kpa", "precip_mm"]:
        assert w[col] == "DOUBLE", col
    q = _types(path, "data_quality")
    assert q == {"check_name": "VARCHAR", "value": "DOUBLE", "detail": "VARCHAR"}


def test_export_csv_path_with_single_quote_and_quoted_table_name(tmp_path):
    path = tmp_path / "x.duckdb"
    write_tables(path, {'we"ird': pd.DataFrame({"x": [1]})})
    assert _count(path, '"we""ird"') == 1
    write_tables(path, {"t": pd.DataFrame({"x": [1]})})
    out = tmp_path / "O'Brien"
    paths = export_csv(path, out)
    assert paths[0].read_text().splitlines()[0] == "x"


def test_write_tables_removes_stale_wal(tmp_path):
    path = tmp_path / "x.duckdb"
    wal = tmp_path / "x.duckdb.tmp.wal"
    wal.write_text("stale")
    with pytest.raises(Exception):  # noqa: B017
        write_tables(path, {"bad": object()})
    assert not wal.exists()


def test_write_tables_removes_leftover_target_wal(tmp_path):
    path = tmp_path / "x.duckdb"
    write_tables(path, {"old": pd.DataFrame({"x": [1]})})
    wal = tmp_path / "x.duckdb.wal"
    wal.write_bytes(b"garbage from a crashed session")
    write_tables(path, {"new": pd.DataFrame({"x": [1, 2]})})
    assert not wal.exists()
    assert _count(path, "new") == 2


def test_write_tables_locked_target_wal_warns_but_succeeds(tmp_path, monkeypatch):
    target = tmp_path / "x.duckdb"
    write_tables(target, {"t": pd.DataFrame({"a": [1]})})
    stale = tmp_path / "x.duckdb.wal"
    stale.write_bytes(b"garbage")
    real_unlink = db.Path.unlink

    def locked_unlink(self, missing_ok=False):
        if self.name == "x.duckdb.wal":
            raise PermissionError("file is open in another process")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(db.Path, "unlink", locked_unlink)
    with pytest.warns(UserWarning, match="x.duckdb.wal"):
        write_tables(target, {"t": pd.DataFrame({"a": [1, 2]})})
    monkeypatch.undo()
    assert stale.exists()  # could not be removed, user is told to delete it
    stale.unlink()
    assert _count(target, "t") == 2  # the new database was written
