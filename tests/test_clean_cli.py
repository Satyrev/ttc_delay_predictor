import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from ttcdelay import clean
from ttcdelay.cleaning.report import CleanReport


def _report():
    r = CleanReport()
    r.add("delays_rows", 5)
    r.add("delay_codes_rows", 3)
    r.add("weather_rows", 7)
    r.add("unmappable_line", 2, ["EC"])
    return r


def test_main_returns_0_and_prints_counts(tmp_config, monkeypatch, capsys):
    monkeypatch.setattr(clean, "run_clean", lambda cfg: _report())
    assert clean.main(["--config", str(tmp_config)]) == 0
    out = capsys.readouterr().out
    assert "delays: 5 rows" in out
    assert "delay_codes: 3 rows" in out
    assert "weather_hourly: 7 rows" in out
    assert "unmappable_line" in out


def test_main_returns_1_on_schema_errors(tmp_config, monkeypatch, capsys):
    schema = pa.DataFrameSchema({"x": pa.Column(int, pa.Check.gt(5))})

    def boom(cfg):
        try:
            schema.validate(pd.DataFrame({"x": [1]}), lazy=True)
        except SchemaErrors as exc:
            raise exc

    monkeypatch.setattr(clean, "run_clean", boom)
    assert clean.main(["--config", str(tmp_config)]) == 1
    assert "x" in capsys.readouterr().out


def test_main_returns_1_when_raw_missing(tmp_config, capsys):
    assert clean.main(["--config", str(tmp_config)]) == 1
    assert capsys.readouterr().out.strip()


def test_main_export_flag_calls_export_after_write(tmp_config, monkeypatch, tmp_path, capsys):
    calls = []
    monkeypatch.setattr(clean, "run_clean", lambda cfg: _report())
    monkeypatch.setattr(
        clean,
        "export_csv",
        lambda db, out: calls.append((db, out)) or [out / "delays.csv"],
    )
    assert clean.main(["--config", str(tmp_config)]) == 0
    assert calls == []
    assert clean.main(["--config", str(tmp_config), "--export"]) == 0
    assert calls == [(tmp_path / "data" / "ttc.duckdb", tmp_path / "data")]
    assert "delays.csv" in capsys.readouterr().out


def test_main_export_error_returns_1(tmp_config, monkeypatch, capsys):
    monkeypatch.setattr(clean, "run_clean", lambda cfg: _report())

    def locked(db, out):
        raise RuntimeError("delays.csv may be open in Excel")

    monkeypatch.setattr(clean, "export_csv", locked)
    assert clean.main(["--config", str(tmp_config), "--export"]) == 1
    assert "open in Excel" in capsys.readouterr().out


def test_build_codes_adds_data_only_codes_and_fills_unknown():
    lookup = pd.DataFrame(
        {"code": ["EUAC", "MUWEA"], "description": ["AIR CONDITIONING", ""], "source": ["csv"] * 2}
    )
    delays = pd.DataFrame({"code": ["EUAC", "XYZ1", "PUTO", "PUTO", None]})
    codes = clean._build_codes(lookup, delays).set_index("code")
    assert list(codes.index) == ["EUAC", "MUWEA", "PUTO", "XYZ1"]
    assert codes.loc["PUTO", "source"] == "data_only"
    assert codes.loc["PUTO", "description"] == "UNKNOWN CODE"
    assert codes.loc["PUTO", "code_group"] == clean.code_group("PUTO", "UNKNOWN CODE")
    assert codes.loc["XYZ1", "code_group"] == "unknown"
    assert codes.loc["MUWEA", "description"] == "UNKNOWN CODE"  # empty description filled
    assert codes.loc["EUAC", "source"] == "csv"
    assert codes.index.is_unique


def test_main_returns_1_on_value_error(tmp_config, monkeypatch, capsys):
    def bad(cfg):
        raise ValueError("raw TTC column renamed")

    monkeypatch.setattr(clean, "run_clean", bad)
    assert clean.main(["--config", str(tmp_config)]) == 1
    assert "raw TTC column renamed" in capsys.readouterr().out
