from pathlib import Path

import pytest

from ttcdelay.config import load_config

SAMPLE_TOML = """\
[paths]
raw_dir = "data/raw"
db_path = "data/ttc.duckdb"

[ttc]
ckan_base_url = "https://ckan.example.test"
package_id = "ttc-subway-delay-data"

[weather]
station_id = 42
start = "{start}"
request_delay_seconds = 0.5
"""


def test_load_config_reads_values(tmp_path):
    (tmp_path / "config.toml").write_text(SAMPLE_TOML.format(start="2014-01"))
    cfg = load_config(tmp_path / "config.toml")
    assert cfg.raw_dir == tmp_path / "data" / "raw"
    assert cfg.db_path == tmp_path / "data" / "ttc.duckdb"
    assert cfg.ttc.package_id == "ttc-subway-delay-data"
    assert cfg.weather.station_id == 42
    assert cfg.weather.start == "2014-01"
    assert cfg.weather.request_delay_seconds == 0.5


def test_load_config_rejects_bad_start(tmp_path):
    (tmp_path / "config.toml").write_text(SAMPLE_TOML.format(start="2014/01"))
    with pytest.raises(ValueError, match="YYYY-MM"):
        load_config(tmp_path / "config.toml")


def test_repo_config_toml_loads():
    cfg = load_config(Path(__file__).parents[1] / "config.toml")
    assert cfg.ttc.ckan_base_url.startswith("https://")


@pytest.mark.parametrize("start", ["2014-13", "2014-00"])
def test_load_config_rejects_out_of_range_month(tmp_path, start):
    (tmp_path / "config.toml").write_text(SAMPLE_TOML.format(start=start))
    with pytest.raises(ValueError, match="YYYY-MM"):
        load_config(tmp_path / "config.toml")


def test_load_config_db_path_resolved(tmp_path):
    (tmp_path / "config.toml").write_text(SAMPLE_TOML.format(start="2014-01"))
    assert load_config(tmp_path / "config.toml").db_path == tmp_path / "data" / "ttc.duckdb"
