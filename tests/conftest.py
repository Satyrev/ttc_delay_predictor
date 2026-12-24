from datetime import date
from functools import lru_cache
from types import SimpleNamespace

import duckdb
import joblib
import pandas as pd
import pytest

from ttcdelay.config import Config, TTCConfig, WeatherConfig
from ttcdelay.features import (
    WEATHER_COLUMNS,
    add_calendar_features,
    add_history_features,
    add_weather_features,
    write_parquet,
)
from ttcdelay.grid import is_service_hour
from ttcdelay.sample import make_sample_features
from ttcdelay.serving import export_serving, load_serving

SAMPLE_GAP = 0

CONFIG_TOML = """\
[paths]
raw_dir = "raw"
db_path = "data/ttc.duckdb"

[ttc]
ckan_base_url = "https://ckan.example.test"
package_id = "ttc-subway-delay-data"

[weather]
station_id = 12345
start = "2014-01"
request_delay_seconds = 0.0
"""


@pytest.fixture
def cfg(tmp_path):
    return Config(
        raw_dir=tmp_path / "raw",
        db_path=tmp_path / "data" / "ttc.duckdb",
        ttc=TTCConfig(
            ckan_base_url="https://ckan.example.test", package_id="ttc-subway-delay-data"
        ),
        weather=WeatherConfig(station_id=12345, start="2014-01", request_delay_seconds=0.0),
    )


@pytest.fixture
def tmp_config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(CONFIG_TOML)
    return path


@lru_cache(maxsize=1)
def _synthetic_features() -> pd.DataFrame:
    return make_sample_features()


@pytest.fixture
def synthetic_features() -> pd.DataFrame:
    return _synthetic_features().copy()


def _consistent_sample() -> pd.DataFrame:
    """The sample table with calendar, weather flags and history recomputed by ``features``.

    ``make_sample_features`` draws history and holiday columns at random; serving recomputes
    them, so the parity tests need a table built the way ``build_features`` builds one.
    """
    raw = make_sample_features()
    raw = raw[is_service_hour(raw["date"], raw["hour"])].reset_index(drop=True)
    df = raw[["line", "date", "hour", *WEATHER_COLUMNS, "hit", "max_delay"]]
    df = add_weather_features(df)
    df = add_calendar_features(df)
    return add_history_features(df, df, SAMPLE_GAP)


@pytest.fixture(scope="session")
def sample_snapshot(tmp_path_factory):
    """A serving snapshot trained on the sample data (gap 0), shared by serving and API tests.

    Attributes: ``root``, ``serving_dir``, ``model_path``, ``history_path``, ``features_path``,
    ``table`` (the feature table), ``bundle`` and ``history`` (as ``load_serving`` returns them).
    """
    from ttcdelay.train import run_training  # imports LightGBM; only the tests that need it

    root = tmp_path_factory.mktemp("serving")
    features = _consistent_sample()
    features_path = root / "data" / "features.parquet"
    write_parquet(features, features_path)
    result = run_training(
        features,
        gap_days=SAMPLE_GAP,
        candidates=("baseline", "logistic"),  # what the serve extra can load, as in production
        reports_dir=root / "reports",
        models_dir=root / "models",
        tracking_uri=f"sqlite:///{(root / 'mlflow.db').as_posix()}",
    )
    diff_low = joblib.load(result.bundle_path)["metrics"]["validate"]["diff_low"]
    assert diff_low > 0, f"the sample model must beat the baseline (diff_low {diff_low:.4f})"
    model_path, history_path = export_serving(result.bundle_path, features_path, root / "serving")
    bundle, history = load_serving(root / "serving")
    return SimpleNamespace(
        root=root,
        serving_dir=root / "serving",
        model_path=model_path,
        history_path=history_path,
        features_path=features_path,
        table=duckdb.read_parquet(str(features_path)).df(),
        bundle=bundle,
        history=history,
    )


class _TestClientSession:
    """A ``TestClient`` as a session; it warns if it is given a ``timeout``, so drop it."""

    def __init__(self, app):
        from fastapi.testclient import TestClient

        self.http = TestClient(app)

    def get(self, url, params=None, timeout=None):
        return self.http.get(url, params=params)


@pytest.fixture
def sample_api(sample_snapshot):
    """The page's ``ApiClient`` talking to the real app over the sample snapshot.

    The app's "today" is the snapshot's ``data_end``, so it never counts as expired.
    """
    import client as web_client

    from ttcdelay.api import create_app

    data_end = date.fromisoformat(sample_snapshot.bundle["data_end"])
    app = create_app(sample_snapshot.serving_dir, today=lambda: data_end, rate_limit_per_min=0)
    return web_client.ApiClient("http://testserver", session=_TestClientSession(app))


@pytest.fixture(autouse=True)
def _no_rate_limit(monkeypatch):
    """Apps built from the environment are not rate-limited, and trust no page token, unless a
    test asks."""
    monkeypatch.setenv("TTC_RATE_LIMIT_PER_MIN", "0")
    monkeypatch.delenv("TTC_TRUSTED_CLIENT_TOKEN", raising=False)
    monkeypatch.delenv("TTC_TRUSTED_RATE_LIMIT_PER_MIN", raising=False)
    monkeypatch.delenv("TTC_GLOBAL_RATE_LIMIT_PER_MIN", raising=False)
