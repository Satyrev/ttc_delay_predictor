"""Project configuration loaded from config.toml."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

_START_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


@dataclass(frozen=True)
class TTCConfig:
    ckan_base_url: str
    package_id: str


@dataclass(frozen=True)
class WeatherConfig:
    station_id: int
    start: str  # "YYYY-MM"
    request_delay_seconds: float


@dataclass(frozen=True)
class Config:
    raw_dir: Path
    db_path: Path
    ttc: TTCConfig
    weather: WeatherConfig


def load_config(path: Path = Path("config.toml")) -> Config:
    """Load config; `raw_dir` and `db_path` are resolved relative to the config file's directory."""
    path = Path(path)
    with path.open("rb") as f:
        data = tomllib.load(f)

    start = data["weather"]["start"]
    if not _START_RE.match(start):
        raise ValueError(f"weather.start must be in YYYY-MM format, got {start!r}")

    return Config(
        raw_dir=path.parent / data["paths"]["raw_dir"],
        db_path=path.parent / data["paths"]["db_path"],
        ttc=TTCConfig(
            ckan_base_url=data["ttc"]["ckan_base_url"],
            package_id=data["ttc"]["package_id"],
        ),
        weather=WeatherConfig(
            station_id=int(data["weather"]["station_id"]),
            start=start,
            request_delay_seconds=float(data["weather"]["request_delay_seconds"]),
        ),
    )
