"""CLI: clean the raw TTC delay + weather data into a DuckDB file."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from pandera.errors import SchemaErrors

from ttcdelay.cleaning.codes import code_group, load_code_lookup
from ttcdelay.cleaning.db import export_csv, write_tables
from ttcdelay.cleaning.delays import clean_delays
from ttcdelay.cleaning.load_raw import load_ttc_raw
from ttcdelay.cleaning.report import CleanReport
from ttcdelay.cleaning.schemas import CODES_SCHEMA
from ttcdelay.cleaning.stations import StationMatcher
from ttcdelay.cleaning.weather import load_weather
from ttcdelay.config import Config, load_config

TABLE_COUNTS = [
    ("delays", "delays_rows"),
    ("delay_codes", "delay_codes_rows"),
    ("weather_hourly", "weather_rows"),
]
KEY_CHECKS = [
    "raw_rows",
    "duplicates_dropped",
    "unmappable_line",
    "line3_after_closure",
    "multi_line_incidents",
    "zero_minute_rows",
    "weather_missing_hours",
]


def _build_codes(lookup: pd.DataFrame, delays: pd.DataFrame) -> pd.DataFrame:
    codes = lookup[["code", "description", "source"]].copy()
    seen = delays["code"].dropna().unique()
    extra = sorted(set(seen) - set(codes["code"]))
    if extra:
        codes = pd.concat(
            [
                codes,
                pd.DataFrame({"code": extra, "description": "UNKNOWN CODE", "source": "data_only"}),
            ],
            ignore_index=True,
        )
    codes["description"] = (
        codes["description"].mask(codes["description"] == "").fillna("UNKNOWN CODE")
    )
    codes["code_group"] = [
        code_group(c, d) for c, d in zip(codes["code"], codes["description"], strict=True)
    ]
    return CODES_SCHEMA.validate(codes, lazy=True)


def run_clean(cfg: Config) -> CleanReport:
    ttc_dir = cfg.raw_dir / "ttc_subway"
    raw = load_ttc_raw(ttc_dir)
    lookup = load_code_lookup(ttc_dir)
    delays, report = clean_delays(raw, lookup, StationMatcher.default())
    weather, weather_report = load_weather(
        cfg.raw_dir / "weather",
        cfg.weather.station_id,
        expected_start=datetime.strptime(cfg.weather.start, "%Y-%m"),
    )
    report.merge(weather_report)
    codes = _build_codes(lookup, delays)
    report.add("delay_codes_rows", len(codes))
    write_tables(
        cfg.db_path,
        {
            "delays": delays,
            "delay_codes": codes,
            "weather_hourly": weather,
            "data_quality": report.to_frame(),
        },
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttc-clean", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--export", action="store_true", help="also write one CSV per table")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        report = run_clean(cfg)
        exported = export_csv(cfg.db_path, cfg.db_path.parent) if args.export else []
    except SchemaErrors as exc:
        print("validation failed; first failure cases:")
        print(exc.failure_cases.head(20).to_string())
        return 1
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    for table, key in TABLE_COUNTS:
        print(f"{table}: {int(report.counts.get(key, 0))} rows")
    for key in KEY_CHECKS:
        if key in report.counts:
            print(f"{key}: {report.counts[key]:g}")
    for path in exported:
        print(f"exported {path}")
    print(f"database: {cfg.db_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
