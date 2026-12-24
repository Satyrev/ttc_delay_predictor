"""Deterministic synthetic feature table, for tests and the ``ttc-sample`` command."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ttcdelay.features import FEATURE_COLUMNS, HISTORY_COLUMNS, WEATHER_COLUMNS, write_parquet


def make_sample_features(seed: int = 0) -> pd.DataFrame:
    """Every 5th day of 2018-01-01..2026-06-30, lines 1/2/4, hours 5-23; seeded."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2018-01-01", "2026-06-30", freq="5D")
    hours = np.arange(5, 24)
    lines = ["1", "2", "4"]
    idx = pd.MultiIndex.from_product([lines, days, hours], names=["line", "date", "hour"])
    df = idx.to_frame(index=False)
    n = len(df)
    df["service_date"] = df["date"]
    df["weekday"] = df["date"].dt.isocalendar().day.astype("int64")
    df["month"] = df["date"].dt.month.astype("int64")
    df["hour"] = df["hour"].astype("int64")
    weekend = df["weekday"] >= 6
    df["is_weekend"] = weekend.astype("int8")
    for flag in ("is_holiday", "is_day_before_holiday", "is_day_after_holiday"):
        df[flag] = (rng.random(n) < 0.03).astype("int8")
    df["is_rush_hour"] = (
        df["hour"].isin([7, 8, 9, 16, 17, 18]) & ~weekend & (df["is_holiday"] == 0)
    ).astype("int8")
    df["is_first_service_hour"] = (df["hour"] == 5).astype("int8")
    df["temp_c"] = rng.normal(8, 12, n)
    df["precip_mm"] = rng.exponential(0.3, n) * (rng.random(n) < 0.3)
    df["rel_hum_pct"] = rng.uniform(30, 100, n)
    df["pressure_kpa"] = rng.normal(101.3, 0.8, n)
    for col in ("temp_c", "precip_mm"):
        df.loc[rng.random(n) < 0.01, col] = np.nan
    df["freezing"] = (df["temp_c"] < 0).astype("float64").where(df["temp_c"].notna())
    df["wet"] = (df["precip_mm"] > 0).astype("float64").where(df["precip_mm"].notna())
    df["freezing_wet"] = df["freezing"] * df["wet"]
    for col in HISTORY_COLUMNS:
        if col.startswith("line_hour_rate"):
            df[col] = rng.uniform(0, 0.15, n)
        elif col.startswith("line_rate"):
            df[col] = rng.uniform(0, 0.1, n)
        else:
            df[col] = rng.integers(1, 60, n).astype("float64")
    logit = (
        -3.3 + 0.9 * df["is_rush_hour"] + 0.7 * (df["line"] == "1") + 12 * df["line_hour_rate_30d"]
    )
    df["hit"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype("int8")
    df["max_delay"] = df["hit"].to_numpy() * rng.integers(10, 40, n)
    df["line"] = df["line"].astype(str)
    assert set(WEATHER_COLUMNS) <= set(df.columns)
    return df[[*FEATURE_COLUMNS, "date", "service_date", "hit", "max_delay"]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttc-sample", description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="output parquet path")
    parser.add_argument(
        "--gap-days",
        type=int,
        default=0,
        help="only changes the default output filename (features_gap{N}d.parquet); "
        "the synthetic table is the same",
    )
    args = parser.parse_args(argv)
    out = args.out
    if out is None:
        name = f"features_gap{args.gap_days}d.parquet" if args.gap_days else "features.parquet"
        out = Path("data") / name
    df = make_sample_features()
    write_parquet(df, out)
    print(f"wrote {len(df)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
