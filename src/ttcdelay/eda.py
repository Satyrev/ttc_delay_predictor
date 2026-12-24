"""Query layer for the exploratory analysis: the line-hour grid and aggregates over it.

The main measure is the share of line-hours with at least one delay of
``SIGNIFICANT_MINUTES`` or more. The grid is ``weather_hourly`` hours x the four lines, so
hours without any delay count as zeros. All SQL is built from the fixed ``DIMENSIONS`` mapping
and validated names; ``lines`` values are bound parameters.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ttcdelay.grid import LINE_LAST_DAY, LINES, SIGNIFICANT_MINUTES, line_hours_sql

__all__ = ["LINES", "LINE_LAST_DAY", "SIGNIFICANT_MINUTES"]

TEMP_LABELS = ["< -10", "-10 to 0", "0 to 10", "10 to 20", "20 to 30", "30+"]
PRECIP_LABELS = ["0", "< 1", "1 to 4", "4+"]
FREEZING_LABELS = ["below 0 °C", "0 °C or above"]
WET_LABELS = ["wet", "dry"]
SPLIT_LABELS = ["train", "validate", "test"]

# Dimension name -> SQL expression over the line_hours view.
DIMENSIONS: dict[str, str] = {
    "line": "line",
    "hour": "hour",
    "weekday": "isodow(date)",
    "month": "month(date)",
    "year": "year(date)",
    "temp_bin": (
        "CASE WHEN temp_c IS NULL THEN NULL WHEN temp_c < -10 THEN '< -10' "
        "WHEN temp_c < 0 THEN '-10 to 0' WHEN temp_c < 10 THEN '0 to 10' "
        "WHEN temp_c < 20 THEN '10 to 20' WHEN temp_c < 30 THEN '20 to 30' ELSE '30+' END"
    ),
    "precip_bin": (
        "CASE WHEN precip_mm IS NULL THEN NULL WHEN precip_mm <= 0 THEN '0' "
        "WHEN precip_mm < 1 THEN '< 1' WHEN precip_mm < 4 THEN '1 to 4' ELSE '4+' END"
    ),
    "freezing": (
        "CASE WHEN temp_c IS NULL THEN NULL WHEN temp_c < 0 THEN 'below 0 °C' "
        "ELSE '0 °C or above' END"
    ),
    "wet": ("CASE WHEN precip_mm IS NULL THEN NULL WHEN precip_mm > 0 THEN 'wet' ELSE 'dry' END"),
    "split": (
        "CASE WHEN year(date) < 2018 THEN NULL WHEN year(date) <= 2023 THEN 'train' "
        "WHEN year(date) = 2024 THEN 'validate' ELSE 'test' END"
    ),
}

# Dimensions returned as ordered categoricals, with their label order.
CATEGORY_ORDER: dict[str, list[str]] = {
    "temp_bin": TEMP_LABELS,
    "precip_bin": PRECIP_LABELS,
    "freezing": FREEZING_LABELS,
    "wet": WET_LABELS,
    "split": SPLIT_LABELS,
}


def connect(db_path: Path) -> duckdb.DuckDBPyConnection:
    """Open the cleaned database read-only. Close it when done (it blocks ``ttc-clean``)."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path} not found - run `ttc-clean` first to build it")
    return duckdb.connect(str(db_path), read_only=True)


def create_grid(con: duckdb.DuckDBPyConnection) -> None:
    """Create (or replace) the TEMP VIEW ``line_hours``: one row per line per weather hour."""
    con.execute(f"CREATE OR REPLACE TEMP VIEW line_hours AS {line_hours_sql()}")


def _ensure_grid(con: duckdb.DuckDBPyConnection) -> None:
    exists = con.execute(
        "SELECT count(*) FROM duckdb_views() WHERE temporary AND view_name = 'line_hours'"
    ).fetchone()[0]
    if not exists:
        create_grid(con)


def wilson_interval(
    hits: np.ndarray | int, n: np.ndarray | int, z: float = 1.96
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Wilson score interval; ``(0, 0)`` where ``n == 0``."""
    hits = np.asarray(hits, dtype=float)
    n = np.asarray(n, dtype=float)
    safe_n = np.where(n > 0, n, 1.0)
    p = hits / safe_n
    denom = 1 + z**2 / safe_n
    centre = (p + z**2 / (2 * safe_n)) / denom
    half = z * np.sqrt(p * (1 - p) / safe_n + z**2 / (4 * safe_n**2)) / denom
    low = np.where(n > 0, np.clip(centre - half, 0, 1), 0.0)
    high = np.where(n > 0, np.clip(centre + half, 0, 1), 0.0)
    return low, high


def rate_by(
    con: duckdb.DuckDBPyConnection,
    dims: list[str],
    where: str | None = None,
    lines: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Share of line-hours with a significant delay, grouped by ``dims``.

    ``where`` is a trusted internal SQL predicate over ``line_hours`` (never user input).
    ``lines`` restricts the grid to those lines (bound parameters). Rows with a NULL dimension
    value are dropped. Bin, freezing, wet and split dimensions come back as ordered categoricals.
    """
    unknown = [d for d in dims if d not in DIMENSIONS]
    if unknown:
        raise ValueError(f"unknown dimension(s) {unknown}; choose from {sorted(DIMENSIONS)}")
    _ensure_grid(con)
    select = [f"{DIMENSIONS[d]} AS {d}" for d in dims]
    conds = [f"({DIMENSIONS[d]}) IS NOT NULL" for d in dims]
    params: list[str] = []
    if lines is not None:
        conds.append(f"line IN ({', '.join('?' * len(lines))})")
        params.extend(lines)
    if where:
        conds.append(f"({where})")
    sql = (
        f"SELECT {', '.join(select + ['count(*) AS line_hours', 'sum(hit) AS hits'])} "
        f"FROM line_hours {'WHERE ' + ' AND '.join(conds) if conds else ''} "
        f"{'GROUP BY ' + ', '.join(str(i + 1) for i in range(len(dims))) if dims else ''}"
    )
    df = con.execute(sql, params).df()
    df["line_hours"] = df["line_hours"].astype("int64")
    df["hits"] = df["hits"].astype("int64")
    for d in dims:
        if d in CATEGORY_ORDER:
            df[d] = pd.Categorical(df[d], categories=CATEGORY_ORDER[d], ordered=True)
    if dims:
        df = df.sort_values(dims).reset_index(drop=True)
    df["rate"] = df["hits"] / df["line_hours"]
    df["ci_low"], df["ci_high"] = wilson_interval(
        df["hits"].to_numpy(), df["line_hours"].to_numpy()
    )
    return df


def cause_counts(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Distinct incidents per ``code_group``, significant and all, plus the significant share."""
    df = con.execute(
        f"""
        SELECT code_group,
               count(DISTINCT incident_id) FILTER (WHERE min_delay >= {SIGNIFICANT_MINUTES})
                   AS incidents,
               count(DISTINCT incident_id) AS incidents_all
        FROM delays GROUP BY code_group
        """
    ).df()
    if "unknown" not in set(df["code_group"]):
        df.loc[len(df)] = ["unknown", 0, 0]
    df[["incidents", "incidents_all"]] = df[["incidents", "incidents_all"]].astype("int64")
    df["share_significant"] = (
        df["incidents"] / df["incidents_all"].where(df["incidents_all"] > 0)
    ).fillna(0.0)
    return df.sort_values(["incidents", "code_group"], ascending=[False, True]).reset_index(
        drop=True
    )


def causes_by_year(con: duckdb.DuckDBPyConnection, top: int = 3) -> pd.DataFrame:
    """Significant distinct incidents per year x cause (top groups, the rest as 'other causes').

    ``other`` and ``unknown`` are never top groups; they fold into "other causes". Missing
    year x cause combinations are zero-filled; years are those present in ``delays``.
    """
    years = con.execute("SELECT DISTINCT year(date) AS year FROM delays ORDER BY 1").df()["year"]
    counts = con.execute(
        f"""
        SELECT year(date) AS year, code_group, count(DISTINCT incident_id) AS n
        FROM delays WHERE min_delay >= {SIGNIFICANT_MINUTES} GROUP BY 1, 2
        """
    ).df()
    totals = (
        counts[~counts["code_group"].isin(["other", "unknown"])]
        .groupby("code_group")["n"]
        .sum()
        .reset_index()
        .sort_values(["n", "code_group"], ascending=[False, True])
    )
    top_groups = list(totals["code_group"].head(top))
    order = [*top_groups, "other causes"]
    counts["cause"] = counts["code_group"].where(
        counts["code_group"].isin(top_groups), "other causes"
    )
    agg = counts.groupby(["year", "cause"])["n"].sum()
    full = pd.MultiIndex.from_product([years, order], names=["year", "cause"])
    out = agg.reindex(full, fill_value=0).rename("incidents").reset_index()
    out["year"] = out["year"].astype(int)
    out["incidents"] = out["incidents"].astype("int64")
    out["cause"] = pd.Categorical(out["cause"], categories=order, ordered=True)
    return out.sort_values(["year", "cause"]).reset_index(drop=True)


def base_rate_by_split(
    con: duckdb.DuckDBPyConnection, thresholds: tuple[int, ...] = (5, 10, 20)
) -> pd.DataFrame:
    """Share of line-hours with a delay of >= t minutes, per split, for each threshold t."""
    _ensure_grid(con)
    cols = ", ".join(
        f"avg(CAST(coalesce(m.mx, 0) >= {int(t)} AS INTEGER)) AS rate_{int(t)}" for t in thresholds
    )
    split = DIMENSIONS["split"]
    df = con.execute(
        f"""
        WITH m AS (SELECT line, date, hour, max(min_delay) AS mx FROM delays GROUP BY ALL)
        SELECT {split} AS split, count(*) AS line_hours, {cols}
        FROM line_hours g LEFT JOIN m USING (line, date, hour)
        WHERE ({split}) IS NOT NULL
        GROUP BY 1
        """
    ).df()
    df["line_hours"] = df["line_hours"].astype("int64")
    df["split"] = pd.Categorical(df["split"], categories=SPLIT_LABELS, ordered=True)
    return df.sort_values("split").reset_index(drop=True)
