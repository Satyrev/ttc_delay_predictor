"""Assemble the clean ``delays`` table from the raw TTC frame."""

from __future__ import annotations

import hashlib

import pandas as pd

from ttcdelay.cleaning.codes import code_group
from ttcdelay.cleaning.lines import normalize_line
from ttcdelay.cleaning.report import CleanReport
from ttcdelay.cleaning.schemas import BOUNDS, DELAYS_SCHEMA, MAX_MINUTES, ts_in_range
from ttcdelay.cleaning.stations import StationMatcher

OUTPUT_COLUMNS = [
    "incident_id",
    "ts",
    "date",
    "hour",
    "line",
    "multi_line",
    "station",
    "station_raw",
    "code",
    "code_group",
    "code_description",
    "code_in_lookup",
    "min_delay",
    "min_gap",
    "bound",
    "vehicle",
    "source",
]
LINE3_CLOSED_AFTER = pd.Timestamp("2023-07-24 23:59")


def incident_id_from_key(key: str) -> int:
    """Stable signed int64 id: first 8 bytes of the key's SHA-1."""
    return int.from_bytes(hashlib.sha1(key.encode()).digest()[:8], "big", signed=True)


def _text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.upper()


def _int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0).astype("int64")


def incident_key(row: pd.Series) -> str:
    """Canonical key of one parsed row (see ``_keys`` for the vectorised form)."""
    parts = [row["ts"].strftime("%Y-%m-%d %H:%M")]
    parts += [
        "" if pd.isna(row[c]) else str(row[c]).strip().upper()
        for c in ("Station", "Code", "Bound", "Line")
    ]
    parts += [
        str(int(row[c])) if pd.notna(row[c]) else "0" for c in ("Min Delay", "Min Gap", "Vehicle")
    ]
    return "|".join(parts)


def _keys(df: pd.DataFrame) -> pd.Series:
    key = df["ts"].dt.strftime("%Y-%m-%d %H:%M")
    for col in ("Station", "Code", "Bound", "Line"):
        key = key + "|" + _text(df[col])
    for col in ("Min Delay", "Min Gap", "Vehicle"):
        key = key + "|" + _int(df[col]).astype(str)
    return key


def _map_unique(series: pd.Series, func) -> pd.Series:
    uniques = series.drop_duplicates()
    mapping = {value: func(value) for value in uniques}
    return series.map(mapping)


def _parse_ts(raw: pd.DataFrame) -> pd.Series:
    date = pd.to_datetime(
        raw["Date"].astype(str).str.strip(), errors="coerce", format="ISO8601"
    ).dt.normalize()
    time = pd.to_datetime(raw["Time"].astype(str).str.strip(), format="%H:%M", errors="coerce")
    return date + (time - time.dt.normalize())


def clean_delays(
    raw: pd.DataFrame, lookup: pd.DataFrame, matcher: StationMatcher
) -> tuple[pd.DataFrame, CleanReport]:
    report = CleanReport()
    report.add("raw_rows", len(raw))
    df = raw.copy()

    # 1. timestamp
    df["ts"] = _parse_ts(df)
    bad = df["ts"].isna()
    report.add(
        "unparseable_timestamp",
        int(bad.sum()),
        [f"{d} {t}" for d, t in zip(df.loc[bad, "Date"], df.loc[bad, "Time"], strict=True)][:20],
    )
    df = df[~bad].copy()

    # 1b. values the schema would reject are dropped and counted, not fatal:
    # a mistyped year or an impossible delay in one row must not stop the run.
    out_of_range = ~ts_in_range(df["ts"])
    report.add(
        "ts_out_of_range",
        int(out_of_range.sum()),
        [t.strftime("%Y-%m-%d %H:%M") for t in df.loc[out_of_range, "ts"]][:20],
    )
    df = df[~out_of_range]
    minutes = df[["Min Delay", "Min Gap"]].apply(_int)
    bad_minutes = ((minutes < 0) | (minutes > MAX_MINUTES)).any(axis=1)
    report.add(
        "minutes_out_of_range",
        int(bad_minutes.sum()),
        [f"delay={d} gap={g}" for d, g in minutes[bad_minutes].itertuples(index=False)][:20],
    )
    df = df[~bad_minutes].copy()

    # 2-3. canonical key and duplicates (first in sorted source order wins)
    df["key"] = _keys(df)
    df = df.sort_values("source", kind="stable")
    before = len(df)
    df = df.drop_duplicates("key", keep="first")
    report.add("duplicates_dropped", before - len(df))

    # 4. weekday check
    mismatch = df["Day"].astype(str).str.strip().str.title() != df["ts"].dt.day_name()
    report.add("day_mismatch", int(mismatch.sum()))

    # 5. stable incident id
    df["incident_id"] = _map_unique(df["key"], incident_id_from_key).astype("int64")
    if df["incident_id"].duplicated().any():
        raise ValueError("incident_id collision between distinct incident keys")

    # 6. lines
    df["lines"] = _map_unique(df["Line"], normalize_line)
    unmappable = df["lines"].map(len) == 0
    top = df.loc[unmappable, "Line"].fillna("<missing>").astype(str).value_counts().head(20)
    report.add("unmappable_line", int(unmappable.sum()), [str(v) for v in top.index])
    df = df[~unmappable]
    report.add("multi_line_incidents", int((df["lines"].map(len) > 1).sum()))
    df["multi_line"] = df["lines"].map(len) > 1
    df = df.explode("lines").rename(columns={"lines": "line"})
    late3 = (df["line"] == "3") & (df["ts"] > LINE3_CLOSED_AFTER)
    report.add("line3_after_closure", int(late3.sum()))
    df = df[~late3]

    # 7. station
    df["station_raw"] = df["Station"].fillna("").astype(str).str.strip()
    df["station"] = _map_unique(df["Station"], matcher.match).astype(object)
    unmatched = df["station"].isna()
    report.add(
        "station_unmatched_rows",
        int(unmatched.sum()),
        [str(v) for v in df.loc[unmatched, "station_raw"].value_counts().head(20).index],
    )

    # 8. code
    code = _text(df["Code"])
    df["code"] = code.where(code != "", None).astype(object)
    descriptions = dict(zip(lookup["code"], lookup["description"], strict=True))
    in_lookup = df["code"].isin(descriptions.keys())
    df["code_in_lookup"] = in_lookup.astype(bool)
    df["code_description"] = df["code"].map(descriptions).astype(object)
    df["code_description"] = df["code_description"].where(in_lookup, None)
    pairs = df[["code", "code_description"]].drop_duplicates()
    groups = {(c, d): code_group(c, d) for c, d in pairs.itertuples(index=False)}
    df["code_group"] = [
        groups[(c, d)] for c, d in zip(df["code"], df["code_description"], strict=True)
    ]
    missing_codes = df.loc[~in_lookup, "code"].fillna("<missing>")
    report.add(
        "code_not_in_lookup_rows",
        int((~in_lookup).sum()),
        [str(v) for v in missing_codes.value_counts().head(20).index],
    )
    report.add("code_not_in_lookup_distinct", int(df.loc[~in_lookup, "code"].nunique(dropna=False)))

    # 9-10. bound and vehicle
    bound = _text(df["Bound"])
    valid_bound = bound.isin(BOUNDS)
    report.add(
        "bound_invalid",
        int((~valid_bound & (bound != "")).sum()),
        [str(v) for v in bound[~valid_bound & (bound != "")].value_counts().head(20).index],
    )
    df["bound"] = bound.where(valid_bound, None).astype(object)
    vehicle = pd.to_numeric(df["Vehicle"], errors="coerce").astype("Int64")
    df["vehicle"] = vehicle.mask(vehicle == 0)

    # 11. minutes
    df["min_delay"] = _int(df["Min Delay"])
    df["min_gap"] = _int(df["Min Gap"])
    zero = int((df["min_delay"] == 0).sum())
    report.add("zero_minute_rows", zero)
    report.add("share_zero_minute", zero / len(df) if len(df) else 0.0)
    report.add("min_delay_ge_500", int((df["min_delay"] >= 500).sum()))

    df["ts"] = df["ts"].astype("datetime64[ns]")
    df["date"] = df["ts"].dt.date
    df["hour"] = df["ts"].dt.hour.astype("int8")
    out = df.sort_values(["ts", "incident_id", "line"], kind="stable")[OUTPUT_COLUMNS]
    out = out.reset_index(drop=True)
    report.add("delays_rows", len(out))
    DELAYS_SCHEMA.validate(out, lazy=True)
    return out, report
