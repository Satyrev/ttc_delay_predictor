import pandas as pd
import pandera.pandas as pa
import pytest

from ttcdelay.cleaning.schemas import CODES_SCHEMA, DELAYS_SCHEMA


def _good():
    return pd.DataFrame(
        {
            "incident_id": pd.Series([1], dtype="int64"),
            "ts": pd.to_datetime(["2025-01-01 10:00"]),
            "date": [pd.Timestamp("2025-01-01").date()],
            "hour": pd.Series([10], dtype="int8"),
            "line": ["1"],
            "multi_line": [False],
            "station": [None],
            "station_raw": ["X"],
            "code": ["EUAC"],
            "code_group": ["equipment"],
            "code_description": [None],
            "code_in_lookup": [False],
            "min_delay": pd.Series([5], dtype="int64"),
            "min_gap": pd.Series([0], dtype="int64"),
            "bound": [None],
            "vehicle": pd.Series([pd.NA], dtype="Int64"),
            "source": ["a.csv"],
        }
    )


def test_delays_schema_accepts_good_frame():
    DELAYS_SCHEMA.validate(_good(), lazy=True)


@pytest.mark.parametrize(
    "col,value",
    [("min_delay", -1), ("line", "9"), ("min_gap", 1441), ("bound", "Q"), ("code_group", "x")],
)
def test_delays_schema_rejects_negative_delay_and_bad_line(col, value):
    df = _good()
    df[col] = pd.Series([value], dtype=df[col].dtype if col.startswith("min") else object)
    with pytest.raises(pa.errors.SchemaErrors):
        DELAYS_SCHEMA.validate(df, lazy=True)


def test_delays_schema_rejects_duplicate_incident_line():
    df = pd.concat([_good(), _good()], ignore_index=True)
    with pytest.raises(pa.errors.SchemaErrors):
        DELAYS_SCHEMA.validate(df, lazy=True)


def test_codes_schema_rejects_duplicate_code():
    df = pd.DataFrame(
        {"code": ["A", "A"], "code_group": ["other", "other"], "description": ["x", "y"]}
    )
    with pytest.raises(pa.errors.SchemaErrors):
        CODES_SCHEMA.validate(df, lazy=True)
