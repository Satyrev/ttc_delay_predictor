import pandas as pd
import pytest

from ttcdelay.cleaning.load_raw import RAW_COLUMNS, find_delay_files, load_ttc_raw

CSV_NAME = "ttc-subway-delay-data-since-2025.csv"
XLSX_NAME = "ttc-subway-delay-a.xlsx"


def _row(station="BLOOR STATION"):
    return {
        "Date": pd.Timestamp("2018-01-02"),
        "Time": "08:15",
        "Day": "Tuesday",
        "Station": station,
        "Code": "MUIS",
        "Min Delay": 3,
        "Min Gap": 6,
        "Bound": "N",
        "Line": "YU",
        "Vehicle": 5000,
    }


def test_find_delay_files_excludes_codes_and_readme(tmp_path):
    for n in [
        "ttc-subway-delay-2024.xlsx",
        "ttc-subway-delay-codes.xlsx",
        "ttc-subway-delay-readme.xlsx",
        CSV_NAME,
        "code-descriptions.csv",
        "manifest.json",
    ]:
        (tmp_path / n).write_bytes(b"")
    found = find_delay_files(tmp_path)
    assert [p.name for p in found] == ["ttc-subway-delay-2024.xlsx", CSV_NAME]


def test_find_delay_files_raises_when_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_delay_files(tmp_path)


def _write_fixtures(tmp_path, feb_cols=None):
    with pd.ExcelWriter(tmp_path / XLSX_NAME) as w:
        pd.DataFrame([_row(), _row("KENNEDY STATION")]).to_excel(w, sheet_name="Jan18", index=False)
        feb = pd.DataFrame([_row()])
        if feb_cols is not None:
            feb = feb[feb_cols]
        feb.to_excel(w, sheet_name="Feb18", index=False)
    csv = pd.DataFrame([{"_id": 1, **_row()}])
    csv["Date"] = "2025-01-02"
    csv.to_csv(tmp_path / CSV_NAME, index=False, encoding="utf-8-sig")


def test_load_ttc_raw_reads_all_sheets_and_csv(tmp_path):
    _write_fixtures(tmp_path)
    df = load_ttc_raw(tmp_path)
    assert len(df) == 4
    assert list(df.columns) == RAW_COLUMNS + ["source"]
    assert "_id" not in df.columns
    assert set(df["source"]) == {
        f"{XLSX_NAME}#Jan18",
        f"{XLSX_NAME}#Feb18",
        CSV_NAME,
    }
    assert isinstance(df.loc[df.source == CSV_NAME, "Date"].iloc[0], str)


def test_load_ttc_raw_missing_column_names_file_and_sheet(tmp_path):
    _write_fixtures(tmp_path, feb_cols=[c for c in RAW_COLUMNS if c != "Bound"])
    with pytest.raises(ValueError, match="Feb18"):
        load_ttc_raw(tmp_path)
