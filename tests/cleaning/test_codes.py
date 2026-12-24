import pandas as pd
import pytest

from ttcdelay.cleaning.codes import CODE_GROUPS, code_group, fix_mojibake, load_code_lookup


def _write_fixture(tmp_path):
    rows = [
        [None] * 8,  # real file: blank first row, header on the second
        ["h0", "h1", "SUB CODE", "SUB DESCRIPTION", "h4", "h5", "SRT CODE", "SRT DESCRIPTION"],
        [None, None, "euac ", "Air Conditioning", None, None, "ERAC", "Srt Air Conditioning"],
        [None, None, "ERDO", "Doors", None, None, None, None],
        [None, None, None, None, None, None, "  ", "blank code"],
    ]
    pd.DataFrame(rows).to_excel(tmp_path / "ttc-subway-delay-codes.xlsx", header=False, index=False)
    pd.DataFrame(
        {
            "_id": [1, 2, 3],
            "CODE": ["EUAC", "EUCC", "EUNT"],
            "DESCRIPTION": [
                "AIR CONDITIONING X",
                "COOLING",
                "EQUIPMENT \u00e2\u0080\u0094 NO TROUBLE FOUND",
            ],
        }
    ).to_csv(tmp_path / "code-descriptions.csv", index=False, encoding="utf-8")


def test_load_code_lookup_merges_sources_xlsx_wins(tmp_path):
    _write_fixture(tmp_path)
    lk = load_code_lookup(tmp_path).set_index("code")
    assert list(load_code_lookup(tmp_path).columns) == ["code", "description", "source"]
    assert lk.index.is_unique
    assert lk.loc["EUAC", "description"] == "AIR CONDITIONING"
    assert lk.loc["EUAC", "source"] == "xlsx_subway"
    assert lk.loc["ERAC", "source"] == "xlsx_srt"
    assert lk.loc["ERAC", "description"] == "SRT AIR CONDITIONING"
    assert lk.loc["EUCC", "source"] == "csv"
    assert "" not in lk.index


def test_load_code_lookup_fixes_mojibake(tmp_path):
    _write_fixture(tmp_path)
    d = load_code_lookup(tmp_path).set_index("code").loc["EUNT", "description"]
    assert "â" not in d and "NO TROUBLE FOUND" in d


def test_fix_mojibake_leaves_clean_text_alone():
    assert fix_mojibake("PLAIN TEXT") == "PLAIN TEXT"
    assert fix_mojibake("A \u2014 B") == "A \u2014 B"
    assert fix_mojibake("A \u00e2 B") == "A - B"


@pytest.mark.parametrize(
    "code,desc,group",
    [
        ("EUAC", "AIR CONDITIONING", "equipment"),
        ("ERDO", None, "equipment"),
        ("PUSTS", "SIGNALS - TRAIN STOPS", "infrastructure"),
        ("SUDP", "DISORDERLY PATRON", "security"),
        ("SUL", None, "security"),
        ("TUOS", "OPERATOR OVERSPEEDING", "staff"),
        ("MUWEA", None, "weather"),
        ("MRWEA", None, "weather"),
        (
            "MUFM",
            "FORCE MAJEURE - DELAY OVER 90 MIN. RE: WEATHER OR MAJOR EVENT",
            "weather",
        ),
        ("MUIRS", "INJURED/ILL CUSTOMER IN STATION - MEDICAL AID REFUSED", "passenger"),
        ("MUPAA", "PASSENGER ASSISTANCE ALARM ACTIVATED - NO TROUBLE FOUND", "passenger"),
        ("MUINF", None, "other"),
        ("MUATC", "ATC PROJECT", "other"),
        ("MUPOL", "HELD BY POLICE - SERVICE SUSPENDED", "other"),
        ("MUTR", "TRAIN DOOR MONITORING", "other"),
        ("MUWI", "WINDOW BROKEN", "other"),
        ("MUPE", "PERSONNEL SHORTAGE", "other"),
        ("MUIE", "INJURED EMPLOYEE", "staff"),
        ("MUNOA", "NO OPERATOR IMMEDIATELY AVAILABLE - NOT E.S.A. RELATED", "staff"),
        ("MULD", "LABOUR DISPUTE - SUBWAY", "staff"),
        ("MUSN", "snow on tracks", "weather"),
    ],
)
def test_code_group_rules(code, desc, group):
    assert code_group(code, desc) == group


@pytest.mark.parametrize("code", [None, "", "XXXXX", "SFAB", "9999"])
def test_code_group_unrecognised_prefix_is_unknown(code):
    assert code_group(code, None) == "unknown"


def test_code_groups_constant():
    assert CODE_GROUPS[-1] == "unknown" and len(CODE_GROUPS) == 8
