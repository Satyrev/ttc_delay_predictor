import pytest

from ttcdelay.cleaning.lines import LINES, normalize_line


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("YU", ("1",)),
        ("BD", ("2",)),
        ("SRT", ("3",)),
        ("SHP", ("4",)),
        ("SHEP", ("4",)),
        ("YUS", ("1",)),
        ("B/D", ("2",)),
        ("BD LINE", ("2",)),
        ("BD LINE 2", ("2",)),
        ("LINE 1", ("1",)),
        ("YU LINE", ("1",)),
        ("BLOOR DANFORTH", ("2",)),
        (" yu ", ("1",)),
        ("YU/BD", ("1", "2")),
        ("YUS/BD", ("1", "2")),
        ("YU / BD", ("1", "2")),
        ("YU/ BD", ("1", "2")),
        ("BD/YU", ("1", "2")),
        ("YU & BD", ("1", "2")),
        ("YU - BD", ("1", "2")),
        ("YU-BD", ("1", "2")),
        ("YU/BD/SHP", ("1", "2", "4")),
        ("BD/YUS", ("1", "2")),
        ("YU/BD LINES", ("1", "2")),
        ("YU/BD LINE", ("1", "2")),
        ("BLOOR-DANFORTH", ("2",)),
        ("YU/YUS", ("1",)),
    ],
)
def test_normalize_line_known(raw, expected):
    assert normalize_line(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [None, float("nan"), "", "999", "EC", "29 DUFFERIN", "506 CARLTON", "YU/29 DUFFERIN", "YU 2"],
)
def test_normalize_line_unknown_returns_empty(raw):
    assert normalize_line(raw) == ()


def test_lines_constant():
    assert LINES == ("1", "2", "3", "4")
