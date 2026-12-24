"""TTC delay-code lookup, mojibake repair and code grouping."""

import re
from pathlib import Path

import pandas as pd

CODE_GROUPS = (
    "equipment",
    "infrastructure",
    "security",
    "staff",
    "passenger",
    "weather",
    "other",
    "unknown",
)

_PREFIX_GROUPS = {
    "E": "equipment",
    "P": "infrastructure",
    "S": "security",
    "T": "staff",
}
_WEATHER_WORDS = ("WEATHER", "SNOW", "ICE", "FLOOD", "STORM", "RAIN", "WIND", "FORCE MAJEURE")
_STAFF_WORDS = ("EMPLOYEE", "OPERATOR", "CREW", "COLLECTOR", "CLERK", "LABOUR", "STAFF")
_PASSENGER_WORDS = (
    "PASSENGER",
    "PATRON",
    "CUSTOMER",
    "PERSON",
    "INJURED",
    "ILL",
    "PAA",
    "UNSANITARY",
    "DISORDERLY",
    "TRESPASS",
)


def _word_regex(words: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b")


_WEATHER_RE = _word_regex(_WEATHER_WORDS)
_STAFF_RE = _word_regex(_STAFF_WORDS)
_PASSENGER_RE = _word_regex(_PASSENGER_WORDS)

_XLSX_NAME = "ttc-subway-delay-codes.xlsx"
_CSV_NAME = "code-descriptions.csv"


def fix_mojibake(s: str) -> str:
    """Repair UTF-8 text that was decoded as cp1252/latin-1."""
    for encoding in ("cp1252", "latin-1"):
        try:
            s = s.encode(encoding).decode("utf-8")
            break
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return s.replace(" â ", " - ")


def _clean_pairs(codes: pd.Series, descriptions: pd.Series, source: str) -> pd.DataFrame:
    frame = pd.DataFrame({"code": codes, "description": descriptions}).dropna(subset=["code"])
    frame["code"] = frame["code"].astype(str).str.strip().str.upper()
    frame["description"] = frame["description"].fillna("").astype(str).str.strip().str.upper()
    frame = frame[frame["code"] != ""]
    frame["source"] = source
    return frame


def load_code_lookup(ttc_dir: Path) -> pd.DataFrame:
    """One row per delay code (``code, description, source``); xlsx beats csv."""
    xlsx = pd.read_excel(Path(ttc_dir) / _XLSX_NAME, header=None).iloc[2:]
    csv = pd.read_csv(Path(ttc_dir) / _CSV_NAME, encoding="utf-8-sig", dtype=str)
    csv["DESCRIPTION"] = csv["DESCRIPTION"].map(
        lambda d: fix_mojibake(d) if isinstance(d, str) else d
    )
    parts = [
        _clean_pairs(xlsx[2], xlsx[3], "xlsx_subway"),
        _clean_pairs(xlsx[6], xlsx[7], "xlsx_srt"),
        _clean_pairs(csv["CODE"], csv["DESCRIPTION"], "csv"),
    ]
    merged = pd.concat(parts, ignore_index=True).drop_duplicates("code", keep="first")
    return merged.reset_index(drop=True)[["code", "description", "source"]]


def code_group(code: str | None, description: str | None) -> str:
    """Broad group for a delay code: by prefix, with keywords for ``M?`` codes."""
    if not isinstance(code, str):
        return "unknown"
    code = code.strip().upper()
    if len(code) < 2 or code[1] not in "UR" or code[0] not in "EMPST":
        return "unknown"
    if code[0] != "M":
        return _PREFIX_GROUPS[code[0]]
    if "WEA" in code:
        return "weather"
    text = description.upper() if isinstance(description, str) else ""
    if _WEATHER_RE.search(text):
        return "weather"
    if _STAFF_RE.search(text):
        return "staff"
    if _PASSENGER_RE.search(text):
        return "passenger"
    return "other"
