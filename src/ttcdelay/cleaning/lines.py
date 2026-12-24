"""Normalise raw TTC ``Line`` labels to the subway lines 1-4."""

import re

LINES = ("1", "2", "3", "4")

TOKEN_MAP = {
    **dict.fromkeys(("YU", "YUS", "1", "YONGE UNIVERSITY", "YONGE-UNIVERSITY"), "1"),
    **dict.fromkeys(("BD", "B/D", "2", "BLOOR DANFORTH", "BLOOR-DANFORTH"), "2"),
    **dict.fromkeys(("SRT", "3", "RT"), "3"),
    **dict.fromkeys(("SHP", "SHEP", "4", "SHEPPARD"), "4"),
}

_NOISE_WORDS = re.compile(r"\b(?:LINES|LINE|SUBWAY)\b")
_SEPARATORS = re.compile(r"[/&,-]")


def _tidy(text: str) -> str:
    return " ".join(_NOISE_WORDS.sub(" ", text).split())


def _resolve_token(token: str) -> str | None:
    if token in TOKEN_MAP:
        return TOKEN_MAP[token]
    words = token.split()
    mapped = {TOKEN_MAP.get(word) for word in words}
    if words and len(mapped) == 1 and None not in mapped:
        return mapped.pop()
    return None


def normalize_line(raw: object) -> tuple[str, ...]:
    """Return the sorted, de-duplicated lines named by ``raw``.

    Returns ``()`` if the value is missing or any part of it cannot be mapped.
    """
    if not isinstance(raw, str):
        return ()
    text = _tidy(raw.upper())
    if text in TOKEN_MAP:
        return (TOKEN_MAP[text],)
    lines = set()
    for part in _SEPARATORS.split(text):
        line = _resolve_token(part.strip())
        if line is None:
            return ()
        lines.add(line)
    return tuple(sorted(lines))
