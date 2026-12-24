from __future__ import annotations

import re
from functools import lru_cache
from importlib import resources

import pandas as pd
from rapidfuzz import fuzz, process

_TRAILING = {
    "STATION", "STN", "STATON", "SATION", "STATIO", "STAT", "STA", "ST.",
    "BD", "YUS", "YU", "SRT", "SHP", "SHEP",
}  # fmt: skip
_MIN_FUZZY_LEN = 4


_LINE_TAGS = {"BD", "YUS", "YU", "SRT", "SHP", "SHEP"}


def _clean_with_tags(raw: object) -> tuple[str, frozenset[str]]:
    if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
        return "", frozenset()
    text = " ".join(str(raw).upper().split())
    text = re.sub(r"\(.*$", "", text)  # parenthetical, possibly unclosed (22-char truncation)
    text = re.split(r" TO(?: |$)", text)[0]  # truncated tails can end in a bare "TO"
    tokens = text.split()
    tags: set[str] = set()
    while tokens and tokens[-1] in _TRAILING:
        last = tokens.pop()
        if last in _LINE_TAGS:
            tags.add(last)
    return re.sub(r"\bST\.", "ST", " ".join(tokens)).strip(), frozenset(tags)


def clean_station_text(raw: object) -> str:
    """Upper-case and strip a raw station value, dropping tags, suffixes and 'A TO B' tails."""
    return _clean_with_tags(raw)[0]


def _read_reference(name: str) -> pd.DataFrame:
    path = resources.files("ttcdelay").joinpath("reference", name)
    with resources.as_file(path) as p:
        return pd.read_csv(p, dtype=str)


class StationMatcher:
    def __init__(
        self, stations: pd.DataFrame, aliases: pd.DataFrame, fuzzy_threshold: int = 90
    ) -> None:
        self._canonical = set(stations["station"])
        self._aliases = dict(zip(aliases["alias"], aliases["station"], strict=True))
        self._choices = {name: name for name in self._canonical}
        self._choices.update(self._aliases)
        self._names = list(self._choices)
        self._threshold = fuzzy_threshold
        self._cache: dict[str, str | None] = {}

    @classmethod
    def default(cls) -> StationMatcher:
        return _default_matcher()

    def match(self, raw: object) -> str | None:
        cleaned, tags = _clean_with_tags(raw)
        if cleaned == "YONGE":  # ambiguous name: the stripped line tag decides the station
            if tags & {"SHP", "SHEP"}:
                return "SHEPPARD-YONGE"
            if "BD" in tags:
                return "BLOOR-YONGE"
        if cleaned not in self._cache:
            self._cache[cleaned] = self._match_cleaned(cleaned)
        return self._cache[cleaned]

    def _match_cleaned(self, cleaned: str) -> str | None:
        if cleaned in self._canonical:
            return cleaned
        if cleaned in self._aliases:
            return self._aliases[cleaned]
        if len(cleaned) < _MIN_FUZZY_LEN:
            return None
        hit = process.extractOne(
            cleaned, self._names, scorer=fuzz.ratio, score_cutoff=self._threshold
        )
        return self._choices[hit[0]] if hit else None


@lru_cache(maxsize=1)
def _default_matcher() -> StationMatcher:
    return StationMatcher(_read_reference("stations.csv"), _read_reference("station_aliases.csv"))
