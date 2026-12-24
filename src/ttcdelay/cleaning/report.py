from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import pandas as pd

MAX_EXAMPLES = 20


@dataclass
class CleanReport:
    counts: dict[str, float] = field(default_factory=dict)
    examples: dict[str, list[str]] = field(default_factory=dict)

    def add(self, name: str, value: float, examples: Iterable[str] = ()) -> None:
        self.counts[name] = self.counts.get(name, 0) + value
        kept = self.examples.setdefault(name, [])
        for ex in examples:
            if len(kept) >= MAX_EXAMPLES:
                break
            kept.append(str(ex))

    def merge(self, other: CleanReport) -> None:
        for name, value in other.counts.items():
            self.add(name, value, other.examples.get(name, ()))

    def to_frame(self) -> pd.DataFrame:
        rows = [
            (name, float(value), " | ".join(self.examples.get(name, [])))
            for name, value in self.counts.items()
        ]
        return pd.DataFrame(rows, columns=["check_name", "value", "detail"])
