"""Read the ECCC station inventory and list Toronto stations with hourly data."""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

HEADER_START = '"Name"'
COLUMNS = ["Name", "Station ID", "Climate ID", "HLY First Year", "HLY Last Year"]


def load_inventory(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8-sig") as f:
        lines = [line for line in f]
    n = next((i for i, line in enumerate(lines) if line.startswith(HEADER_START)), None)
    if n is None:
        raise ValueError(f"no header row starting with {HEADER_START} in {path}")
    return pd.read_csv(
        path,
        skiprows=n,
        encoding="utf-8-sig",
        dtype={"Climate ID": str},
    )


def toronto_hourly_candidates(inv: pd.DataFrame, first_year: int, last_year: int) -> pd.DataFrame:
    keep = (
        (inv["Province"] == "ONTARIO")
        & inv["Name"].str.contains("TORONTO", case=False, na=False)
        & (inv["HLY First Year"] <= first_year)
        & (inv["HLY Last Year"] >= last_year)
    )
    return inv.loc[keep, COLUMNS].sort_values("HLY First Year")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m ttcdelay.stations <inventory.csv>", file=sys.stderr)
        return 2
    cands = toronto_hourly_candidates(load_inventory(Path(argv[0])), 2014, date.today().year - 1)
    print(cands.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
