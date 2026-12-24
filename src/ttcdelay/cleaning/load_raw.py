from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_COLUMNS = [
    "Date",
    "Time",
    "Day",
    "Station",
    "Code",
    "Min Delay",
    "Min Gap",
    "Bound",
    "Line",
    "Vehicle",
]
CSV_NAME = "ttc-subway-delay-data-since-2025.csv"


def find_delay_files(ttc_dir: Path) -> list[Path]:
    files = [
        p
        for p in Path(ttc_dir).glob("ttc-subway-delay*.xlsx")
        if "codes" not in p.name and "readme" not in p.name
    ]
    csv = Path(ttc_dir) / CSV_NAME
    if csv.exists():
        files.append(csv)
    if not files:
        raise FileNotFoundError(f"no TTC delay files found in {ttc_dir}")
    return sorted(files, key=lambda p: p.name)


def _check_columns(df: pd.DataFrame, label: str) -> pd.DataFrame:
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{label}: missing columns {missing}")
    return df[RAW_COLUMNS]


def load_ttc_raw(ttc_dir: Path) -> pd.DataFrame:
    frames = []
    for path in find_delay_files(ttc_dir):
        if path.suffix == ".csv":
            df = pd.read_csv(path, encoding="utf-8-sig")
            df = _check_columns(df, path.name).assign(source=path.name)
            frames.append(df)
        else:
            for sheet, sdf in pd.read_excel(path, sheet_name=None).items():
                label = f"{path.name}#{sheet}"
                frames.append(_check_columns(sdf, label).assign(source=label))
    return pd.concat(frames, ignore_index=True)
