import subprocess
import sys

import pandas as pd

from ttcdelay.features import FEATURE_COLUMNS
from ttcdelay.sample import main, make_sample_features


def test_importing_modeling_does_not_load_lightgbm():
    out = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys, ttcdelay.modeling; print('lightgbm' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "False"


def test_make_sample_features_is_deterministic():
    a = make_sample_features()
    b = make_sample_features()
    pd.testing.assert_frame_equal(a, b)
    assert {*FEATURE_COLUMNS, "date", "service_date", "hit", "max_delay"} <= set(a.columns)
    assert set(a["line"]) == {"1", "2", "4"}


def test_ttc_sample_writes_parquet(tmp_path):
    out = tmp_path / "f.parquet"
    assert main(["--out", str(out)]) == 0
    assert len(pd.read_parquet(out)) == len(make_sample_features())
