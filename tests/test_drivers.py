import re

import joblib
import numpy as np
import pandas as pd
import pytest

from ttcdelay import drivers
from ttcdelay.features import _CALENDAR_FLAGS, _WEATHER_FLAGS
from ttcdelay.modeling import FEATURE_COLUMNS

ONE_HOT = ("line", "hour", "weekday", "month")
GROUPS = {*ONE_HOT, "calendar flags", "weather", "recent history"}


def _rows_for(df: pd.DataFrame, column: str) -> pd.DataFrame:
    pattern = rf"{column}_\d+" if column in ONE_HOT else re.escape(column)
    return df[df["feature"].str.fullmatch(pattern)]


@pytest.fixture(scope="module")
def table(sample_snapshot):
    return drivers.drivers(sample_snapshot.bundle)


def test_drivers_groups_and_reference(table):
    assert list(table.columns) == ["group", "feature", "effect_log_odds", "odds_ratio"]
    assert set(table["group"]) == GROUPS
    for group in ONE_HOT:
        effects = table.loc[table["group"] == group, "effect_log_odds"]
        assert effects.sum() == pytest.approx(0, abs=1e-9)
    assert np.allclose(table["odds_ratio"], np.exp(table["effect_log_odds"]))
    seen = 0
    for column in FEATURE_COLUMNS:
        rows = _rows_for(table, column)
        assert len(rows) >= 1, column
        assert rows["group"].nunique() == 1, column
        seen += len(rows)
    assert seen == len(table) and table["feature"].is_unique
    groups = table.set_index("feature")["group"]
    assert groups["days_since_major"] == groups["line_rate_90d"] == "recent history"


def test_drivers_effects_follow_raw_coefficients(sample_snapshot, table):
    pipeline = sample_snapshot.bundle["model"]
    names = pipeline.named_steps["prep"].get_feature_names_out()
    raw = {
        name.split("__", 1)[1]: coef
        for name, coef in zip(names, pipeline.named_steps["clf"].coef_[0], strict=True)
    }
    for group in ONE_HOT:
        part = table[table["group"] == group]
        by_raw = sorted(part["feature"], key=raw.__getitem__)
        assert list(part.sort_values("effect_log_odds")["feature"]) == by_raw
    flag = table.set_index("feature")["effect_log_odds"]
    assert flag["temp_c"] == pytest.approx(raw["temp_c"])  # already per standard deviation


def _coef_and_scale(bundle: dict) -> tuple[dict, dict]:
    prep = bundle["model"].named_steps["prep"]
    coefs = bundle["model"].named_steps["clf"].coef_[0]
    coef = {
        n.split("__", 1)[1]: c for n, c in zip(prep.get_feature_names_out(), coefs, strict=True)
    }
    numeric = prep.named_transformers_["numeric"]
    scale = dict(
        zip(numeric.get_feature_names_out(), numeric.named_steps["scale"].scale_, strict=True)
    )
    return coef, scale


def test_flag_effects_are_on_vs_off(sample_snapshot, table):
    coef, scale = _coef_and_scale(sample_snapshot.bundle)
    effects = table.set_index("feature")["effect_log_odds"]
    for flag in (*_CALENDAR_FLAGS, *_WEATHER_FLAGS):
        assert effects[flag] == pytest.approx(coef[flag] / scale[flag]), flag


def test_weekday_hour_effect_adds_active_flags(table):
    effects = table.set_index("feature")["effect_log_odds"]
    hours = drivers.weekday_hour_effects(table).set_index("hour")
    assert list(hours.index) == list(range(5, 24))  # the sample data has no other hours
    combined = hours["effect_log_odds"]
    assert combined[5] == pytest.approx(effects["hour_5"] + effects["is_first_service_hour"])
    assert combined[7] == pytest.approx(effects["hour_7"] + effects["is_rush_hour"])
    assert combined[12] == pytest.approx(effects["hour_12"])
    assert np.allclose(hours["odds_ratio"], np.exp(combined))


def test_drivers_markdown_lists_extreme_weekday_hours(table):
    text = drivers.drivers_markdown(table)
    ordered = drivers.weekday_hour_effects(table).sort_values("odds_ratio", ascending=False)
    rows = [line for line in text.splitlines() if line.startswith("| weekday hour |")]
    expected = pd.concat([ordered.head(3), ordered.tail(3)])
    assert [r.split("|")[2].strip() for r in rows] == [f"{h:02d}:00" for h in expected["hour"]]
    assert "flags: on vs off; continuous: per standard deviation" in text


@pytest.mark.parametrize("model", [object(), None])
def test_drivers_rejects_non_logistic(model):
    with pytest.raises(ValueError, match="logistic"):
        drivers.drivers({"model": model, "model_name": "lightgbm"})


def test_drivers_markdown_has_caveat(table):
    text = drivers.drivers_markdown(table)
    assert (
        "These are associations in a linear model, not causes. The 7-, 30- and 90-day history "
        "rates are correlated, so they share weight between them; read them as a group."
    ) in text
    for group in GROUPS - {"hour"} | {"weekday hour"}:
        assert f"| {group} |" in text


def test_main_writes_report_and_figure(sample_snapshot, tmp_path, capsys):
    models = tmp_path / "models"
    models.mkdir()
    joblib.dump(sample_snapshot.bundle, models / "model_gap75d.joblib")
    reports = tmp_path / "reports"
    argv = ["--gap-days", "75", "--models-dir", str(models), "--reports-dir", str(reports)]
    assert drivers.main(argv) == 0
    assert (reports / "drivers_gap75d.md").is_file()
    assert (reports / "figures" / "drivers_gap75d.png").is_file()
    assert "odds x" in capsys.readouterr().out


def test_main_reads_the_bundle_it_is_given(sample_snapshot, tmp_path):
    bundle = tmp_path / "served.joblib"
    joblib.dump(sample_snapshot.bundle, bundle)
    argv = ["--bundle", str(bundle), "--models-dir", str(tmp_path / "none")]
    assert drivers.main([*argv, "--reports-dir", str(tmp_path)]) == 0
    assert (tmp_path / "drivers_gap75d.md").is_file()


def test_main_reports_missing_bundle(tmp_path, capsys):
    assert drivers.main(["--models-dir", str(tmp_path), "--reports-dir", str(tmp_path)]) == 1
    assert "ERROR" in capsys.readouterr().out
