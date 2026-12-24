"""What drives delays: the served logistic model's weights as odds ratios."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ttcdelay.features import (
    _CALENDAR_FLAGS,
    _WEATHER_FLAGS,
    HISTORY_COLUMNS,
    WEATHER_COLUMNS,
    add_calendar_features,
)
from ttcdelay.grid import is_service_hour
from ttcdelay.modeling import _CATEGORICAL
from ttcdelay.plots import feature_label, plot_drivers

COLUMNS = ["group", "feature", "effect_log_odds", "odds_ratio"]
# Source column -> group. The categorical columns are their own groups.
GROUP_OF = {
    **{c: c for c in _CATEGORICAL},
    **{c: "calendar flags" for c in _CALENDAR_FLAGS},
    **{c: "weather" for c in (*WEATHER_COLUMNS, *_WEATHER_FLAGS)},
    **{c: "recent history" for c in HISTORY_COLUMNS},
}
CAVEAT = (
    "These are associations in a linear model, not causes. The 7-, 30- and 90-day history rates "
    "are correlated, so they share weight between them; read them as a group."
)
UNITS = (
    "Line, weekday and month effects compare a category with the average of its group. For the "
    "rest, flags: on vs off; continuous: per standard deviation. The weekday hour rows are the "
    "combined effect on an ordinary (non-holiday) Tuesday: the hour's weight against the average "
    "hour, plus each calendar flag that is on at that hour. 1.00 is an average hour with no flag."
)
# An ordinary Tuesday, with no holiday on it or on either side.
_REFERENCE_WEEKDAY = pd.Timestamp("2025-06-10")
TOP_PER_GROUP = 3
TOP_PRINTED = 10


def _source(name: str) -> tuple[str, str]:
    """(source column, feature) of a ``ColumnTransformer`` output name such as
    ``categorical__hour_7``."""
    part, feature = name.split("__", 1)
    column = feature.rsplit("_", 1)[0] if part == "categorical" else feature
    return column, feature


def drivers(bundle: dict) -> pd.DataFrame:
    """One row per model feature: ``group``, ``feature``, ``effect_log_odds``, ``odds_ratio``.

    Numeric and flag features are standardised in the pipeline. A continuous feature's effect is
    its coefficient (per one standard deviation); a 0/1 flag's is the coefficient divided by the
    scaler's ``scale_``, which is the change from off to on. A one-hot category's effect is its
    coefficient minus its group's mean coefficient. Raises ``ValueError`` if ``bundle["model"]``
    is not the logistic pipeline.
    """
    model = bundle.get("model")
    if not (
        isinstance(model, Pipeline)
        and "prep" in model.named_steps
        and isinstance(model.named_steps.get("clf"), LogisticRegression)
    ):
        raise ValueError(
            f"drivers needs a logistic pipeline, not {bundle.get('model_name')!r} "
            f"({type(model).__name__})"
        )
    prep = model.named_steps["prep"]
    numeric = prep.named_transformers_["numeric"]
    scale = dict(
        zip(numeric.get_feature_names_out(), numeric.named_steps["scale"].scale_, strict=True)
    )
    names = prep.get_feature_names_out()
    rows = []
    for name, coef in zip(names, model.named_steps["clf"].coef_[0], strict=True):
        column, feature = _source(name)
        if column in (*_CALENDAR_FLAGS, *_WEATHER_FLAGS):
            coef /= scale[column]
        rows.append((GROUP_OF[column], feature, float(coef)))
    df = pd.DataFrame(rows, columns=COLUMNS[:3])
    one_hot = df["group"].isin(_CATEGORICAL)
    means = df[one_hot].groupby("group")["effect_log_odds"].transform("mean")
    df.loc[one_hot, "effect_log_odds"] -= means
    df["odds_ratio"] = np.exp(df["effect_log_odds"])
    return df


def _weekday_flags() -> pd.DataFrame:
    """The calendar flags of each in-service hour of the reference weekday's service day."""
    day = pd.DataFrame({"hour": range(24)})
    # A service day's 00:00 and 01:00 fall on the next calendar date.
    day["date"] = _REFERENCE_WEEKDAY + pd.to_timedelta((day["hour"] < 2).astype(int), unit="D")
    day = day[is_service_hour(day["date"], day["hour"])]
    return add_calendar_features(day)


def weekday_hour_effects(df: pd.DataFrame) -> pd.DataFrame:
    """``hour``, ``effect_log_odds`` and ``odds_ratio`` of each hour on an ordinary weekday.

    From the table ``drivers`` returns: the hour's centred weight plus the on-versus-off effect
    of every calendar flag that is on at that hour on such a day.
    """
    effects = df.set_index("feature")["effect_log_odds"]
    day = _weekday_flags()
    total = effects.reindex([f"hour_{h}" for h in day["hour"]]).to_numpy(dtype=float)
    for flag in _CALENDAR_FLAGS:
        total = total + day[flag].to_numpy() * effects.get(flag, 0.0)
    out = pd.DataFrame(
        {"hour": day["hour"].to_numpy(), "effect_log_odds": total, "odds_ratio": np.exp(total)}
    )
    return out.dropna().reset_index(drop=True)


def _extreme_hours(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The three highest and three lowest weekday hours, each from highest to lowest."""
    hours = weekday_hour_effects(df).sort_values("odds_ratio", ascending=False)
    hours["feature"] = [f"hour_{h}" for h in hours["hour"]]
    hours["group"] = "weekday hour"
    return hours.head(3), hours.tail(3)


def _largest(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.sort_values("effect_log_odds", key=np.abs, ascending=False).head(n)


def drivers_markdown(df: pd.DataFrame) -> str:
    """The ``TOP_PER_GROUP`` largest effects of each group (for hours, the highest and lowest
    weekday hours), how to read them and the caveat."""
    lines = [
        "# What drives delays",
        "",
        "Effects on the odds of a delay of at least 10 minutes in a line-hour, from the "
        "logistic model's weights.",
        "",
        "| group | feature | odds ratio | log-odds |",
        "| --- | --- | ---: | ---: |",
    ]
    for group in dict.fromkeys(df["group"]):
        if group == "hour":
            part = pd.concat(_extreme_hours(df))
        else:
            part = _largest(df[df["group"] == group], TOP_PER_GROUP)
        for row in part.itertuples():
            lines.append(
                f"| {row.group} | {feature_label(row.feature)} | {row.odds_ratio:.2f} "
                f"| {row.effect_log_odds:+.3f} |"
            )
    return "\n".join([*lines, "", UNITS, "", CAVEAT, ""])


def _print_effects(title: str, part: pd.DataFrame) -> None:
    print(title)
    for row in part.itertuples():
        print(f"  {feature_label(row.feature):<26} odds x{row.odds_ratio:.2f}  ({row.group})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttc-drivers", description=__doc__)
    parser.add_argument("--gap-days", type=int, default=75, help="which saved model to read")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--bundle", type=Path, help="read this model bundle instead of one in --models-dir"
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    name = f"drivers_gap{args.gap_days}d"
    md_path = args.reports_dir / f"{name}.md"
    try:
        saved = args.models_dir / f"model_gap{args.gap_days}d.joblib"
        bundle = joblib.load(args.bundle or saved)
        df = drivers(bundle)
        figure = plot_drivers(
            df, args.reports_dir / "figures" / f"{name}.png", "What moves the odds of a delay"
        )
        md_path.write_text(drivers_markdown(df), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    highest, lowest = _extreme_hours(df)
    other = df[df["group"] != "hour"]
    _print_effects("largest effects apart from hour:", _largest(other, TOP_PRINTED))
    _print_effects("highest weekday hours:", highest)
    _print_effects("lowest weekday hours:", lowest)
    print(f"report: {md_path}")
    print(f"figure: {figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
