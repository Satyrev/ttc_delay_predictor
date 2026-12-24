"""Chart functions for the exploratory analysis: one PNG (1600x900, 200 dpi) per function.

Style follows the project's chart constraints: light surface, fixed colour per line, direct
labels at line ends (the orange/aqua/yellow lines are below 3:1 contrast on white), one y axis,
y-grid only, no number on every point. Every function closes its figure and returns ``out``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from ttcdelay.modeling import MODEL_ORDER  # noqa: E402

LINE_COLORS = {"1": "#257de0", "2": "#f47230", "3": "#00b894", "4": "#f2a600"}
LINE_NAMES = {
    "1": "Line 1 Yonge–University",
    "2": "Line 2 Bloor–Danforth",
    "3": "Line 3 Scarborough RT",
    "4": "Line 4 Sheppard",
}
# Categorical slots 6-8: deliberately unlike the line colours.
CAUSE_COLORS = ["#008a17", "#6a4ce2", "#ec4647"]
OTHER_COLOR = "#9c9c9c"
OTHER_NAME = "other causes"
DRY_COLOR = "#9c9c9c"
WET_COLOR = "#257de0"
SINGLE_COLOR = "#257de0"
# Model colours: the categorical slots in MODEL_ORDER order.
MODEL_COLORS = dict(zip(MODEL_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600"], strict=True))

SURFACE = "#ffffff"
TEXT = "#191919"
SECONDARY = "#666666"
GRID = "#e5e5e5"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BLUE_CMAP = LinearSegmentedColormap.from_list("ttc_blue", BLUE_RAMP)

LINE_WIDTH = 2.0
MARKER_SIZE = 5.0
LEFT = 0.09
FIG_SIZE = (8, 4.5)
DPI = 200
CLOSURE_X = 2023.56  # line 3 closed 2023-07-24
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "text.color": TEXT,
            "axes.labelcolor": SECONDARY,
            "axes.edgecolor": SECONDARY,
            "xtick.color": SECONDARY,
            "ytick.color": SECONDARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "font.family": "DejaVu Sans",
        }
    )


def _new(title: str, subtitle: str | None, right: float = 0.88, bottom: float = 0.13):
    apply_style()
    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
    top = 0.80 if subtitle else 0.86
    ax = fig.add_axes((LEFT, bottom, right - LEFT, top - bottom))
    fig.text(LEFT, 0.95, title, fontsize=13, fontweight="bold", color=TEXT, va="top", ha="left")
    if subtitle:
        fig.text(LEFT, 0.885, subtitle, fontsize=10, color=SECONDARY, va="top", ha="left")
    return fig, ax


def _footnote(fig, text: str) -> None:
    fig.text(LEFT, 0.02, text, fontsize=8, color=SECONDARY, ha="left", va="bottom")


def _save(fig, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out, dpi=DPI)
    finally:
        plt.close(fig)
    return out


def _pct_axis(ax, ymax: float | None = None) -> None:
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylim(0, ymax)


def _spread(ys: list[float], gap: float) -> list[float]:
    """Nudge label heights apart so neighbours are at least ``gap`` apart (order preserved)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for prev, cur in zip(order, order[1:], strict=False):
        out[cur] = max(out[cur], out[prev] + gap)
    return out


def _end_labels(ax, items: list[tuple[float, float, str, str]], gap_frac: float = 0.06) -> None:
    """Direct labels right of the line ends. items = (x_end, y_end, text, colour).

    Labels sit on a white box (so a rule behind them never runs through the text); a label
    nudged away from its point gets a short leader line.
    """
    lo, hi = ax.get_ylim()
    ys = _spread([it[1] for it in items], (hi - lo) * gap_frac)
    pts_per_unit = ax.get_position().height * FIG_SIZE[1] * 72 / (hi - lo)
    for (x, y, text, colour), y_lab in zip(items, ys, strict=True):
        dy = (y_lab - y) * pts_per_unit
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(9, dy),
            textcoords="offset points",
            xycoords="data",
            color=colour,
            fontsize=9,
            fontweight="bold",
            va="center",
            annotation_clip=False,
            zorder=7,
            bbox={"boxstyle": "square,pad=0.15", "fc": SURFACE, "ec": "none"},
            arrowprops=(
                {"arrowstyle": "-", "color": colour, "lw": 0.8, "shrinkA": 1, "shrinkB": 4}
                if abs(dy) > 3.6
                else None
            ),
        )


def plot_rate_by_hour_and_line(
    df: pd.DataFrame, out: Path, title: str, subtitle: str | None = None
) -> Path:
    fig, ax = _new(title, subtitle)
    ymax = float(df["rate"].max()) * 1.3
    _pct_axis(ax, ymax)
    ax.axvspan(2, 5, color="#f0f0f0", zorder=0, lw=0)
    ax.text(
        3.5,
        ymax * 0.55,
        "subway mostly closed",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8,
        color=SECONDARY,
    )
    items = []
    for line in sorted(df["line"].unique()):
        d = df[df["line"] == line].sort_values("hour")
        ax.plot(
            d["hour"],
            d["rate"],
            color=LINE_COLORS[line],
            lw=LINE_WIDTH,
            label=LINE_NAMES[line],
            zorder=3,
        )
        items.append((d["hour"].iloc[-1], d["rate"].iloc[-1], f"Line {line}", LINE_COLORS[line]))
    ax.set_xlim(0, 23)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlabel("Hour of day (local time)")
    ax.set_ylabel("Line-hours with a ≥10 min delay")
    _end_labels(ax, items)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0))
    return _save(fig, out)


def plot_weekday_hour_heatmap(
    df: pd.DataFrame, out: Path, title: str, subtitle: str, vmax: float | None = None
) -> Path:
    """Weekday x hour heatmap. ``vmax`` caps the colour scale so one extreme cell cannot wash
    out the rest; cells above the cap get a ▲ and are named, with their value, in a footnote."""
    fig, ax = _new(title, subtitle, right=0.80)
    grid = df.pivot(index="weekday", columns="hour", values="rate").sort_index()
    grid = grid.reindex(columns=range(24))
    im = ax.imshow(
        grid.to_numpy(dtype=float),
        aspect="auto",
        cmap=BLUE_CMAP,
        vmin=0,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_yticks(range(len(grid)), [WEEKDAYS[int(d) - 1] for d in grid.index])
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.tick_params(length=0)
    ax.set_xlabel("Hour of day (local time)")
    cax = fig.add_axes((0.83, 0.13, 0.02, 0.67))
    capped = df[df["rate"] > vmax] if vmax is not None else df.iloc[0:0]
    cb = fig.colorbar(im, cax=cax, extend="max" if len(capped) else "neither")
    cb.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9)
    cb.set_label("Line-hours with a ≥10 min delay", color=SECONDARY, fontsize=9)
    if len(capped):
        names = []
        for _, r in capped.sort_values("rate", ascending=False).iterrows():
            ax.text(
                int(r["hour"]),
                list(grid.index).index(r["weekday"]),
                "▲",
                ha="center",
                va="center",
                color=SURFACE,
                fontsize=9,
            )
            day = WEEKDAYS[int(r["weekday"]) - 1]
            names.append(f"{day} {int(r['hour']):02d}:00 ({r['rate']:.1%})")
        _footnote(fig, f"Colour scale capped at {vmax:.1%}; ▲ above the cap: {', '.join(names)}")
    return _save(fig, out)


def _partial_marker(ax, x, y, color, rank: int = 0) -> None:
    """Hollow marker; a higher ``rank`` draws a larger ring underneath so overlaps stay visible."""
    ax.plot(
        [x],
        [y],
        marker="o",
        ms=MARKER_SIZE + 3.5 * rank,
        mfc=SURFACE,
        mec=color,
        mew=1.5,
        ls="none",
        zorder=5 - rank * 0.1,
    )


def _draw_partial_markers(ax, hollows: list[tuple[float, float, str]]) -> None:
    """Hollow end markers; the lowest of a close pair gets the larger ring."""
    ordered = sorted(hollows, key=lambda h: -h[1])
    ys = [h[1] for h in ordered]
    rank = 0
    for i, (x, y, colour) in enumerate(ordered):
        if i and ys[i - 1] - y < 0.15 * max(ys[0], 1e-12):
            rank += 1
        else:
            rank = 0
        _partial_marker(ax, x, y, colour, rank)


def plot_rate_by_year_and_line(
    df: pd.DataFrame,
    out: Path,
    title: str,
    partial_year: int | None,
    subtitle: str | None = None,
    partial_note: str | None = None,
) -> Path:
    fig, ax = _new(title, subtitle)
    ymax = float(df["rate"].max()) * 1.12
    _pct_axis(ax, ymax)
    items = []
    hollows = []
    for line in sorted(df["line"].unique()):
        d = df[df["line"] == line].sort_values("year")
        colour = LINE_COLORS[line]
        solid = d
        hollow = None
        if partial_year is not None and int(d["year"].iloc[-1]) == partial_year:
            solid, hollow = d.iloc[:-1], d.iloc[-1]
        ax.plot(
            d["year"],
            d["rate"],
            color=colour,
            lw=LINE_WIDTH,
            zorder=3,
            label=LINE_NAMES[line],
        )
        ax.plot(
            solid["year"],
            solid["rate"],
            ls="none",
            marker="o",
            ms=MARKER_SIZE,
            color=colour,
            zorder=4,
        )
        if hollow is not None:
            hollows.append((hollow["year"], hollow["rate"], colour))
        items.append((d["year"].iloc[-1], d["rate"].iloc[-1], f"Line {line}", colour))
    _draw_partial_markers(ax, hollows)
    ax.axvline(CLOSURE_X, color=SECONDARY, lw=1, ls="--", zorder=2)
    ax.text(
        CLOSURE_X - 0.1,
        ymax * 0.97,
        "Line 3 closed Jul 2023",
        ha="right",
        va="top",
        fontsize=8,
        color=SECONDARY,
    )
    years = sorted(df["year"].unique())
    ax.set_xticks(years, [str(int(y)) for y in years])
    ax.set_xlim(years[0] - 0.4, years[-1] + 0.4)
    ax.set_ylabel("Line-hours with a ≥10 min delay")
    _end_labels(ax, items)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93))
    if partial_note:
        _footnote(fig, partial_note)
    return _save(fig, out)


def plot_rate_by_month(df: pd.DataFrame, out: Path, title: str, subtitle: str) -> Path:
    fig, ax = _new(title, subtitle, right=0.85)
    d = df.sort_values("month")
    overall = (
        float(d["hits"].sum() / d["line_hours"].sum()) if "hits" in d else float(d["rate"].mean())
    )
    ymax = max(float(d["rate"].max()), overall) * 1.25
    _pct_axis(ax, ymax)
    ax.bar(d["month"], d["rate"], width=0.6, color=SINGLE_COLOR, edgecolor=SURFACE, linewidth=1.5)
    ax.axhline(overall, color=SECONDARY, lw=1.2, ls=":", zorder=4)
    ax.annotate(
        "all-year average",
        xy=(12.5, overall),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=SECONDARY,
        annotation_clip=False,
    )
    ax.set_xticks(range(1, 13), MONTHS)
    ax.set_xlim(0.4, 12.6)
    ax.set_ylabel("Line-hours with a ≥10 min delay")
    return _save(fig, out)


def plot_causes_by_year(
    df: pd.DataFrame,
    out: Path,
    title: str,
    partial_year: int | None,
    subtitle: str | None = None,
    partial_note: str | None = None,
) -> Path:
    causes = (
        list(df["cause"].cat.categories)
        if hasattr(df["cause"], "cat")
        else list(dict.fromkeys(df["cause"]))
    )
    named = [c for c in causes if c != OTHER_NAME]
    if len(named) > len(CAUSE_COLORS):
        raise ValueError(
            f"{len(named)} named causes but only {len(CAUSE_COLORS)} cause colours; use top<=3"
        )
    fig, ax = _new(title, subtitle, right=0.84)
    ax.set_ylim(0, float(df["incidents"].max()) * 1.12)
    colours = {c: CAUSE_COLORS[i] for i, c in enumerate(named)}
    colours[OTHER_NAME] = OTHER_COLOR
    items = []
    hollows = []
    for cause in causes:
        d = df[df["cause"] == cause].sort_values("year")
        colour = colours[cause]
        name = str(cause).capitalize()
        solid, hollow = d, None
        if partial_year is not None and int(d["year"].iloc[-1]) == partial_year:
            solid, hollow = d.iloc[:-1], d.iloc[-1]
        ax.plot(d["year"], d["incidents"], color=colour, lw=LINE_WIDTH, zorder=3, label=name)
        ax.plot(
            solid["year"],
            solid["incidents"],
            ls="none",
            marker="o",
            ms=MARKER_SIZE,
            color=colour,
            zorder=4,
        )
        if hollow is not None:
            hollows.append((hollow["year"], hollow["incidents"], colour))
        items.append((d["year"].iloc[-1], d["incidents"].iloc[-1], name, colour))
    _draw_partial_markers(ax, hollows)
    years = sorted(df["year"].unique())
    ax.set_xticks(years, [str(int(y)) for y in years])
    ax.set_xlim(years[0] - 0.4, years[-1] + 0.4)
    ax.set_ylabel("Incidents of ≥10 min (distinct)")
    _end_labels(ax, items)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0))
    if partial_note:
        _footnote(fig, partial_note)
    return _save(fig, out)


def _compact_n(n: float) -> str:
    return f"n={n / 1000:.1f}k" if n >= 1000 else f"n={int(n)}"


def plot_rate_by_freezing_and_wet(
    df: pd.DataFrame, out: Path, title: str, subtitle: str | None = None
) -> Path:
    fig, ax = _new(title, subtitle, right=0.88, bottom=0.2)
    freezing = (
        list(df["freezing"].cat.categories)
        if hasattr(df["freezing"], "cat")
        else list(dict.fromkeys(df["freezing"]))
    )
    ymax = float(df["ci_high"].max()) * 1.2
    _pct_axis(ax, ymax)
    width, offset = 0.32, 0.18
    for gi, group in enumerate(freezing):
        for wet, colour, dx in (("dry", DRY_COLOR, -offset), ("wet", WET_COLOR, offset)):
            row = df[(df["freezing"] == group) & (df["wet"] == wet)]
            if row.empty:
                continue
            r = row.iloc[0]
            x = gi + dx
            ax.bar(
                [x],
                [r["rate"]],
                width=width,
                color=colour,
                edgecolor=SURFACE,
                linewidth=1.5,
                label=wet if gi == 0 else None,
            )
            ax.errorbar(
                [x],
                [r["rate"]],
                yerr=[[r["rate"] - r["ci_low"]], [r["ci_high"] - r["rate"]]],
                fmt="none",
                ecolor=SECONDARY,
                elinewidth=1.2,
                capsize=3,
                capthick=1.2,
                zorder=4,
            )
            ax.annotate(
                wet,
                xy=(x, 0),
                xycoords=("data", "axes fraction"),
                xytext=(0, -9),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=9,
                color=TEXT,
            )
            ax.annotate(
                _compact_n(r["line_hours"]),
                xy=(x, 0),
                xycoords=("data", "axes fraction"),
                xytext=(0, -21),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=7.5,
                color=SECONDARY,
            )
    # label only the extreme bars: the highest and the lowest rate
    for pick in (df["rate"].idxmax(), df["rate"].idxmin()):
        r = df.loc[pick]
        dx = offset if r["wet"] == "wet" else -offset
        ax.annotate(
            f"{r['rate'] * 100:.1f}%",
            xy=(freezing.index(r["freezing"]) + dx, r["ci_high"]),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=TEXT,
        )
    ax.set_xticks(range(len(freezing)), freezing)
    ax.tick_params(axis="x", length=0, pad=34)
    ax.set_xlim(-0.6, len(freezing) - 0.4)
    ax.set_ylabel("Line-hours with a ≥10 min delay")
    ax.legend(loc="upper right")
    _footnote(
        fig,
        "Bars: share of line-hours; whiskers: 95% Wilson interval, assuming independent "
        "line-hours; n = line-hours",
    )
    return _save(fig, out)


LEGEND_NAMES = {"lightgbm_recent": "lightgbm (recency)"}


def plot_calibration(tables: dict[str, dict[str, pd.DataFrame]], out: Path, title: str) -> Path:
    """Reliability by decile: validate and test panels side by side, one line per model.

    A single shared legend under the subtitle names the models (no in-panel labels).

    ``tables[split][model]`` is a ``reliability_table`` (columns bin, n, mean_pred, frac_pos).
    Both axes share one 0..max range in every panel, so the dashed diagonal is a true 45 degrees.
    """
    unknown = [m for t in tables.values() for m in t if m not in MODEL_COLORS]
    if unknown:
        raise ValueError(f"no colour for model {unknown[0]!r}; known: {list(MODEL_COLORS)}")
    peak = max(
        (
            float(max(t["mean_pred"].max(), t["frac_pos"].max()))
            for m in tables.values()
            for t in m.values()
            if len(t)
        ),
        default=0.0,
    )
    top = max(peak * 1.1, 0.05)

    apply_style()
    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
    bottom, top_edge, width = 0.16, 0.70, 0.30
    fig.text(LEFT, 0.95, title, fontsize=13, fontweight="bold", color=TEXT, va="top", ha="left")
    fig.text(
        LEFT,
        0.885,
        "Reliability by decile, validate 2024 vs test 2025–26",
        fontsize=10,
        color=SECONDARY,
        va="top",
        ha="left",
    )
    panels = (("validate", "Validate 2024", LEFT), ("test", "Test 2025–26", 0.55))
    first = None
    present: set[str] = set()
    for split, panel_title, x0 in panels:
        ax = fig.add_axes((x0, bottom, width, top_edge - bottom), sharey=first)
        first = first or ax
        ax.set_title(panel_title, fontsize=10, fontweight="normal", color=SECONDARY, loc="left")
        ax.grid(True, axis="y")
        ax.plot([0, top], [0, top], color=SECONDARY, lw=1.2, ls="--", zorder=2)
        if split == "validate":
            ax.text(
                0.97,
                0.3,
                "perfectly calibrated\n(dashed line)",
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=8,
                color=SECONDARY,
            )
        for model in MODEL_ORDER:
            t = tables.get(split, {}).get(model)
            if t is None or t.empty:
                continue
            t = t.sort_values("mean_pred")
            colour = MODEL_COLORS[model]
            ax.plot(
                t["mean_pred"],
                t["frac_pos"],
                color=colour,
                lw=LINE_WIDTH,
                marker="o",
                ms=MARKER_SIZE,
                zorder=3,
            )
            present.add(model)
        _pct_axis(ax, top)
        ax.set_xlim(0, top)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_xlabel("Predicted probability")
        if split == "validate":
            ax.set_ylabel("Observed share with a 10+ minute delay")
        else:
            ax.tick_params(labelleft=False)
    handles = [
        Line2D(
            [],
            [],
            color=MODEL_COLORS[m],
            lw=LINE_WIDTH,
            marker="o",
            ms=MARKER_SIZE,
            label=LEGEND_NAMES.get(m, m),
        )
        for m in MODEL_ORDER
        if m in present
    ]
    if handles:
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(LEFT - 0.005, 0.845),
            ncol=len(handles),
            frameon=False,
            fontsize=9,
            labelcolor=TEXT,
            handlelength=2.0,
            columnspacing=2.0,
        )
    return _save(fig, out)


FEATURE_LABELS = {
    "days_since_major": "Days since a major delay",
    "is_weekend": "Weekend",
    "is_holiday": "Holiday",
    "is_day_before_holiday": "Day before a holiday",
    "is_day_after_holiday": "Day after a holiday",
    "is_rush_hour": "Rush hour",
    "is_first_service_hour": "First service hour",
    "temp_c": "Temperature",
    "precip_mm": "Precipitation amount",
    "rel_hum_pct": "Humidity",
    "pressure_kpa": "Air pressure",
    "freezing": "Below freezing",
    "wet": "Wet hour",
    "freezing_wet": "Freezing and wet",
    **{f"line_hour_rate_{n}d": f"Line-and-hour {n}-day rate" for n in (7, 30, 90)},
    **{f"line_rate_{n}d": f"Line {n}-day rate" for n in (7, 30, 90)},
}


def feature_label(feature: str) -> str:
    """Plain-English name of a model feature such as ``hour_7`` or ``line_rate_90d``."""
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    kind, _, value = feature.rpartition("_")
    if kind == "line":
        return f"Line {value}"
    if kind == "hour":
        return f"{int(value):02d}:00"
    if kind == "weekday":
        return WEEKDAYS[int(value) - 1]
    if kind == "month":
        return MONTHS[int(value) - 1]
    return feature


def plot_drivers(df: pd.DataFrame, out: Path, title: str) -> Path:
    """Two panels from ``drivers.drivers``: the weekday hour-of-day odds ratios as a line (broken
    over the closed hours), and the ten largest other effects as bars on a log-odds scale."""
    from ttcdelay.drivers import weekday_hour_effects  # drivers imports this module

    apply_style()
    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
    bottom, top = 0.19, 0.76
    fig.text(LEFT, 0.95, title, fontsize=13, fontweight="bold", color=TEXT, va="top", ha="left")
    fig.text(
        LEFT,
        0.885,
        "Odds ratios from the logistic model's weights (1.0 = no change)",
        fontsize=10,
        color=SECONDARY,
        va="top",
        ha="left",
    )

    ax = fig.add_axes((LEFT, bottom, 0.34, top - bottom))
    ax.set_title(
        "Hour of day on a weekday\n(hour + rush-hour and first-train flags)",
        fontsize=9,
        fontweight="normal",
        color=SECONDARY,
        loc="left",
    )
    ratios = weekday_hour_effects(df).set_index("hour")["odds_ratio"].reindex(range(24))
    ax.axhline(1.0, color=SECONDARY, lw=1.2, ls="--", zorder=2)
    ax.plot(
        ratios.index,
        ratios.to_numpy(),
        color=SINGLE_COLOR,
        lw=LINE_WIDTH,
        marker="o",
        ms=3,
        zorder=3,
    )
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 6), [f"{h:02d}:00" for h in range(0, 24, 6)])
    ax.set_xlabel("Hour of day (local time)")
    ax.set_ylabel("Odds vs an average hour, no flag")

    bars = fig.add_axes((0.66, bottom, 0.29, top - bottom))
    bars.set_title(
        "Largest other effects", fontsize=10, fontweight="normal", color=SECONDARY, loc="left"
    )
    other = df[df["group"] != "hour"]
    other = other.sort_values("effect_log_odds", key=np.abs, ascending=False).head(10)
    effects = other["effect_log_odds"].to_numpy(dtype=float)
    positions = range(len(other))
    bars.barh(
        positions, effects, height=0.65, color=np.where(effects > 0, SINGLE_COLOR, OTHER_COLOR)
    )
    # Stretch each side past its longest bar to leave room for the value labels.
    bars.set_xlim(1.6 * min(effects.min(), 0), 1.6 * max(effects.max(), 0))
    for y, effect, ratio in zip(positions, effects, other["odds_ratio"], strict=True):
        bars.annotate(
            f"×{ratio:.2f}",
            xy=(effect, y),
            xytext=(3 if effect >= 0 else -3, 0),
            textcoords="offset points",
            ha="left" if effect >= 0 else "right",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    bars.set_yticks(positions, [feature_label(f) for f in other["feature"]])
    bars.invert_yaxis()
    bars.tick_params(axis="y", length=0, labelsize=8)
    low, high = bars.get_xlim()
    ticks = [r for r in (0.25, 0.5, 1, 2, 4) if low <= np.log(r) <= high]
    bars.set_xticks(np.log(ticks), [f"×{r:g}" for r in ticks])
    bars.axvline(0, color=SECONDARY, lw=1)
    bars.grid(False)
    bars.set_xlabel("Odds ratio (log scale)")
    _footnote(
        fig,
        "Associations, not causes. Line, weekday and month: vs their group's average. "
        "Flags: on vs off; continuous: per standard deviation.\n"
        "The 7-, 30- and 90-day history rates share weight.",
    )
    return _save(fig, out)
