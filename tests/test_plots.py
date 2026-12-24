import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from ttcdelay import plots  # noqa: E402


def _ci(df):
    df["ci_low"] = df["rate"] * 0.8
    df["ci_high"] = df["rate"] * 1.2
    df["line_hours"] = 1000
    df["hits"] = (df["rate"] * 1000).astype(int)
    return df


def by_hour_line():
    rows = [
        {"line": ln, "hour": h, "rate": base * (0.01 if 2 <= h <= 4 else 1 + h / 24)}
        for ln, base in zip("1234", [0.06, 0.05, 0.01, 0.005], strict=True)
        for h in range(24)
    ]
    return _ci(pd.DataFrame(rows))


def weekday_hour():
    rows = [
        {"weekday": d, "hour": h, "rate": 0.01 + 0.001 * d + 0.001 * h}
        for d in range(1, 8)
        for h in range(24)
    ]
    return _ci(pd.DataFrame(rows))


def line_year():
    rows = [
        {"line": ln, "year": y, "rate": base * (1 + (y - 2014) / 10)}
        for ln, base, last in zip(
            "1234", [0.06, 0.05, 0.01, 0.005], [2026, 2026, 2023, 2026], strict=True
        )
        for y in range(2014, last + 1)
    ]
    return _ci(pd.DataFrame(rows))


def month():
    return _ci(pd.DataFrame({"month": range(1, 13), "rate": np.linspace(0.03, 0.04, 12)}))


def causes():
    order = ["security", "infrastructure", "weather", "other causes"]
    cats = pd.CategoricalDtype(order, ordered=True)
    rows = [
        {"year": y, "cause": c, "incidents": 50 * (i + 1) + y - 2014}
        for y in range(2014, 2027)
        for i, c in enumerate(order)
    ]
    df = pd.DataFrame(rows)
    df["cause"] = df["cause"].astype(cats)
    return df


def freezing_wet():
    rows = [
        {"freezing": f, "wet": w, "rate": r, "line_hours": n}
        for f, w, r, n in [
            ("below 0 °C", "wet", 0.0425, 6500),
            ("below 0 °C", "dry", 0.0347, 68000),
            ("0 °C or above", "wet", 0.0355, 28000),
            ("0 °C or above", "dry", 0.0321, 315000),
        ]
    ]
    df = pd.DataFrame(rows)
    df["ci_low"] = df["rate"] - 0.003
    df["ci_high"] = df["rate"] + 0.003
    df["freezing"] = pd.Categorical(df["freezing"], ["below 0 °C", "0 °C or above"], ordered=True)
    df["wet"] = pd.Categorical(df["wet"], ["wet", "dry"], ordered=True)  # wet first on purpose
    return df.sort_values(["freezing", "wet"]).reset_index(drop=True)


CASES = [
    (plots.plot_rate_by_hour_and_line, (by_hour_line(),), {}),
    (plots.plot_weekday_hour_heatmap, (weekday_hour(),), {"subtitle": "Lines 1–2"}),
    (plots.plot_rate_by_year_and_line, (line_year(),), {"partial_year": 2026}),
    (plots.plot_rate_by_month, (month(),), {"subtitle": "Lines 1–2"}),
    (plots.plot_causes_by_year, (causes(),), {"partial_year": 2026}),
    (plots.plot_rate_by_freezing_and_wet, (freezing_wet(),), {}),
]
IDS = [c[0].__name__ for c in CASES]


@pytest.mark.parametrize("fn,args,kw", CASES, ids=IDS)
def test_plot_writes_png_of_expected_size(tmp_path, fn, args, kw):
    out = tmp_path / "x.png"
    assert fn(*args, out=out, title="T", **kw) == out
    with Image.open(out) as im:
        assert im.size == (1600, 900)


@pytest.mark.parametrize("fn,args,kw", CASES, ids=IDS)
def test_plots_close_figures(tmp_path, fn, args, kw):
    fn(*args, out=tmp_path / "x.png", title="T", **kw)
    assert plt.get_fignums() == []


def test_line_colors_fixed_per_line():
    assert plots.LINE_COLORS == {
        "1": "#257de0",
        "2": "#f47230",
        "3": "#00b894",
        "4": "#f2a600",
    }
    assert set(plots.LINE_NAMES) == set(plots.LINE_COLORS)


def test_both_line_charts_use_the_same_line_colours(tmp_path, monkeypatch):
    used: list[str] = []
    real = plots.LINE_COLORS

    class Spy(dict):
        def __getitem__(self, k):
            used.append(k)
            return super().__getitem__(k)

    monkeypatch.setattr(plots, "LINE_COLORS", Spy(real))
    plots.plot_rate_by_hour_and_line(by_hour_line(), tmp_path / "a.png", "T")
    n_hour = len(set(used))
    used.clear()
    plots.plot_rate_by_year_and_line(line_year(), tmp_path / "b.png", "T", 2026)
    assert n_hour == 4 and len(set(used)) == 4


def test_freezing_wet_bars_draw_dry_before_wet(tmp_path, monkeypatch):
    captured = {}
    orig = plt.Figure.savefig

    def spy(self, *a, **k):
        captured["labels"] = [t.get_text() for t in self.axes[0].texts]
        captured["patches"] = [p.get_facecolor() for p in self.axes[0].patches]
        return orig(self, *a, **k)

    monkeypatch.setattr(plt.Figure, "savefig", spy)
    plots.plot_rate_by_freezing_and_wet(freezing_wet(), tmp_path / "f.png", "T")
    # first bar in each group is dry (grey), second is wet (blue)
    from matplotlib.colors import to_rgba

    cols = captured["patches"]
    assert cols[0] == to_rgba(plots.DRY_COLOR) and cols[1] == to_rgba(plots.WET_COLOR)
    assert any(t.startswith("n=") for t in captured["labels"])


def test_causes_chart_rejects_more_causes_than_colours(tmp_path):
    names = ["a", "b", "c", "d", "other causes"]
    df = pd.DataFrame(
        [{"year": y, "cause": c, "incidents": 10} for y in (2024, 2025) for c in names]
    )
    df["cause"] = pd.Categorical(df["cause"], names, ordered=True)
    with pytest.raises(ValueError, match="cause colours"):
        plots.plot_causes_by_year(df, tmp_path / "x.png", "T", None)
    assert plt.get_fignums() == []


def test_causes_chart_ranks_close_partial_year_rings(tmp_path, monkeypatch):
    names = ["a", "b", "c", "other causes"]
    last = {"a": 100, "b": 295, "c": 50, "other causes": 290}
    df = pd.DataFrame(
        [
            {"year": y, "cause": c, "incidents": last[c] if y == 2026 else 10}
            for y in (2025, 2026)
            for c in names
        ]
    )
    df["cause"] = pd.Categorical(df["cause"], names, ordered=True)
    ranks = {}
    monkeypatch.setattr(
        plots, "_partial_marker", lambda ax, x, y, colour, rank=0: ranks.update({y: rank})
    )
    plots.plot_causes_by_year(df, tmp_path / "x.png", "T", 2026)
    assert ranks[295] == 0 and ranks[290] == 1  # near-coincident rings are told apart


def _fig_texts(monkeypatch):
    seen = {}
    orig = plt.Figure.savefig

    def spy(self, *a, **k):
        seen["fig"] = [t.get_text() for t in self.texts]
        seen["ax"] = [t.get_text() for t in self.axes[0].texts]
        seen["clim"] = [im.get_clim() for im in self.axes[0].images]
        return orig(self, *a, **k)

    monkeypatch.setattr(plt.Figure, "savefig", spy)
    return seen


def test_heatmap_caps_colour_scale_and_marks_capped_cells(tmp_path, monkeypatch):
    df = weekday_hour()
    df.loc[(df["weekday"] == 7) & (df["hour"] == 8), "rate"] = 0.2
    seen = _fig_texts(monkeypatch)
    plots.plot_weekday_hour_heatmap(df, tmp_path / "h.png", "T", "S", vmax=0.05)
    assert seen["clim"][0][1] == 0.05
    assert seen["ax"].count("▲") == 1
    note = next(t for t in seen["fig"] if "capped" in t)
    assert "Sun 08:00" in note and "20.0%" in note


def test_heatmap_without_cap_has_no_markers_or_note(tmp_path, monkeypatch):
    seen = _fig_texts(monkeypatch)
    plots.plot_weekday_hour_heatmap(weekday_hour(), tmp_path / "h.png", "T", "S")
    assert "▲" not in seen["ax"] and not any("capped" in t for t in seen["fig"])


@pytest.mark.parametrize(
    "fn,df",
    [(plots.plot_rate_by_year_and_line, line_year()), (plots.plot_causes_by_year, causes())],
)
def test_partial_note_is_a_parameter(tmp_path, monkeypatch, fn, df):
    seen = _fig_texts(monkeypatch)
    fn(df, tmp_path / "a.png", "T", partial_year=2026, partial_note="2026: Jan–Oct only")
    assert "2026: Jan–Oct only" in seen["fig"]
    fn(df, tmp_path / "b.png", "T", partial_year=2026)
    assert not any("only" in t for t in seen["fig"])


def test_cause_labels_capitalise_first_letter_only(tmp_path, monkeypatch):
    seen = _fig_texts(monkeypatch)
    plots.plot_causes_by_year(causes(), tmp_path / "c.png", "T", None)
    assert "Other causes" in seen["ax"] and "Other Causes" not in seen["ax"]


def _reliability(scale: float, n: int = 10) -> pd.DataFrame:
    mean_pred = np.linspace(0.02, 0.15, n)
    return pd.DataFrame(
        {
            "bin": range(n),
            "n": 1000,
            "mean_pred": mean_pred,
            "frac_pos": mean_pred * scale,
        }
    )


def calibration_tables(models=("baseline", "lightgbm")):
    return {
        split: {m: _reliability(s + 0.1 * i) for i, m in enumerate(models)}
        for split, s in (("validate", 1.4), ("test", 1.2))
    }


def test_plot_calibration_writes_png(tmp_path):
    out = tmp_path / "cal.png"
    assert plots.plot_calibration(calibration_tables(), out, "T") == out
    with Image.open(out) as im:
        assert im.size == (1600, 900)
    assert plt.get_fignums() == []


def test_calibration_panels_titles_and_shared_axes(tmp_path, monkeypatch):
    seen = {}
    orig = plt.Figure.savefig

    def spy(self, *a, **k):
        seen["titles"] = [ax.get_title("left") for ax in self.axes]
        seen["lims"] = [(ax.get_xlim(), ax.get_ylim()) for ax in self.axes]
        seen["fig"] = [t.get_text() for t in self.texts]
        seen["labels"] = [[t.get_text() for t in ax.texts] for ax in self.axes]
        seen["legends"] = [[t.get_text() for t in lg.get_texts()] for lg in self.legends]
        seen["axlegends"] = [ax.get_legend() for ax in self.axes]
        return orig(self, *a, **k)

    monkeypatch.setattr(plt.Figure, "savefig", spy)
    plots.plot_calibration(calibration_tables(), tmp_path / "c.png", "T")
    assert seen["titles"] == ["Validate 2024", "Test 2025–26"]
    assert "Reliability by decile, validate 2024 vs test 2025–26" in seen["fig"]
    (x0, y0), (x1, y1) = seen["lims"]
    assert x0 == y0 == x1 == y1 and x0[0] == 0 and y0[0] == 0
    assert x0[1] == pytest.approx(0.15 * 1.5 * 1.1)  # largest frac_pos across tables
    assert seen["legends"] == [["baseline", "lightgbm"]]
    assert seen["axlegends"] == [None, None]
    for texts in seen["labels"]:
        assert "baseline" not in texts and "lightgbm" not in texts
    assert sum(t.startswith("perfectly calibrated") for ts in seen["labels"] for t in ts) == 1


def test_calibration_colours_follow_model_slot_and_unknown_raises(tmp_path):
    assert plots.MODEL_COLORS == {
        "baseline": "#257de0",
        "logistic": "#f47230",
        "lightgbm": "#00b894",
        "lightgbm_recent": "#f2a600",
    }
    with pytest.raises(ValueError, match="mystery"):
        plots.plot_calibration(calibration_tables(("mystery",)), tmp_path / "x.png", "T")
    assert plt.get_fignums() == []


def test_calibration_skips_empty_tables(tmp_path):
    tables = calibration_tables(("baseline", "logistic"))
    tables["test"]["logistic"] = tables["test"]["logistic"].iloc[0:0]
    plots.plot_calibration(tables, tmp_path / "c.png", "T")


def test_calibration_legend_follows_model_order_and_present_models(tmp_path, monkeypatch):
    seen = {}
    orig = plt.Figure.savefig

    def spy(self, *a, **k):
        seen["legends"] = [[t.get_text() for t in lg.get_texts()] for lg in self.legends]
        return orig(self, *a, **k)

    monkeypatch.setattr(plt.Figure, "savefig", spy)
    tables = calibration_tables(("lightgbm_recent", "baseline", "logistic"))
    tables["validate"]["logistic"] = tables["validate"]["logistic"].iloc[0:0]
    plots.plot_calibration(tables, tmp_path / "c.png", "T")
    assert seen["legends"] == [["baseline", "logistic", "lightgbm (recency)"]]


def driver_table():
    rows = [("hour", f"hour_{h}", (h - 12) / 40) for h in range(24) if h not in (2, 3, 4)]
    rows += [("line", "line_1", 0.6), ("line", "line_4", -1.2), ("month", "month_12", 0.15)]
    rows += [("weekday", "weekday_7", -0.03), ("recent history", "line_rate_90d", 0.33)]
    rows += [("weather", f"w{i}", 0.01 * i) for i in range(1, 9)]
    rows += [("calendar flags", "is_first_service_hour", 0.5)]
    df = pd.DataFrame(rows, columns=["group", "feature", "effect_log_odds"])
    df["odds_ratio"] = np.exp(df["effect_log_odds"])
    return df


def test_plot_drivers_writes_png(tmp_path):
    out = tmp_path / "drivers.png"
    assert plots.plot_drivers(driver_table(), out, "T") == out
    with Image.open(out) as im:
        assert im.size == (1600, 900)
    assert plt.get_fignums() == []


def test_drivers_chart_panels(tmp_path, monkeypatch):
    seen = {}
    orig = plt.Figure.savefig

    def spy(self, *a, **k):
        hours, bars = self.axes
        seen["hour_y"] = hours.lines[-1].get_ydata()
        seen["labels"] = [t.get_text() for t in bars.get_yticklabels()]
        seen["values"] = [t.get_text() for t in bars.texts]
        return orig(self, *a, **k)

    monkeypatch.setattr(plt.Figure, "savefig", spy)
    plots.plot_drivers(driver_table(), tmp_path / "d.png", "T")
    assert len(seen["hour_y"]) == 24 and np.isnan(seen["hour_y"][2:5]).all()  # closed hours gap
    assert seen["hour_y"][5] == pytest.approx(np.exp((5 - 12) / 40 + 0.5))  # plus the flag
    assert len(seen["labels"]) == 10 and seen["labels"][0] == "Line 4"  # largest first
    assert "First service hour" in seen["labels"]
    assert not any(":00" in label for label in seen["labels"])
    assert seen["values"][0] == "×0.30"
