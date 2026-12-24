"""The public page: pick a subway line and a time, see the risk of a 10+ minute delay.

Run with ``streamlit run web/app.py``. It only talks to the API (see ``client``) and never
imports ``ttcdelay``. The API's free host sleeps when idle, so the page calls ``/health`` before
drawing the form, and every failure becomes a message with a "Try again" button.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import altair as alt
import client
import streamlit as st

LINES = {"1": "1 Yonge–University", "2": "2 Bloor–Danforth", "4": "4 Sheppard"}
REPO_URL = "https://github.com/Satyrev/ttc_delay_predictor"
CACHE_SECONDS = 600
WAKE_TIMEOUT = 150.0  # the page's first call may wait for both free hosts to wake

WAKING_SPINNER = (
    "Waking up the model server — free hosting sleeps when idle; "
    "the first visit can take up to 2 minutes."
)
WAKING_MESSAGE = "The model server didn't wake in time. Try again in a moment."
NOT_CONFIGURED_MESSAGE = "This page isn't configured yet: set TTC_API_URL in the app's secrets."
RATE_LIMITED_MESSAGE = "Lots of requests right now — please wait a minute and try again."
ERROR_MESSAGE = "Something went wrong while asking the model server. Try again in a moment."
CLOSED_MESSAGE = "The subway is closed at this hour."
LIMITS = "The model says when risk is higher, not when a delay will happen."

# The project's chart colours (src/ttcdelay/plots.py, which this page cannot import).
BLUE = "#257de0"
DARK_BLUE = "#0e3d7e"
SECONDARY = "#666666"
GRID = "#e5e5e5"
TEXT = "#191919"
SURFACE = "#ffffff"


@st.cache_resource(show_spinner=False)
def get_client() -> client.ApiClient:
    return client.make_client()


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def get_health() -> client.Health:
    """The page's first call: it wakes a sleeping API, so it gets the longer budget."""
    return get_client().health(timeout=WAKE_TIMEOUT)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def get_day(line: str, day: str, weather: tuple[tuple[str, float], ...] | None):
    """One ``/predict/day`` call; the arguments are hashable so the result can be cached."""
    return get_client().day(line, date.fromisoformat(day), dict(weather) if weather else None)


def show_failure(exc: Exception) -> None:
    """A plain message for a failed API call, never the exception itself (that goes to the log).

    A missing ``TTC_API_URL`` secret is detected from the client rather than the host: if the
    URL is only ``make_client``'s local fallback and the API cannot be reached, the page says it
    is not configured instead of "didn't wake". This holds on Streamlit Community Cloud and
    locally alike, without guessing from the host's environment variables.
    """
    logging.getLogger(__name__).warning("API call failed: %r", exc)
    if isinstance(exc, client.Waking) and not getattr(get_client(), "configured", True):
        message = NOT_CONFIGURED_MESSAGE
    elif isinstance(exc, client.Waking):
        message = WAKING_MESSAGE
    elif isinstance(exc, client.RateLimited):
        message = RATE_LIMITED_MESSAGE
    else:
        message = ERROR_MESSAGE
    st.warning(message)
    # A click reruns the script; the callback drops the cached health first.
    st.button("Try again", key="retry", on_click=get_health.clear)


def inputs(health: client.Health) -> dict | None:
    """Draws the inputs and returns the last submitted request, if any."""
    first, last = health.servable_from, health.servable_until
    upcoming = client.toronto_now() + timedelta(hours=1)
    # Set through session_state so the defaults stay put while the clock moves on, and clamp
    # on every run because a data refresh moves the window.
    chosen = st.session_state.get("date", upcoming.date())
    st.session_state["date"] = min(max(chosen, first), last)
    st.session_state.setdefault("hour", upcoming.hour)
    off = health.expired

    line = st.selectbox("Line", list(LINES), format_func=LINES.get, key="line", disabled=off)
    left, right = st.columns(2)
    day = left.date_input("Date", min_value=first, max_value=last, key="date", disabled=off)
    hour = right.selectbox(
        "Hour (Toronto time)",
        range(24),
        format_func=lambda h: f"{h:02d}:00",
        key="hour",
        disabled=off,
    )
    weather = None
    if not st.toggle("Use typical weather", value=True, key="typical", disabled=off):
        weather = (
            ("temp_c", st.slider("Temperature (°C)", -30, 40, 0, key="temp_c", disabled=off)),
            (
                "precip_mm",
                st.slider("Precipitation (mm)", 0.0, 20.0, 0.0, 0.5, key="precip_mm", disabled=off),
            ),
            (
                "rel_hum_pct",
                st.slider("Humidity (%)", 0, 100, 70, key="rel_hum_pct", disabled=off),
            ),
            (
                "pressure_kpa",
                st.slider(
                    "Pressure (kPa)", 95.0, 105.0, 101.3, 0.1, key="pressure_kpa", disabled=off
                ),
            ),
        )
    if st.button("Check delay risk", type="primary", key="submit", disabled=off):
        st.session_state["request"] = {
            "line": line,
            "day": day,
            "hour": hour,
            "weather": weather,
        }
    return None if off else st.session_state.get("request")


def chart(profile: client.DayProfile, hour: int) -> alt.LayerChart | None:
    """One bar per scored hour (other hours stay gaps), the chosen one dark, and the threshold."""
    rows = [
        {
            "hour": h.hour,
            "time": f"{h.hour:02d}:00",
            "probability": h.probability,
            "selected": h.hour == hour,
        }
        for h in profile.hours
        if h.status == "ok"
    ]
    if not rows:
        return None
    peak = max(rows, key=lambda row: row["probability"])

    x = alt.X(
        "hour:O",
        title="Hour",
        scale=alt.Scale(domain=list(range(24))),
        axis=alt.Axis(labelAngle=0, labelOverlap=True),
    )
    bars = (
        alt.Chart(alt.Data(values=rows))
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=x,
            y=alt.Y(
                "probability:Q",
                title="Chance of a 10+ minute delay",
                scale=alt.Scale(zero=True),
                axis=alt.Axis(format="~%"),
            ),
            color=alt.condition("datum.selected", alt.value(DARK_BLUE), alt.value(BLUE)),
            opacity=alt.condition("datum.selected", alt.value(1.0), alt.value(0.55)),
            tooltip=[
                alt.Tooltip("time:N", title="Hour"),
                alt.Tooltip("probability:Q", title="Chance", format=".1%"),
            ],
        )
    )
    threshold = alt.Chart(alt.Data(values=[{"threshold": profile.threshold, "hour": 2}]))
    rule = threshold.mark_rule(color=SECONDARY, strokeDash=[5, 4]).encode(y="threshold:Q")
    # The label starts at 02:00, in the gap the overnight closure leaves.
    label = threshold.mark_text(align="left", baseline="bottom", dy=-4, color=SECONDARY).encode(
        x="hour:O", y="threshold:Q", text=alt.value("warning threshold")
    )
    return (
        alt.layer(bars, rule, label)
        .properties(
            title=f"Risk peaks at {peak['time']} on this day",
            height=320,
            background=SURFACE,
            padding={"left": 12, "top": 12, "right": 12, "bottom": 12},
        )
        .configure_axis(
            gridColor=GRID,
            domainColor=SECONDARY,
            tickColor=SECONDARY,
            labelColor=SECONDARY,
            titleColor=SECONDARY,
        )
        .configure_axisX(grid=False)
        .configure_title(color=TEXT, anchor="start")
        .configure_view(stroke=None)
    )


def show_result(request: dict) -> None:
    line, day, hour = request["line"], request["day"], request["hour"]
    try:
        with st.spinner("Checking the day — a sleeping server can take up to a minute."):
            profile = get_day(line, day.isoformat(), request["weather"])
    except client.Refused as exc:
        st.warning(exc.message)
        return
    except (client.Waking, client.RateLimited, client.ApiError) as exc:
        show_failure(exc)
        return

    st.subheader(f"Line {LINES[line]} · {day:%a %d %b %Y} · {hour:02d}:00")
    entry = next((h for h in profile.hours if h.hour == hour), None)
    if entry is not None and entry.status == "closed":
        st.info(CLOSED_MESSAGE)
    elif entry is None or entry.status != "ok":
        st.warning((entry and entry.reason) or "No prediction is available for this hour.")
    else:
        p = entry.probability
        st.metric("Chance of a 10+ minute delay", f"{p:.0%}")
        if entry.alert:
            st.error("Delay warning: this is one of the riskier hours.")
        if p >= 0.01:
            st.caption(
                f"{p:.0%} means roughly 1 in {round(1 / p)} hours like this has a delay of "
                "10 minutes or more."
            )
        st.caption(f"Warnings flag the riskiest 10% of hours (threshold {profile.threshold:.1%}).")

    figure = chart(profile, hour)
    if figure is not None:
        st.subheader("Risk through the day")
        # theme=None keeps the chart's own light surface, readable in a dark-mode browser too.
        st.altair_chart(figure, width="stretch", theme=None)
        gaps = "Gaps are hours when the subway is closed or no prediction is available."
        picked_has_bar = entry is not None and entry.status == "ok"
        st.caption(f"The darker bar is the hour you picked. {gaps}" if picked_has_bar else gaps)


def show_page() -> None:
    try:
        with st.spinner(WAKING_SPINNER):
            health = get_health()
    except (client.Waking, client.RateLimited, client.ApiError, client.Refused) as exc:
        show_failure(exc)
        return

    if health.expired:
        st.warning(
            "The model's data has run out: predictions were only available until "
            f"{health.servable_until}. The page needs a data update before it can predict again."
        )
    else:
        st.info(
            f"Model data through {health.data_end}; predictions available until "
            f"{health.servable_until} ({health.days_left} days left)."
        )
    request = inputs(health)
    if request is not None:
        show_result(request)


def show_footer() -> None:
    st.divider()
    st.markdown(f"[GitHub repository]({REPO_URL}) · [API docs]({get_client().base_url}/docs)")
    st.caption(LIMITS)


st.set_page_config(page_title="TTC subway delay risk", page_icon="🚇")
st.title("TTC subway delay risk")
st.write("Pick a subway line and a time to see the chance of a delay of 10 minutes or more.")
show_page()
show_footer()
