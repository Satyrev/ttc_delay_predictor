"""The Streamlit page (``web/app.py``), run headless with ``AppTest``.

``client.make_client`` is replaced, either by the real app over the sample snapshot or by a stub.
"""

import ast
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import client as web_client
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "web" / "app.py")
METRIC = "Chance of a 10+ minute delay"
WAKING = "The model server didn't wake in time. Try again in a moment."
NOT_CONFIGURED = "This page isn't configured yet: set TTC_API_URL in the app's secrets."
DARKER = "The darker bar is the hour you picked."
RATE_LIMITED = "Lots of requests right now — please wait a minute and try again."
LIMITS = "The model says when risk is higher, not when a delay will happen."
DAY = date(2027, 1, 5)


def health(**changes) -> web_client.Health:
    values = {
        "model": "logistic",
        "data_end": date(2026, 11, 30),
        "servable_from": date(2026, 12, 1),
        "servable_until": date(2027, 2, 13),
        "days_left": 52,
        "expired": False,
        "threshold": 0.12,
    }
    return web_client.Health(**values | changes)


def profile(line="1", day=DAY, **at_17) -> web_client.DayProfile:
    """Every hour "ok" at 5%, except closed 2-5, a peak at 08:00 and ``at_17`` for 17:00."""
    hours = []
    for hour in range(24):
        if 2 <= hour <= 5:
            hours.append(web_client.HourRisk(hour, "closed", None, False))
        else:
            probability = 0.3 if hour == 8 else 0.05
            hours.append(web_client.HourRisk(hour, "ok", probability, hour == 8))
    if at_17:
        hours[17] = web_client.HourRisk(17, **at_17)
    return web_client.DayProfile(line, day, 0.12, hours)


class Stub:
    """Records calls; ``health_reply`` and ``day_reply`` are returned, or raised."""

    base_url = "http://stub.test"

    def __init__(self, health_reply=None, day_reply=None, configured=True):
        self.health_reply = health_reply or health()
        self.day_reply = day_reply or profile()
        self.configured = configured
        self.calls = []
        self.health_timeouts = []

    def health(self, timeout=None):
        self.calls.append("health")
        self.health_timeouts.append(timeout)
        return self._answer(self.health_reply)

    def day(self, line, day, weather=None):
        self.calls.append(("day", line, day, weather))
        return self._answer(self.day_reply)

    @staticmethod
    def _answer(reply):
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture(autouse=True)
def _clear_streamlit_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture
def use(monkeypatch):
    """Makes the page talk to the given client; returns the page after its first run."""

    def run(api) -> AppTest:
        monkeypatch.setattr(web_client, "make_client", lambda: api)
        return checked(AppTest.from_file(APP, default_timeout=60).run())

    return run


def checked(at: AppTest) -> AppTest:
    assert not at.exception, [e.message for e in at.exception]
    return at


def submit(at: AppTest, day: date | None = None, hour: int = 17) -> AppTest:
    if day is not None:
        at.date_input(key="date").set_value(day)
    at.selectbox(key="hour").set_value(hour)
    at.button(key="submit").click()
    return checked(at.run())


def charts(at: AppTest) -> list[dict]:
    return [json.loads(c.proto.spec) for c in at.get("vega_lite_chart")]


def texts(elements) -> list[str]:
    return [e.value for e in elements]


def weekday_in_window(api) -> date:
    day = api.health().servable_until - timedelta(days=3)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def test_app_renders_prediction_and_chart(use, sample_api):
    day = weekday_in_window(sample_api)
    at = use(sample_api)
    assert at.title[0].value == "TTC subway delay risk"
    assert not at.metric and not charts(at)

    at.selectbox(key="line").set_value("1")
    submit(at, day)

    expected = sample_api.day("1", day)
    probability = expected.hours[17].probability
    (metric,) = at.metric
    assert metric.label == METRIC
    assert metric.value == f"{probability:.0%}"
    flagged = [e for e in at.error]
    assert bool(flagged) == expected.hours[17].alert
    assert any(f"(threshold {expected.threshold:.1%})" in t for t in texts(at.caption))
    peak = max((h for h in expected.hours if h.status == "ok"), key=lambda h: h.probability)
    (chart,) = charts(at)
    assert chart["title"] == f"Risk peaks at {peak.hour:02d}:00 on this day"
    assert "Risk through the day" in texts(at.subheader)


def test_app_result_copy_and_alert(use):
    at = submit(use(Stub(day_reply=profile(status="ok", probability=0.2, alert=True))), DAY)
    assert at.metric[0].value == "20%"
    assert len(at.error) == 1
    captions = texts(at.caption)
    assert "20% means roughly 1 in 5 hours like this has a delay of 10 minutes or more." in captions
    assert "Warnings flag the riskiest 10% of hours (threshold 12.0%)." in captions


def test_app_tiny_probability_has_no_one_in_n_caption(use):
    at = submit(use(Stub(day_reply=profile(status="ok", probability=0.004, alert=False))), DAY)
    assert at.metric[0].value == "0%"
    assert not at.error
    assert not any("means roughly" in t for t in texts(at.caption))


def test_app_chart_has_a_bar_per_ok_hour_and_the_threshold(use):
    at = submit(use(Stub()), DAY)
    (chart,) = charts(at)
    bars, rule, label = chart["layer"]
    assert bars["mark"]["type"] == "bar"
    assert bars["encoding"]["x"]["scale"]["domain"] == list(range(24))
    assert bars["encoding"]["y"]["scale"]["zero"] is True
    assert rule["mark"]["type"] == "rule" and rule["mark"]["strokeDash"]
    assert label["mark"]["type"] == "text"
    assert "warning threshold" in json.dumps(label)
    # A "datum" on the ordinal x axis draws a second, stray axis across the top.
    assert label["encoding"]["x"] == {"field": "hour", "type": "ordinal"}
    assert chart["title"] == "Risk peaks at 08:00 on this day"
    # Streamlit's front end adds to padding["bottom"], so a number crashes it in the browser.
    assert isinstance(chart["padding"], dict)


def test_app_closed_hour_message(use, sample_api):
    day = weekday_in_window(sample_api)
    at = submit(use(sample_api), day, hour=3)
    assert "The subway is closed at this hour." in texts(at.info)
    assert not at.metric
    assert len(charts(at)) == 1


def test_app_unavailable_hour_shows_reason(use):
    reply = profile(status="unavailable", probability=None, alert=False, reason="no history")
    at = submit(use(Stub(day_reply=reply)), DAY)
    assert "no history" in texts(at.warning)
    assert not at.metric


def test_app_shows_refusal_message(use):
    at = submit(use(Stub(day_reply=web_client.Refused("date outside the window"))), DAY)
    assert "date outside the window" in texts(at.warning)
    assert not at.metric and not charts(at)


def test_app_date_bounds_follow_health(use):
    window = health(servable_from=date(2030, 3, 1), servable_until=date(2030, 4, 2))
    at = use(Stub(health_reply=window))
    picker = at.date_input(key="date")
    assert (picker.min, picker.max) == (date(2030, 3, 1), date(2030, 4, 2))
    assert picker.value == date(2030, 3, 1)  # today is before the window
    assert any("predictions available until 2030-04-02 (52 days left)" in t for t in texts(at.info))


@pytest.mark.parametrize(
    ("now", "day", "hour"),
    [
        (datetime(2027, 1, 5, 16, 30), date(2027, 1, 5), 17),
        (datetime(2027, 1, 5, 23, 10), date(2027, 1, 6), 0),
        (datetime(2027, 3, 1, 9), date(2027, 2, 13), 10),
    ],
)
def test_app_defaults_to_the_next_hour_in_toronto(use, monkeypatch, now, day, hour):
    monkeypatch.setattr(web_client, "toronto_now", lambda: now)
    at = use(Stub())
    assert at.date_input(key="date").value == day
    assert at.selectbox(key="hour").value == hour


def test_app_weather_is_typical_unless_toggled_off(use):
    api = Stub()
    at = use(api)
    assert at.toggle(key="typical").value is True and not at.slider
    submit(at, DAY)
    assert api.calls[-1] == ("day", "1", DAY, None)

    at.toggle(key="typical").set_value(False)
    checked(at.run())
    ranges = {s.key: (s.min, s.max, s.value) for s in at.slider}
    assert ranges == {
        "temp_c": (-30, 40, 0),
        "precip_mm": (0.0, 20.0, 0.0),
        "rel_hum_pct": (0, 100, 70),
        "pressure_kpa": (95.0, 105.0, 101.3),
    }
    at.slider(key="temp_c").set_value(-10)
    submit(at)
    weather = {"temp_c": -10, "precip_mm": 0.0, "rel_hum_pct": 70, "pressure_kpa": 101.3}
    assert api.calls[-1] == ("day", "1", DAY, weather)


def test_app_shows_waking_message_on_timeout(use):
    api = Stub(health_reply=web_client.Waking("timed out"))
    at = use(api)
    assert WAKING in texts(at.warning)
    assert [b.label for b in at.button] == ["Try again"]
    assert not at.selectbox

    api.health_reply = health()
    at.button(key="retry").click()
    checked(at.run())
    assert at.button(key="submit").label == "Check delay risk"


def test_app_shows_rate_limited_message(use):
    api = Stub(day_reply=web_client.RateLimited(30))
    at = submit(use(api), DAY)
    assert RATE_LIMITED in texts(at.warning)
    assert at.button(key="retry").label == "Try again"

    api.day_reply = profile()
    at.button(key="retry").click()
    checked(at.run())
    assert at.metric and not at.warning  # the submitted request is repeated


@pytest.mark.parametrize("where", ["health_reply", "day_reply"])
def test_app_api_error_has_no_traceback(use, where):
    api = Stub(**{where: web_client.ApiError("secret internal detail")})
    at = use(api)
    if where == "day_reply":
        submit(at, DAY)
    assert len(at.warning) == 1 and "secret" not in at.warning[0].value
    assert at.button(key="retry").label == "Try again"


def test_app_shows_expired_banner(use):
    expired = health(servable_until=date(2026, 12, 2), days_left=-21, expired=True)
    at = use(Stub(health_reply=expired))
    assert any("2026-12-02" in t for t in texts(at.warning))
    assert at.button(key="submit").disabled
    assert not any("days left" in t for t in texts(at.info))


def test_app_wakes_api_before_form(use):
    api = Stub()
    at = use(api)
    assert api.calls == ["health"]
    submit(at, DAY)
    assert [c if c == "health" else c[0] for c in api.calls] == ["health", "day"]


def test_app_footer_links_and_limits(use):
    at = use(Stub())
    footer = "\n".join(texts(at.markdown) + texts(at.caption))
    assert "https://github.com/Satyrev/ttc_delay_predictor" in footer
    assert "http://stub.test/docs" in footer
    assert LIMITS in footer


def test_app_first_health_call_has_a_longer_wake_budget(use):
    api = Stub()
    use(api)
    assert api.health_timeouts == [150.0]


def test_app_waking_spinner_copy():
    tree = ast.parse(Path(APP).read_text(encoding="utf-8"))
    (value,) = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "WAKING_SPINNER"
    ]
    assert ast.literal_eval(value) == (
        "Waking up the model server — free hosting sleeps when idle; "
        "the first visit can take up to 2 minutes."
    )


def test_app_unconfigured_url_says_so_instead_of_waking(use):
    at = use(Stub(health_reply=web_client.Waking("refused"), configured=False))
    assert texts(at.warning) == [NOT_CONFIGURED]
    assert at.button(key="retry").label == "Try again"


def test_app_configured_url_still_says_waking(use):
    at = use(Stub(health_reply=web_client.Waking("refused"), configured=True))
    assert texts(at.warning) == [WAKING]


def test_app_unconfigured_url_other_errors_keep_their_message(use):
    at = use(Stub(health_reply=web_client.RateLimited(30), configured=False))
    assert texts(at.warning) == [RATE_LIMITED]


def test_app_day_with_no_ok_hours_has_no_chart_and_shows_reason(use):
    hours = [
        web_client.HourRisk(h, "unavailable", None, False, "no history yet") for h in range(24)
    ]
    at = submit(use(Stub(day_reply=web_client.DayProfile("1", DAY, 0.12, hours))), DAY)
    assert "no history yet" in texts(at.warning)
    assert not charts(at) and not at.metric
    assert not any(DARKER in t for t in texts(at.caption))


def test_app_darker_bar_caption_only_when_the_hour_is_ok(use):
    at = submit(use(Stub()), DAY, hour=17)
    assert any(DARKER in t for t in texts(at.caption))
    at = submit(use(Stub()), DAY, hour=3)  # closed; the chart still shows other hours
    assert len(charts(at)) == 1
    assert not any(DARKER in t for t in texts(at.caption))
    assert any("Gaps are hours" in t for t in texts(at.caption))


def test_app_logs_api_errors(use, caplog):
    caplog.set_level(logging.WARNING)
    use(Stub(health_reply=web_client.ApiError("the API answered HTTP 500")))
    assert "API call failed: ApiError('the API answered HTTP 500')" in caplog.messages
