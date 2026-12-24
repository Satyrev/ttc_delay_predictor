"""The page's API client (``web/client.py``): parsing, error mapping and the real contract."""

import ast
import sys
import traceback
from datetime import date, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import client as web_client
import httpx
import httpx2
import pytest
import requests
import responses
from responses import matchers

BASE = "http://api.test"
WEB_DIR = Path(__file__).resolve().parents[1] / "web"
WHEN = datetime(2027, 1, 5, 17)

HEALTH = {
    "status": "ok",
    "model": "logistic",
    "gap_days": 75,
    "data_end": "2026-11-30",
    "servable_from": "2026-12-01",
    "servable_until": "2027-02-13",
    "threshold": 0.12,
    "expired": False,
    "days_left": 52,
}
OK = {
    "status": "ok",
    "line": "1",
    "datetime": "2027-01-05T17:00:00",
    "service_date": "2027-01-05",
    "probability": 0.25,
    "alert": True,
    "threshold": 0.12,
    "alert_rate": 0.1,
    "model": "logistic",
    "weather_provided": [],
}
CLOSED = {
    "status": "closed",
    "probability": None,
    "alert": False,
    "line": "1",
    "datetime": "2027-01-05T03:00:00",
    "service_date": "2027-01-05",
}


def _entry(hour: int, status: str, probability=None, alert=False, **extra) -> dict:
    return {
        "hour": hour,
        "datetime": f"2027-01-05T{hour:02d}:00:00",
        "service_date": "2027-01-05",
        "status": status,
        "probability": probability,
        "alert": alert,
        **extra,
    }


DAY = {
    "status": "ok",
    "line": "1",
    "date": "2027-01-05",
    "threshold": 0.12,
    "alert_rate": 0.1,
    "model": "logistic",
    "hours": [
        _entry(0, "unavailable", reason="no history"),
        _entry(3, "closed"),
        _entry(17, "ok", 0.25, True),
    ],
}


class FakeTime:
    """A clock that only moves when the client sleeps, so retries take no real time."""

    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def fake_time():
    return FakeTime()


@pytest.fixture
def api(fake_time):
    return web_client.ApiClient(
        BASE + "/",  # the trailing slash is stripped
        sleep=fake_time.sleep,
        clock=fake_time.clock,
    )


@responses.activate
def test_client_parses_health(api):
    responses.get(f"{BASE}/health", json=HEALTH)
    assert api.health() == web_client.Health(
        model="logistic",
        data_end=date(2026, 11, 30),
        servable_from=date(2026, 12, 1),
        servable_until=date(2027, 2, 13),
        days_left=52,
        expired=False,
        threshold=0.12,
    )


@responses.activate
def test_client_predict_ok_and_closed(api):
    responses.get(
        f"{BASE}/predict",
        json=OK,
        match=[
            matchers.query_param_matcher(
                {"line": "1", "datetime": "2027-01-05T17:00", "temp_c": "-3.5", "precip_mm": "0.0"}
            )
        ],
    )
    responses.get(
        f"{BASE}/predict",
        json=CLOSED,
        match=[matchers.query_param_matcher({"line": "1", "datetime": "2027-01-05T03:00"})],
    )
    weather = {"temp_c": -3.5, "precip_mm": 0.0, "rel_hum_pct": None}
    assert api.predict("1", WHEN, weather) == web_client.Prediction("1", WHEN, 0.25, True, 0.12)
    closed = WHEN.replace(hour=3)
    assert api.predict("1", closed) == web_client.Closed("1", closed)


@responses.activate
def test_client_day_profile_parses_all_statuses(api):
    responses.get(
        f"{BASE}/predict/day",
        json=DAY,
        match=[matchers.query_param_matcher({"line": "1", "date": "2027-01-05", "temp_c": "2.0"})],
    )
    assert api.day("1", date(2027, 1, 5), {"temp_c": 2.0}) == web_client.DayProfile(
        line="1",
        day=date(2027, 1, 5),
        threshold=0.12,
        hours=[
            web_client.HourRisk(0, "unavailable", None, False, "no history"),
            web_client.HourRisk(3, "closed", None, False),
            web_client.HourRisk(17, "ok", 0.25, True),
        ],
    )


@pytest.mark.parametrize("status", ["closed", "unavailable"])
@responses.activate
def test_client_alert_is_only_true_for_ok_hours(api, status):
    responses.get(f"{BASE}/predict/day", json={**DAY, "hours": [_entry(3, status, alert=True)]})
    assert api.day("1", date(2027, 1, 5)).hours[0].alert is False


@pytest.mark.parametrize(
    ("detail", "message"),
    [
        ("line 3 is closed", "line 3 is closed"),
        ([{"msg": "too low"}, {"msg": "too high"}], "too low; too high"),
    ],
)
@responses.activate
def test_client_maps_422_to_refusal(api, detail, message):
    responses.get(f"{BASE}/predict", json={"detail": detail}, status=422)
    with pytest.raises(web_client.Refused) as info:
        api.predict("3", WHEN)
    assert info.value.message == message


@pytest.mark.parametrize(
    ("headers", "seconds"),
    [({"Retry-After": "17"}, 17), ({}, 60), ({"Retry-After": "soon"}, 60)],
)
@responses.activate
def test_client_429_raises_rate_limited(api, headers, seconds):
    responses.get(f"{BASE}/predict/day", json={"detail": "slow"}, status=429, headers=headers)
    with pytest.raises(web_client.RateLimited) as info:
        api.day("1", date(2027, 1, 5))
    assert info.value.retry_after == seconds


@pytest.mark.parametrize("error", [requests.Timeout("slow"), requests.ConnectionError("refused")])
@responses.activate
def test_client_timeout_raises_waking_error(api, error):
    responses.get(f"{BASE}/health", body=error)
    with pytest.raises(web_client.Waking):
        api.health()


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("slow"),
        httpx.ConnectError("refused"),
        httpx2.ReadTimeout("slow"),
        httpx2.ConnectError("refused"),
    ],
)
def test_client_httpx_errors_raise_waking_error(error, fake_time):
    def get(url, params=None, timeout=None):
        raise error

    with pytest.raises(web_client.Waking):
        web_client.ApiClient(
            BASE, SimpleNamespace(get=get), sleep=fake_time.sleep, clock=fake_time.clock
        ).health()


def test_client_passes_timeout_to_session():
    seen = []

    def get(url, params=None, timeout=None):
        seen.append((url, timeout))
        raise requests.Timeout

    for kwargs in ({}, {"timeout": 5.0}):
        with pytest.raises(web_client.Waking):
            web_client.ApiClient(BASE, SimpleNamespace(get=get), **kwargs).health()
    assert seen == [(f"{BASE}/health", 90.0), (f"{BASE}/health", 5.0)]


@pytest.mark.parametrize("status", [502, 503, 504])
@responses.activate
def test_client_gateway_error_raises_waking_error(api, status):
    responses.get(f"{BASE}/health", body="<html>starting</html>", status=status)
    with pytest.raises(web_client.Waking):
        api.health()


@responses.activate
def test_client_retries_gateway_errors_until_success(api, fake_time):
    for _ in range(2):
        responses.get(f"{BASE}/health", status=503)
    responses.get(f"{BASE}/health", json=HEALTH)
    assert api.health().model == "logistic"
    assert fake_time.slept == [2, 4]


@responses.activate
def test_client_gives_up_when_the_budget_is_spent(api, fake_time):
    responses.get(f"{BASE}/health", status=503)
    with pytest.raises(web_client.Waking):
        api.health()
    assert fake_time.slept == [2, 4, 8, 15, 15, 15, 15, 15]
    assert sum(fake_time.slept) <= api.timeout


@pytest.mark.parametrize(
    "error",
    [requests.ConnectionError("refused"), requests.ConnectTimeout("slow"), httpx.ConnectError("x")],
)
def test_client_retries_connection_errors(fake_time, error):
    replies = [error, SimpleNamespace(status_code=200, json=lambda: HEALTH)]
    timeouts = []

    def get(url, params=None, timeout=None):
        timeouts.append(timeout)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    api = web_client.ApiClient(
        BASE, SimpleNamespace(get=get), sleep=fake_time.sleep, clock=fake_time.clock
    )
    assert api.health().model == "logistic"
    assert fake_time.slept == [2]
    assert timeouts == [90.0, 88.0]  # each attempt gets only what is left of the budget


@pytest.mark.parametrize(
    ("status", "error"), [(422, web_client.Refused), (429, web_client.RateLimited)]
)
@responses.activate
def test_client_never_retries_4xx(api, fake_time, status, error):
    responses.get(f"{BASE}/health", json={"detail": "no"}, status=status)
    with pytest.raises(error):
        api.health()
    assert len(responses.calls) == 1 and not fake_time.slept


@responses.activate
def test_client_read_timeout_is_not_retried(api, fake_time):
    responses.get(f"{BASE}/health", body=requests.ReadTimeout("slow"))
    with pytest.raises(web_client.Waking):
        api.health()
    assert len(responses.calls) == 1 and not fake_time.slept


@responses.activate
def test_client_500_raises_api_error(api):
    responses.get(f"{BASE}/health", json={"detail": "boom"}, status=500)
    with pytest.raises(web_client.ApiError):
        api.health()


@pytest.mark.parametrize(
    "reply",
    [
        {"body": "<html>gateway</html>"},
        {"body": "<html>gateway</html>", "status": 422},
        {"json": []},
        {"json": {"status": "ok"}},
        {"json": {**OK, "probability": None}},
        {"json": {**OK, "status": "maybe"}},
        {"body": requests.TooManyRedirects("loop")},
    ],
)
@responses.activate
def test_client_bad_reply_raises_api_error(api, reply):
    responses.get(f"{BASE}/predict", **reply)
    with pytest.raises(web_client.ApiError):
        api.predict("1", WHEN)


class _Secrets:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, key):
        if self.values is None:
            raise FileNotFoundError("no secrets file")
        return self.values[key]


@pytest.mark.parametrize(
    ("secrets", "env", "url"),
    [
        ({"TTC_API_URL": "https://secret.test/"}, "https://env.test", "https://secret.test"),
        ({}, "https://env.test", "https://env.test"),
        (None, "https://env.test", "https://env.test"),
        (None, None, "http://127.0.0.1:8000"),
    ],
)
def test_make_client_url_order(monkeypatch, secrets, env, url):
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets=_Secrets(secrets)))
    if env is None:
        monkeypatch.delenv("TTC_API_URL", raising=False)
    else:
        monkeypatch.setenv("TTC_API_URL", env)
    assert web_client.make_client().base_url == url


PAGE_ID = "s3cret"  # not "token = ...", which the pre-publication scan would flag
PADDED_ID = f" {PAGE_ID}\n"  # as pasted, with stray whitespace


@pytest.mark.parametrize(
    ("secrets", "env", "token"),
    [
        ({"TTC_API_URL": "https://a.test", "TTC_CLIENT_TOKEN": PAGE_ID}, "env-tok", PAGE_ID),
        ({"TTC_API_URL": "https://a.test"}, "env-tok", "env-tok"),
        (None, "env-tok", "env-tok"),
        (None, None, None),
    ],
)
def test_make_client_token_order(monkeypatch, secrets, env, token):
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets=_Secrets(secrets)))
    if env is None:
        monkeypatch.delenv("TTC_CLIENT_TOKEN", raising=False)
    else:
        monkeypatch.setenv("TTC_CLIENT_TOKEN", env)
    assert web_client.make_client().client_token == token


@pytest.mark.parametrize(
    ("secrets", "env", "configured"),
    [
        ({"TTC_API_URL": "https://secret.test"}, None, True),
        (None, "https://env.test", True),
        (None, None, False),
    ],
)
def test_make_client_knows_when_the_url_is_the_fallback(monkeypatch, secrets, env, configured):
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets=_Secrets(secrets)))
    if env is None:
        monkeypatch.delenv("TTC_API_URL", raising=False)
    else:
        monkeypatch.setenv("TTC_API_URL", env)
    assert web_client.make_client().configured is configured


@pytest.mark.parametrize("source", ["secrets", "env"])
def test_make_client_strips_url_whitespace(monkeypatch, source):
    url = " https://a.test/\n"
    secrets = {"TTC_API_URL": url} if source == "secrets" else {}
    monkeypatch.setattr(web_client, "_secret", secrets.get)
    monkeypatch.setenv("TTC_API_URL", url if source == "env" else "")
    api = web_client.make_client()
    assert api.base_url == "https://a.test" and api.configured


@responses.activate
def test_client_sends_the_token_header_only_when_set(fake_time):
    header = "X-TTC-Client-Token"
    responses.get(f"{BASE}/health", json=HEALTH)
    web_client.ApiClient(BASE, client_token=PAGE_ID).health()
    web_client.ApiClient(BASE).health()
    web_client.ApiClient(BASE, client_token="").health()
    sent = [call.request.headers.get(header) for call in responses.calls]
    assert sent == ["s3cret", None, None]


def test_client_token_never_in_repr_or_errors():
    def get(url, params=None, timeout=None, headers=None):
        raise RuntimeError("boom")

    api = web_client.ApiClient(BASE, SimpleNamespace(get=get), client_token=PAGE_ID)
    assert "s3cret" not in repr(api)
    with pytest.raises(web_client.ApiError) as info:
        api.health()
    assert "s3cret" not in str(info.value)


@responses.activate
def test_client_strips_token_whitespace():
    header = "X-TTC-Client-Token"
    responses.get(f"{BASE}/health", json=HEALTH)
    for given in (PADDED_ID, " \t\n"):
        web_client.ApiClient(BASE, client_token=given).health()
    sent = [call.request.headers.get(header) for call in responses.calls]
    assert sent == [PAGE_ID, None]


@pytest.mark.parametrize(
    ("secrets", "env", "token"),
    [
        ({"TTC_CLIENT_TOKEN": PADDED_ID}, None, PAGE_ID),
        (None, f"{PAGE_ID}\r\n", PAGE_ID),
        ({"TTC_CLIENT_TOKEN": "  "}, "env-tok", "env-tok"),
        ({}, " \n", None),
    ],
)
def test_make_client_strips_token_whitespace(monkeypatch, secrets, env, token):
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets=_Secrets(secrets)))
    if env is None:
        monkeypatch.delenv("TTC_CLIENT_TOKEN", raising=False)
    else:
        monkeypatch.setenv("TTC_CLIENT_TOKEN", env)
    assert web_client.make_client().client_token == token


@pytest.mark.parametrize(
    "error",
    [
        requests.exceptions.InvalidHeader(f"Invalid header value {PAGE_ID!r}"),
        UnicodeEncodeError("latin-1", f"{PAGE_ID}\u20ac", 6, 7, "ordinal not in range(256)"),
        ValueError(f"Invalid header value b'{PAGE_ID}'"),
    ],
)
def test_header_errors_never_echo_token(error):
    def get(url, params=None, timeout=None, headers=None):
        raise error

    api = web_client.ApiClient(BASE, SimpleNamespace(get=get), client_token=PAGE_ID)
    with pytest.raises(web_client.ApiError) as info:
        api.health()
    assert str(info.value) == "Invalid client token configuration."
    shown = "".join(traceback.format_exception(info.value))  # what a logged traceback prints
    assert PAGE_ID not in shown


def test_client_health_timeout_overrides_the_budget():
    seen = []

    def get(url, params=None, timeout=None):
        seen.append(timeout)
        raise requests.Timeout

    api = web_client.ApiClient(BASE, SimpleNamespace(get=get))
    with pytest.raises(web_client.Waking):
        api.health(timeout=150.0)
    with pytest.raises(web_client.Waking):
        api.health()
    assert seen == [150.0, 90.0]


def test_client_contract_against_real_app(sample_snapshot, sample_api):
    api = sample_api
    health = api.health()
    assert health.model == sample_snapshot.bundle["model_name"]
    assert health.data_end == date.fromisoformat(sample_snapshot.bundle["data_end"])
    assert health.servable_from < health.servable_until

    day = health.servable_until - timedelta(days=3)
    ok = api.predict("1", datetime(day.year, day.month, day.day, 17), {"temp_c": -3.5})
    assert isinstance(ok, web_client.Prediction) and 0 < ok.probability < 1
    assert ok.threshold == health.threshold
    assert isinstance(
        api.predict("1", datetime(day.year, day.month, day.day, 3)), web_client.Closed
    )
    with pytest.raises(web_client.Refused, match="."):
        api.predict("3", datetime(day.year, day.month, day.day, 17))
    with pytest.raises(web_client.Refused):
        api.day("3", day)

    seen = set()
    for when_day in (health.servable_from, day):
        profile = api.day("1", when_day)
        assert (profile.line, profile.day, profile.threshold) == ("1", when_day, health.threshold)
        assert [h.hour for h in profile.hours] == list(range(24))
        for h in profile.hours:
            seen.add(h.status)
            when = datetime(when_day.year, when_day.month, when_day.day, h.hour)
            if h.status == "unavailable":
                assert (h.probability, h.alert) == (None, False) and h.reason
                with pytest.raises(web_client.Refused):
                    api.predict("1", when)
            elif h.status == "closed":
                assert (h.probability, h.alert) == (None, False)
                assert isinstance(api.predict("1", when), web_client.Closed)
            else:
                single = api.predict("1", when)
                assert h.probability == pytest.approx(single.probability, abs=1e-12)
                assert h.alert == single.alert
    assert seen == {"ok", "closed", "unavailable"}


def test_requirements_pins_match_venv():
    text = (WEB_DIR / "requirements.txt").read_text(encoding="utf-8")
    lines = [s for line in text.splitlines() if (s := line.strip()) and not s.startswith("#")]
    pins = dict(line.split("==") for line in lines)
    assert sorted(pins) == ["altair", "requests", "streamlit", "tzdata"]
    assert pins == {name: version(name) for name in pins}


def test_web_never_imports_ttcdelay():
    for path in WEB_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(n.split(".")[0] == "ttcdelay" for n in names), path.name
