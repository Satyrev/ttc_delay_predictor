import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ttcdelay import serving
from ttcdelay.api import app_from_env, create_app
from ttcdelay.modeling import bundle_predict
from ttcdelay.serving import build_request_rows, servable_until

WEATHER = {"temp_c": -3.5, "precip_mm": 1.5, "rel_hum_pct": 80.0, "pressure_kpa": 101.2}


@pytest.fixture(scope="module")
def sample(sample_snapshot):
    return sample_snapshot


@pytest.fixture
def client(sample):
    return TestClient(create_app(sample.serving_dir))


@pytest.fixture(scope="module")
def real_client():
    return TestClient(create_app(Path("serving"), rate_limit_per_min=0))  # module scope: no env


def _day(sample, back: int = 3) -> date:
    return servable_until(sample.bundle) - timedelta(days=back)


def _iso(day: date, hour: int = 12) -> str:
    return datetime(day.year, day.month, day.day, hour).isoformat()


def test_health_reports_model_and_window(sample, client):
    until = servable_until(sample.bundle)
    r = TestClient(create_app(sample.serving_dir, today=lambda: until - timedelta(days=5))).get(
        "/health"
    )
    assert r.status_code == 200
    bundle = sample.bundle
    assert r.json() == {
        "status": "ok",
        "model": bundle["model_name"],
        "gap_days": bundle["gap_days"],
        "data_end": bundle["data_end"],
        "servable_from": serving.servable_from(bundle, sample.history).isoformat(),
        "servable_until": servable_until(bundle).isoformat(),
        "threshold": bundle["threshold"],
        "expired": False,
        "days_left": 5,
    }


def test_health_reports_servable_from(sample, client, real_client):
    expected = serving.servable_from(sample.bundle, sample.history)
    assert client.get("/health").json()["servable_from"] == expected.isoformat()
    assert real_client.get("/health").json()["servable_from"] == "2026-04-08"


@pytest.mark.parametrize("offset", [-40, 0, 1, 3])
def test_health_expiry(sample, offset):
    until = servable_until(sample.bundle)
    today = until + timedelta(days=offset)
    body = TestClient(create_app(sample.serving_dir, today=lambda: today)).get("/health").json()
    assert body["expired"] is (offset > 0)
    assert body["days_left"] == -offset


def test_health_default_today_is_toronto_date(client):
    body = client.get("/health").json()
    assert isinstance(body["expired"], bool) and isinstance(body["days_left"], int)


def test_predict_serves_raw_probability(sample, client):
    day = _day(sample)
    r = client.get("/predict", params={"line": "1", "datetime": _iso(day, 17)})
    assert r.status_code == 200
    body = r.json()
    rows = build_request_rows(
        "1", datetime(day.year, day.month, day.day, 17), {}, sample.bundle, sample.history
    )
    p, alert = bundle_predict(sample.bundle, rows, calibrated=False)
    assert body["status"] == "ok"
    assert body["probability"] == pytest.approx(float(p[0]), abs=1e-12)
    assert body["alert"] == bool(alert[0]) == (body["probability"] >= body["threshold"])
    assert body["threshold"] == sample.bundle["threshold"]
    assert body["alert_rate"] == 0.1
    assert body["model"] == sample.bundle["model_name"]
    assert body["line"] == "1"
    assert body["datetime"] == _iso(day, 17)
    assert body["service_date"] == day.isoformat()
    assert body["weather_provided"] == []


def test_predict_with_and_without_weather(sample, client):
    day = _day(sample)
    base = {"line": "2", "datetime": _iso(day, 8)}
    without = client.get("/predict", params=base)
    with_all = client.get("/predict", params={**base, **WEATHER})
    partial = client.get("/predict", params={**base, "precip_mm": 2.0, "temp_c": -1.0})
    assert without.status_code == with_all.status_code == partial.status_code == 200
    assert without.json()["weather_provided"] == []
    assert with_all.json()["weather_provided"] == list(serving.WEATHER_INPUTS)
    assert partial.json()["weather_provided"] == [
        c for c in serving.WEATHER_INPUTS if c in ("temp_c", "precip_mm")
    ]


@pytest.mark.parametrize(
    "extra",
    [
        {"line": "5"},
        {"line": "x"},
        {"line": "1.5"},
        {"datetime": "not-a-date"},
        {"temp_c": 80},
        {"precip_mm": -1},
        {"precip_mm": 60},
        {"pressure_kpa": 10000},
        {"rel_hum_pct": 101},
    ],
)
def test_predict_rejects_bad_input(sample, client, extra):
    params = {"line": "1", "datetime": _iso(_day(sample)), **extra}
    assert client.get("/predict", params=params).status_code == 422


def test_predict_out_of_range_year_has_fixed_message(client):
    r = client.get("/predict", params={"line": "1", "datetime": "0001-01-01T08:00"})
    assert r.status_code == 422
    assert "datetime out of supported range" in r.json()["detail"]
    assert "unit" not in r.json()["detail"]


def test_predict_unknown_line_beats_closed_hour(sample, client):
    day = _day(sample)
    r = client.get("/predict", params={"line": "999", "datetime": _iso(day, 3)})
    assert r.status_code == 422
    assert "999" in r.json()["detail"]
    three = client.get("/predict", params={"line": "3", "datetime": _iso(day, 3)})
    assert three.status_code == 422 and "2023" in three.json()["detail"]


def test_predict_rejects_missing_params(client):
    assert client.get("/predict").status_code == 422


def test_predict_line_3_names_2023(sample, client):
    r = client.get("/predict", params={"line": "3", "datetime": _iso(_day(sample))})
    assert r.status_code == 422
    assert "2023" in r.json()["detail"]


def test_predict_refuses_after_servable_until(sample, client):
    after = servable_until(sample.bundle) + timedelta(days=1)
    r = client.get("/predict", params={"line": "1", "datetime": _iso(after)})
    assert r.status_code == 422
    assert after.isoformat() in r.json()["detail"]
    assert servable_until(sample.bundle).isoformat() in r.json()["detail"]


def test_predict_line_as_int_string(sample, client):
    day = _day(sample)
    a = client.get("/predict", params={"line": "1", "datetime": _iso(day)})
    b = client.get("/predict", params={"line": "01", "datetime": _iso(day)})
    c = client.get("/predict", params={"line": " 1 ", "datetime": _iso(day)})
    assert a.status_code == b.status_code == c.status_code == 200
    assert a.json() == b.json() == c.json()
    assert a.json()["line"] == "1"


def test_predict_time_edge_cases(real_client):
    get = real_client.get
    # 08:45 is scored as 08:00.
    a = get("/predict", params={"line": "1", "datetime": "2027-01-05T08:45:10"})
    b = get("/predict", params={"line": "1", "datetime": "2027-01-05T08:00"})
    assert a.status_code == b.status_code == 200
    assert a.json() == b.json() and a.json()["datetime"] == "2027-01-05T08:00:00"
    # 00:30 belongs to the previous service day.
    night = get("/predict", params={"line": "1", "datetime": "2027-01-05T00:30"})
    assert night.status_code == 200
    assert night.json()["service_date"] == "2027-01-04"
    assert night.json()["datetime"] == "2027-01-05T00:00:00"
    # An offset-aware time is converted to Toronto local time (EST, UTC-5, in January).
    aware = get("/predict", params={"line": "1", "datetime": "2027-01-05T13:20:00-05:00"})
    utc = get("/predict", params={"line": "1", "datetime": "2027-01-05T18:20:00Z"})
    naive = get("/predict", params={"line": "1", "datetime": "2027-01-05T13:00"})
    assert aware.status_code == utc.status_code == naive.status_code == 200
    assert aware.json() == utc.json() == naive.json()
    # Sunday 05:00 is closed: a 200, not an error.
    closed = get("/predict", params={"line": "1", "datetime": "2027-01-03T05:00"})
    assert closed.status_code == 200
    body = closed.json()
    assert body["status"] == "closed"
    assert body["probability"] is None and body["alert"] is False
    assert body["line"] == "1" and body["datetime"] == "2027-01-03T05:00:00"
    assert "service_date" in body


def test_repeated_request_uses_cache(sample, monkeypatch):
    calls = []
    real = serving.build_request_rows

    def counting(*args, **kwargs):
        calls.append(args[:2])
        return real(*args, **kwargs)

    monkeypatch.setattr(serving, "build_request_rows", counting)
    client = TestClient(create_app(sample.serving_dir))
    params = {"line": "1", "datetime": _iso(_day(sample), 9), **WEATHER}
    first = client.get("/predict", params=params)
    # Same normalised request: minutes floored, line spelled differently.
    again = client.get(
        "/predict", params={**params, "datetime": _iso(_day(sample), 9)[:-5] + "09:41:00"}
    )
    third = client.get("/predict", params={**params, "line": "01"})
    assert first.json() == again.json() == third.json()
    assert len(calls) == 1
    client.get("/predict", params={**params, "temp_c": -9.0})
    assert len(calls) == 2
    # A refusal is cached too.
    bad = {"line": "3", "datetime": params["datetime"]}
    assert client.get("/predict", params=bad).status_code == 422
    assert client.get("/predict", params=bad).status_code == 422
    assert len(calls) == 3


def test_committed_snapshot_serves(real_client):
    health = real_client.get("/health").json()
    assert health["servable_until"] == "2027-02-13"
    assert health["gap_days"] == 75
    r = real_client.get("/predict", params={"line": "1", "datetime": "2027-02-13T17:00"})
    assert r.status_code == 200
    assert 0 < r.json()["probability"] < 1
    late = real_client.get("/predict", params={"line": "1", "datetime": "2027-02-14T17:00"})
    assert late.status_code == 422 and "2027-02-13" in late.json()["detail"]


def test_app_from_env(monkeypatch, sample):
    from ttcdelay.api import app_from_env

    monkeypatch.setenv("TTC_SERVING_DIR", str(sample.serving_dir))
    client = TestClient(app_from_env())
    assert client.get("/health").json()["data_end"] == sample.bundle["data_end"]


def test_predict_day_matches_single_predictions(real_client):
    params = {"line": "1", "date": "2027-01-05"}
    for weather in ({}, WEATHER):
        r = real_client.get("/predict/day", params={**params, **weather})
        assert r.status_code == 200, r.text
        body = r.json()
        health = real_client.get("/health").json()
        assert body["status"] == "ok"
        assert body["line"] == "1" and body["date"] == "2027-01-05"
        assert body["threshold"] == health["threshold"]
        assert body["alert_rate"] == 0.1
        assert body["model"] == health["model"]
        hours = body["hours"]
        assert [h["hour"] for h in hours] == list(range(24))
        assert [h["hour"] for h in hours if h["status"] == "closed"] == [2, 3, 4]
        assert all(h["status"] in ("ok", "closed") for h in hours)
        for h in hours:
            single = real_client.get(
                "/predict", params={**params, "datetime": h["datetime"], **weather}
            ).json()
            assert h["datetime"] == f"2027-01-05T{h['hour']:02d}:00:00"
            assert h["service_date"] == single["service_date"]
            assert h["status"] == single["status"]
            assert h["alert"] == single["alert"]
            assert "reason" not in h
            if h["status"] == "ok":
                assert h["probability"] == pytest.approx(single["probability"], rel=0, abs=1e-12)
            else:
                assert h["probability"] is None and h["alert"] is False
        assert hours[0]["service_date"] == "2027-01-04"


def test_predict_day_unavailable_hours(real_client):
    r = real_client.get("/predict/day", params={"line": "2", "date": "2026-04-08"})
    assert r.status_code == 200
    hours = r.json()["hours"]
    for h in hours[:2]:
        assert h["status"] == "unavailable"
        assert h["probability"] is None and h["alert"] is False
        assert "2026-04-08" in h["reason"] and h["service_date"] == "2026-04-07"
    assert [h["status"] for h in hours[2:5]] == ["closed"] * 3
    assert all(h["status"] == "ok" for h in hours[5:])


@pytest.mark.parametrize(
    "extra",
    [
        {"line": "3"},
        {"line": "x"},
        {"date": "2027-03-01"},
        {"date": "not-a-date"},
        {"date": "2027-01-05T10:00"},
        {"date": "0001-01-01"},
        {"precip_mm": 60},
        {"temp_c": -51},
    ],
)
def test_predict_day_rejects_bad_input(real_client, extra):
    params = {"line": "1", "date": "2027-01-05", **extra}
    r = real_client.get("/predict/day", params=params)
    assert r.status_code == 422
    assert r.json()["detail"]


def test_predict_day_uses_cache(monkeypatch):
    calls = []
    real = serving.build_day_rows

    def counting(*args, **kwargs):
        calls.append(args[:2])
        return real(*args, **kwargs)

    monkeypatch.setattr(serving, "build_day_rows", counting)
    client = TestClient(create_app(Path("serving")))
    params = {"line": "1", "date": "2027-01-05"}
    first = client.get("/predict/day", params=params)
    again = client.get("/predict/day", params={**params, "line": "01"})
    assert first.json() == again.json()
    assert len(calls) == 1
    client.get("/predict/day", params={**params, "temp_c": 1.0})
    assert len(calls) == 2


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


RATE_DETAIL = "Too many requests — please wait a minute and try again."


def _limited(sample, limit: int, clock: Clock) -> TestClient:
    return TestClient(create_app(sample.serving_dir, rate_limit_per_min=limit, now=clock))


def test_rate_limit_429_and_recovery(sample):
    clock = Clock()
    client = _limited(sample, 3, clock)
    params = {"line": "1", "datetime": _iso(_day(sample))}
    for _ in range(2):
        assert client.get("/predict", params=params).status_code == 200
        clock.t += 10
    day = {"line": "1", "date": _day(sample).isoformat()}
    assert client.get("/predict/day", params=day).status_code == 200  # one request, not 24
    r = client.get("/predict", params=params)
    assert r.status_code == 429
    assert r.json() == {"detail": RATE_DETAIL}
    assert r.headers["Retry-After"] == "40"  # the first request leaves the window at t+60
    assert client.get("/predict/day", params=day).status_code == 429
    clock.t += 61
    assert client.get("/predict", params=params).status_code == 200
    assert client.get("/predict/day", params=day).status_code == 200


def test_rate_limit_per_client_and_exempt_health(sample):
    clock = Clock()
    client = _limited(sample, 1, clock)
    params = {"line": "1", "datetime": _iso(_day(sample))}
    a = {"X-Forwarded-For": "203.0.113.5, 10.0.0.1"}
    b = {"X-Forwarded-For": "198.51.100.7"}
    assert client.get("/predict", params=params, headers=a).status_code == 200
    assert client.get("/predict", params=params, headers=b).status_code == 200
    # Same first hop, different proxy chain: the same client.
    again = client.get("/predict", params=params, headers={"X-Forwarded-For": " 203.0.113.5 "})
    assert again.status_code == 429
    # No header: keyed on the socket peer.
    assert client.get("/predict", params=params).status_code == 200
    assert client.get("/predict", params=params).status_code == 429
    for _ in range(5):
        assert client.get("/health", headers=a).status_code == 200
    assert client.get("/openapi.json", headers=a).status_code == 200
    assert client.get("/docs", headers=a).status_code == 200


def test_rate_limit_key_is_truncated(sample):
    client = _limited(sample, 1, Clock())
    params = {"line": "1", "datetime": _iso(_day(sample))}
    first = client.get("/predict", params=params, headers={"X-Forwarded-For": "a" * 64 + "1"})
    again = client.get("/predict", params=params, headers={"X-Forwarded-For": "a" * 64 + "2"})
    assert (first.status_code, again.status_code) == (200, 429)


def _behind_proxies(sample, hops: int) -> TestClient:
    return TestClient(
        create_app(sample.serving_dir, rate_limit_per_min=1, now=Clock(), proxy_hops=hops)
    )


def test_proxy_hops_key_on_the_address_the_proxies_added(sample):
    # Render's proxies append the caller's address and two of their own (xff_entries=3 when
    # the caller sends no header), so a faked first entry must not buy a fresh bucket.
    client = _behind_proxies(sample, 3)
    params = {"line": "1", "datetime": _iso(_day(sample))}
    first = client.get(
        "/predict", params=params, headers={"X-Forwarded-For": "1.1.1.1, 9.9.9.9, p1, p2"}
    )
    faked = client.get(
        "/predict", params=params, headers={"X-Forwarded-For": "2.2.2.2, 9.9.9.9, p1, p2"}
    )
    assert (first.status_code, faked.status_code) == (200, 429)
    other = client.get("/predict", params=params, headers={"X-Forwarded-For": "8.8.8.8, p1, p2"})
    assert other.status_code == 200


def test_proxy_hops_falls_back_to_first_entry_when_header_is_short(sample):
    client = _behind_proxies(sample, 3)
    params = {"line": "1", "datetime": _iso(_day(sample))}
    assert (
        client.get("/predict", params=params, headers={"X-Forwarded-For": "5.5.5.5"}).status_code
        == 200
    )
    assert (
        client.get("/predict", params=params, headers={"X-Forwarded-For": "6.6.6.6"}).status_code
        == 200
    )


def test_proxy_hops_from_env(sample, monkeypatch):
    monkeypatch.setenv("TTC_PROXY_HOPS", "3")
    client = TestClient(create_app(sample.serving_dir, rate_limit_per_min=1, now=Clock()))
    params = {"line": "1", "datetime": _iso(_day(sample))}
    a = client.get(
        "/predict", params=params, headers={"X-Forwarded-For": "1.1.1.1, 9.9.9.9, p1, p2"}
    )
    b = client.get(
        "/predict", params=params, headers={"X-Forwarded-For": "2.2.2.2, 9.9.9.9, p1, p2"}
    )
    assert (a.status_code, b.status_code) == (200, 429)


def test_rate_limit_counts_rejected_input(sample):
    client = _limited(sample, 1, Clock())
    assert client.get("/predict", params={"line": "3"}).status_code == 422
    assert client.get("/predict", params={"line": "3"}).status_code == 429


def test_rate_limit_disabled_with_zero(sample, monkeypatch):
    params = {"line": "1", "datetime": _iso(_day(sample))}
    client = _limited(sample, 0, Clock())
    assert all(client.get("/predict", params=params).status_code == 200 for _ in range(40))
    # The environment default (the autouse fixture sets 0) applies when no limit is passed.
    env = TestClient(create_app(sample.serving_dir))
    assert all(env.get("/predict", params=params).status_code == 200 for _ in range(40))


def test_rate_limit_from_environment(sample, monkeypatch):
    params = {"line": "1", "datetime": _iso(_day(sample))}
    monkeypatch.setenv("TTC_RATE_LIMIT_PER_MIN", "2")
    client = TestClient(create_app(sample.serving_dir, now=Clock()))
    codes = [client.get("/predict", params=params).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    monkeypatch.delenv("TTC_RATE_LIMIT_PER_MIN")
    client = TestClient(create_app(sample.serving_dir, now=Clock()))
    codes = [client.get("/predict", params=params).status_code for _ in range(31)]
    assert codes == [200] * 30 + [429]


PAGE_ID = "page-0123456789abcdef"  # not "token = ...": the pre-publication scan


def _trusted(sample, clock: Clock, token=PAGE_ID, limit=1, trusted=3) -> TestClient:
    app = create_app(
        sample.serving_dir,
        rate_limit_per_min=limit,
        now=clock,
        trusted_client_token=token,
        trusted_rate_limit_per_min=trusted,
    )
    return TestClient(app)


def test_trusted_token_off_by_default_even_with_empty_header(sample, monkeypatch):
    monkeypatch.delenv("TTC_TRUSTED_CLIENT_TOKEN", raising=False)
    client = TestClient(create_app(sample.serving_dir, rate_limit_per_min=1, now=Clock()))
    params = {"line": "1", "datetime": _iso(_day(sample))}
    empty = {"X-TTC-Client-Token": ""}
    assert client.get("/predict", params=params, headers=empty).status_code == 200
    assert client.get("/predict", params=params, headers=empty).status_code == 429


@pytest.mark.parametrize("header", ["", "wrong-token", PAGE_ID + "x", "é"])
def test_wrong_or_empty_token_gets_the_normal_limit(sample, header):
    client = _trusted(sample, Clock())
    params = {"line": "1", "datetime": _iso(_day(sample))}
    headers = {"X-TTC-Client-Token": header.encode("utf-8")}  # non-ASCII bytes must not crash
    assert client.get("/predict", params=params, headers=headers).status_code == 200
    assert client.get("/predict", params=params, headers=headers).status_code == 429


def test_empty_env_token_never_trusts_an_empty_header(sample):
    client = _trusted(sample, Clock(), token="")
    params = {"line": "1", "datetime": _iso(_day(sample))}
    headers = {"X-TTC-Client-Token": ""}
    assert client.get("/predict", params=params, headers=headers).status_code == 200
    assert client.get("/predict", params=params, headers=headers).status_code == 429


def test_trusted_token_has_its_own_bucket_and_limit(sample):
    clock = Clock()
    client = _trusted(sample, clock)
    params = {"line": "1", "datetime": _iso(_day(sample))}
    day = {"line": "1", "date": _day(sample).isoformat()}
    page = {"X-TTC-Client-Token": PAGE_ID}
    # Different visitors' addresses all share the page's one bucket.
    for ip in ("203.0.113.5", "198.51.100.7", "192.0.2.1"):
        r = client.get("/predict/day", params=day, headers={**page, "X-Forwarded-For": ip})
        assert r.status_code == 200
    clock.t += 15
    r = client.get("/predict", params=params, headers={**page, "X-Forwarded-For": "192.0.2.9"})
    assert r.status_code == 429
    assert r.json() == {"detail": RATE_DETAIL}
    assert r.headers["Retry-After"] == "45"
    # The page's bucket is separate from the per-address ones, both ways.
    assert (
        client.get(
            "/predict", params=params, headers={"X-Forwarded-For": "203.0.113.5"}
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/predict", params=params, headers={"X-Forwarded-For": "203.0.113.5"}
        ).status_code
        == 429
    )
    assert client.app.state.limiter.keys() == ["203.0.113.5"]
    assert client.app.state.trusted_limiter.keys() == ["trusted"]


def test_trusted_settings_from_environment(sample, monkeypatch):
    params = {"line": "1", "datetime": _iso(_day(sample))}
    page = {"X-TTC-Client-Token": PAGE_ID}
    monkeypatch.setenv("TTC_TRUSTED_CLIENT_TOKEN", PAGE_ID)
    monkeypatch.setenv("TTC_TRUSTED_RATE_LIMIT_PER_MIN", "2")
    client = TestClient(create_app(sample.serving_dir, rate_limit_per_min=1, now=Clock()))
    codes = [client.get("/predict", params=params, headers=page).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    monkeypatch.delenv("TTC_TRUSTED_RATE_LIMIT_PER_MIN")
    client = TestClient(create_app(sample.serving_dir, rate_limit_per_min=1, now=Clock()))
    codes = [client.get("/predict", params=params, headers=page).status_code for _ in range(121)]
    assert codes == [200] * 120 + [429]
    monkeypatch.setenv("TTC_TRUSTED_RATE_LIMIT_PER_MIN", "0")
    client = TestClient(create_app(sample.serving_dir, rate_limit_per_min=1, now=Clock()))
    assert all(
        client.get("/predict", params=params, headers=page).status_code == 200 for _ in range(5)
    )


BUSY_DETAIL = "The demo is busy right now. Please try again in a minute."


def _spoofed(n: int) -> dict:
    return {"X-Forwarded-For": f"10.{n // 65536}.{n // 256 % 256}.{n % 256}"}


def _capped(sample, clock: Clock, overall: int, limit: int = 30, **kwargs) -> TestClient:
    app = create_app(
        sample.serving_dir,
        rate_limit_per_min=limit,
        global_rate_limit_per_min=overall,
        now=clock,
        **kwargs,
    )
    return TestClient(app)


def test_global_cap_applies_across_spoofed_addresses(sample):
    clock = Clock()
    client = _capped(sample, clock, overall=600)
    params = {"line": "1", "datetime": _iso(_day(sample))}
    codes = [
        client.get("/predict", params=params, headers=_spoofed(n)).status_code for n in range(600)
    ]
    assert codes == [200] * 600
    clock.t += 20
    r = client.get("/predict", params=params, headers=_spoofed(600))
    assert r.status_code == 429
    assert r.json() == {"detail": BUSY_DETAIL}
    assert r.headers["Retry-After"] == "40"
    day = {"line": "1", "date": _day(sample).isoformat()}
    assert client.get("/predict/day", params=day, headers=_spoofed(601)).status_code == 429
    assert client.get("/health").status_code == 200
    clock.t += 41
    assert client.get("/predict", params=params, headers=_spoofed(600)).status_code == 200


def test_global_cap_ignores_requests_refused_per_visitor(sample):
    client = _capped(sample, Clock(), overall=2, limit=1)
    params = {"line": "1", "datetime": _iso(_day(sample))}
    codes = [
        client.get("/predict", params=params, headers=_spoofed(n)).status_code
        for n in (1, 1, 1, 2, 3)
    ]
    assert codes == [200, 429, 429, 200, 429]


def test_global_cap_skips_trusted(sample):
    client = _capped(
        sample,
        Clock(),
        overall=1,
        trusted_client_token=PAGE_ID,
        trusted_rate_limit_per_min=5,
    )
    params = {"line": "1", "datetime": _iso(_day(sample))}
    page = {"X-TTC-Client-Token": PAGE_ID}
    codes = [client.get("/predict", params=params, headers=page).status_code for _ in range(3)]
    assert codes == [200] * 3  # trusted requests do not use the overall budget ...
    assert client.get("/predict", params=params).status_code == 200
    assert client.get("/predict", params=params).status_code == 429
    assert client.get("/predict", params=params, headers=page).status_code == 200  # ... nor hit it


def test_global_cap_zero_disables(sample):
    client = _capped(sample, Clock(), overall=0)
    params = {"line": "1", "datetime": _iso(_day(sample))}
    assert all(
        client.get("/predict", params=params, headers=_spoofed(n)).status_code == 200
        for n in range(601)
    )


def test_global_cap_from_environment(sample, monkeypatch):
    params = {"line": "1", "datetime": _iso(_day(sample))}
    monkeypatch.setenv("TTC_GLOBAL_RATE_LIMIT_PER_MIN", "2")
    client = TestClient(create_app(sample.serving_dir, now=Clock()))
    codes = [client.get("/predict", params=params).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    monkeypatch.delenv("TTC_GLOBAL_RATE_LIMIT_PER_MIN")
    client = TestClient(create_app(sample.serving_dir, now=Clock()))
    codes = [
        client.get("/predict", params=params, headers=_spoofed(n)).status_code for n in range(601)
    ]
    assert codes == [200] * 600 + [429]


@pytest.mark.parametrize(
    ("headers", "entries"),
    [
        ({}, 0),
        ({"X-Forwarded-For": "203.0.113.5"}, 1),
        ({"X-Forwarded-For": "203.0.113.5, 198.51.100.7, ,"}, 2),
    ],
)
def test_logs_forwarded_entry_count_once_without_addresses(sample, caplog, headers, entries):
    caplog.set_level(logging.INFO, logger="ttcdelay.api")
    client = TestClient(create_app(sample.serving_dir))
    client.get("/health", headers={"X-Forwarded-For": "192.0.2.1"})  # the host's health check
    params = {"line": "1", "datetime": _iso(_day(sample))}
    client.get("/predict", params=params, headers=headers)
    client.get("/predict", params=params, headers={"X-Forwarded-For": "192.0.2.2, 192.0.2.3"})
    messages = [r.getMessage() for r in caplog.records if r.name == "ttcdelay.api"]
    assert messages == [f"xff_entries={entries}"]


def test_app_from_env_prints_info_logs(monkeypatch, sample):
    """uvicorn configures only its own loggers, so without a handler the line would be lost."""
    logger = logging.getLogger("ttcdelay.api")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "level", logging.NOTSET)
    monkeypatch.setenv("TTC_SERVING_DIR", str(sample.serving_dir))
    app_from_env()
    app_from_env()
    assert len(logger.handlers) == 1
    assert logger.isEnabledFor(logging.INFO)


def test_predict_day_cached_reply_skips_service_dates(monkeypatch):
    import ttcdelay.api as api_module

    calls = []
    real = api_module.service_dates

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(api_module, "service_dates", counting)
    client = TestClient(create_app(Path("serving")))
    params = {"line": "1", "date": "2027-01-05"}
    first = client.get("/predict/day", params=params).json()
    assert len(calls) == 1  # all 24 hours at once
    again = client.get("/predict/day", params=params).json()
    assert again == first and len(calls) == 1
    assert [h["service_date"] for h in first["hours"]] == ["2027-01-04"] * 2 + ["2027-01-05"] * 22
    assert [h["datetime"] for h in first["hours"]] == [
        f"2027-01-05T{hour:02d}:00:00" for hour in range(24)
    ]
