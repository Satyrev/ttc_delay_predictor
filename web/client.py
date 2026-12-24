"""Client for the prediction API, used by the Streamlit page and the public smoke script.

Streamlit Community Cloud installs only ``web/requirements.txt``, so this module must never
import ``ttcdelay``. Every failure is raised as one of four exceptions: ``Refused``,
``RateLimited``, ``Waking`` or ``ApiError``. A sleeping free instance answers with refused
connections and gateway errors while it boots, so those are retried within the time budget.
The page identifies itself with ``X-TTC-Client-Token`` so the API gives it its own rate-limit
bucket; the token is a secret and never appears in messages or ``repr``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import TypeVar
from zoneinfo import ZoneInfo

import requests

DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = 90.0  # total budget per call; a sleeping free instance wakes in about a minute
TOKEN_HEADER = "X-TTC-Client-Token"
FIRST_DELAY = 2  # seconds before the first retry; doubled each time, up to MAX_DELAY
MAX_DELAY = 15
DEFAULT_RETRY_AFTER = 60
GATEWAY_STATUSES = (502, 503, 504)  # a host's proxy, while the container boots
BAD_HEADER_MESSAGE = "Invalid client token configuration."  # never quotes the token


def _error_types() -> tuple[tuple[type[Exception], ...], tuple[type[Exception], ...]]:
    """Connection and timeout errors of requests, and of httpx/httpx2 where installed."""
    connection: list[type[Exception]] = [requests.ConnectionError]
    timeout: list[type[Exception]] = [requests.Timeout]
    try:
        import httpx

        connection.append(httpx.ConnectError)
        timeout.append(httpx.TimeoutException)
    except ImportError:
        pass
    try:
        import httpx2

        connection.append(httpx2.ConnectError)
        timeout.append(httpx2.TimeoutException)
    except ImportError:
        pass
    return tuple(connection), tuple(timeout)


# A requests ConnectTimeout is also a ConnectionError, so it is retried.
CONNECTION_ERRORS, TIMEOUT_ERRORS = _error_types()
T = TypeVar("T")
TORONTO = ZoneInfo("America/Toronto")


class Refused(Exception):
    """The API cannot answer this request (422); ``message`` says why."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class RateLimited(Exception):
    """Too many requests (429); try again after ``retry_after`` seconds."""

    def __init__(self, retry_after: int):
        super().__init__(f"rate limited, retry after {retry_after} s")
        self.retry_after = retry_after


class Waking(Exception):
    """No answer within the time budget: the API is probably still waking up."""


class ApiError(Exception):
    """Any other failure, including a reply that cannot be understood."""


@dataclass
class Health:
    model: str
    data_end: date
    servable_from: date
    servable_until: date
    days_left: int
    expired: bool
    threshold: float


@dataclass
class Prediction:
    line: str
    when: datetime
    probability: float
    alert: bool
    threshold: float


@dataclass
class Closed:
    line: str
    when: datetime


@dataclass
class HourRisk:
    hour: int
    status: str  # "ok", "closed" or "unavailable"
    probability: float | None
    alert: bool
    reason: str | None = None


@dataclass
class DayProfile:
    line: str
    day: date
    threshold: float
    hours: list[HourRisk]


def toronto_now() -> datetime:
    """The current Toronto wall-clock time, naive like the API's ``datetime`` values."""
    return datetime.now(TORONTO).replace(tzinfo=None)


def _health(body: dict) -> Health:
    return Health(
        model=body["model"],
        data_end=date.fromisoformat(body["data_end"]),
        servable_from=date.fromisoformat(body["servable_from"]),
        servable_until=date.fromisoformat(body["servable_until"]),
        days_left=int(body["days_left"]),
        expired=bool(body["expired"]),
        threshold=float(body["threshold"]),
    )


def _prediction(body: dict) -> Prediction | Closed:
    line, when = body["line"], datetime.fromisoformat(body["datetime"])
    if body["status"] == "closed":
        return Closed(line, when)
    if body["status"] != "ok":
        raise ValueError(f"unknown status {body['status']!r}")
    return Prediction(
        line, when, float(body["probability"]), bool(body["alert"]), float(body["threshold"])
    )


def _hour_risk(entry: dict) -> HourRisk:
    status = entry["status"]
    if status not in ("ok", "closed", "unavailable"):
        raise ValueError(f"unknown status {status!r}")
    probability = float(entry["probability"]) if status == "ok" else None
    alert = status == "ok" and bool(entry["alert"])
    return HourRisk(int(entry["hour"]), status, probability, alert, entry.get("reason"))


def _day_profile(body: dict) -> DayProfile:
    return DayProfile(
        line=body["line"],
        day=date.fromisoformat(body["date"]),
        threshold=float(body["threshold"]),
        hours=[_hour_risk(entry) for entry in body["hours"]],
    )


def _refusal_message(detail: str | list) -> str:
    """The API's own ``detail`` text, or the messages of FastAPI's validation errors."""
    if isinstance(detail, str):
        return detail
    return "; ".join(item["msg"] for item in detail)


def _retry_after(headers) -> int:
    try:
        return int(headers.get("Retry-After"))
    except (TypeError, ValueError):
        return DEFAULT_RETRY_AFTER


def _parse(reply, parser: Callable[[dict], T]) -> T:
    try:
        return parser(reply.json())
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ApiError(f"unexpected reply from the API: {exc!r}") from exc


class ApiClient:
    """``session`` is anything with ``.get(url, params=..., timeout=...)`` (and ``headers=...``
    when a ``client_token`` is set).

    ``timeout`` is the total budget of one call, retries included; ``sleep`` and ``clock``
    are injectable so tests take no real time. ``client_token`` is sent as ``X-TTC-Client-Token``
    when set. ``configured`` is False when the URL is only the local fallback.
    """

    def __init__(
        self,
        base_url: str,
        session=None,
        timeout: float = DEFAULT_TIMEOUT,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        client_token: str | None = None,
        configured: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.session = session if session is not None else requests.Session()
        self.timeout = timeout
        self.sleep = sleep
        self.clock = clock
        # A pasted secret often ends in a newline, which is not allowed in a header.
        self.client_token = (client_token or "").strip() or None
        self.configured = configured

    def __repr__(self) -> str:  # never shows the token
        return f"ApiClient({self.base_url!r}, configured={self.configured})"

    def health(self, timeout: float | None = None) -> Health:
        """``timeout`` replaces the budget for this call (the page's first, waking call)."""
        return self._get("/health", {}, _health, timeout)

    def predict(
        self, line: str, when: datetime, weather: dict[str, float | None] | None = None
    ) -> Prediction | Closed:
        """One hour; ``when`` is naive Toronto time, ``weather`` uses the API's parameter names."""
        params = {"line": line, "datetime": when.strftime("%Y-%m-%dT%H:%M")}
        return self._get("/predict", params | _given(weather), _prediction)

    def day(
        self, line: str, day: date, weather: dict[str, float | None] | None = None
    ) -> DayProfile:
        """Hours 0-23 of one calendar date."""
        params = {"line": line, "date": day.isoformat()}
        return self._get("/predict/day", params | _given(weather), _day_profile)

    def _get(
        self, path: str, params: dict, parser: Callable[[dict], T], timeout: float | None = None
    ) -> T:
        reply = self._send(
            self.base_url + path, params, self.timeout if timeout is None else timeout
        )
        if reply.status_code == 429:
            raise RateLimited(_retry_after(reply.headers))
        if reply.status_code == 422:
            raise Refused(_parse(reply, lambda body: _refusal_message(body["detail"])))
        if reply.status_code != 200:
            raise ApiError(f"the API answered HTTP {reply.status_code}")
        return _parse(reply, parser)

    def _send(self, url: str, params: dict, budget: float):
        """The first reply that is not a gateway error.

        Refused connections and gateway errors are retried with a growing delay until the next
        one would overrun ``budget``. A read timeout has used the budget, so it is not.
        """
        deadline = self.clock() + budget
        remaining, delay = budget, FIRST_DELAY
        extra = {"headers": {TOKEN_HEADER: self.client_token}} if self.client_token else {}
        while True:
            try:
                reply = self.session.get(url, params=params, timeout=remaining, **extra)
            except CONNECTION_ERRORS as exc:
                failure = str(exc)
            except TIMEOUT_ERRORS as exc:
                raise Waking(str(exc)) from exc
            except (requests.exceptions.InvalidHeader, UnicodeError):
                # "from None": these quote the header value, so keep them out of tracebacks.
                raise ApiError(BAD_HEADER_MESSAGE) from None
            except Exception as exc:  # whatever else the session raises
                if self.client_token and self.client_token in str(exc):
                    raise ApiError(BAD_HEADER_MESSAGE) from None
                raise ApiError(str(exc)) from exc
            else:
                if reply.status_code not in GATEWAY_STATUSES:
                    return reply
                failure = f"the API answered HTTP {reply.status_code}"
            if delay >= deadline - self.clock():
                raise Waking(failure)
            self.sleep(delay)
            delay = min(delay * 2, MAX_DELAY)
            remaining = deadline - self.clock()


def _given(weather: dict[str, float | None] | None) -> dict[str, float]:
    return {name: value for name, value in (weather or {}).items() if value is not None}


def _secret(name: str) -> str | None:
    try:
        import streamlit as st

        return st.secrets[name]
    except Exception:  # not installed, no secrets file, or no such key
        return None


def _token(value: str | None) -> str | None:
    """``value`` without surrounding whitespace; ``None`` if nothing is left."""
    return (value or "").strip() or None


def make_client() -> ApiClient:
    """A client for ``st.secrets["TTC_API_URL"]``, else ``$TTC_API_URL``, else a local API.

    The page token comes from ``st.secrets["TTC_CLIENT_TOKEN"]``, else ``$TTC_CLIENT_TOKEN``,
    else none. ``configured`` is False when the URL is the local fallback.
    """
    url = _token(_secret("TTC_API_URL")) or _token(os.environ.get("TTC_API_URL"))
    token = _token(_secret("TTC_CLIENT_TOKEN")) or _token(os.environ.get("TTC_CLIENT_TOKEN"))
    return ApiClient(url or DEFAULT_URL, client_token=token, configured=bool(url))
