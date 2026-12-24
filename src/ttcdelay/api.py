"""FastAPI app: ``/health``, ``/predict`` and ``/predict/day`` over a committed serving snapshot.

Run with ``uvicorn --factory ttcdelay.api:app_from_env``. There is no module-level ``app``, so
importing this module never touches the disk. The API loads ``model.joblib`` and
``history.parquet`` once, never calls an external service and never writes files. It serves the
*raw* model probability (see ``bundle_predict``), and refuses what the snapshot cannot answer
honestly (``serving.NotServable``). ``/predict`` and ``/predict/day`` are rate-limited per client
(``TTC_RATE_LIMIT_PER_MIN``, default 30 a minute, 0 disables); ``/health`` and the docs are not.
The public page sends ``X-TTC-Client-Token``: when it matches ``TTC_TRUSTED_CLIENT_TOKEN`` (unset:
nobody is trusted), the request counts against one shared page bucket instead
(``TTC_TRUSTED_RATE_LIMIT_PER_MIN``, default 120, 0 disables), because every visitor of the page
reaches the API from the same Streamlit server address. A client can send any
``X-Forwarded-For``, so all other requests together are also capped
(``TTC_GLOBAL_RATE_LIMIT_PER_MIN``, 600 when unset, 0 disables; ``render.yaml`` sets 60).
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import threading
from collections.abc import Callable
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request

from ttcdelay import serving
from ttcdelay.features import service_dates
from ttcdelay.modeling import bundle_predict
from ttcdelay.ratelimit import SlidingWindowLimiter

ALERT_RATE = 0.1  # the threshold alerts on about the top 10% of hours
CACHE_SIZE = 4096
DAY_CACHE_SIZE = 512
DEFAULT_RATE_LIMIT_PER_MIN = 30
DEFAULT_TRUSTED_RATE_LIMIT_PER_MIN = 120
DEFAULT_GLOBAL_RATE_LIMIT_PER_MIN = 600
TRUSTED_HEADER = "X-TTC-Client-Token"
TRUSTED_KEY = "trusted"  # the one bucket all trusted (page) requests share
GLOBAL_KEY = "all"  # the one bucket of the overall cap on untrusted requests
CLIENT_KEY_CHARS = 64  # longer than any address; a caller chooses the header's length
RATE_LIMIT_DETAIL = "Too many requests — please wait a minute and try again."
BUSY_DETAIL = "The demo is busy right now. Please try again in a minute."
logger = logging.getLogger(__name__)
_LINE_PATTERN = re.compile(r"\d{1,3}")
_DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")

# Optional weather query parameters, shared by /predict and /predict/day.
TempC = Annotated[float | None, Query(ge=-50, le=50)]
PrecipMm = Annotated[float | None, Query(ge=0, le=50)]
RelHumPct = Annotated[float | None, Query(ge=0, le=100)]
PressureKpa = Annotated[float | None, Query(ge=90, le=110)]


def _parse_line(value: str) -> str:
    """``"1"``, ``"01"`` and ``" 1 "`` all mean line ``"1"``; anything else is a 422."""
    text = value.strip()
    if not _LINE_PATTERN.fullmatch(text):
        raise HTTPException(422, detail=f"line must be an integer such as 1, 2 or 4, got {value!r}")
    return str(int(text))


def _parse_local_hour(value: str) -> datetime:
    """Toronto wall-clock hour of an ISO 8601 ``value`` (aware values are converted)."""
    try:
        return serving._local_hour(datetime.fromisoformat(value.strip())).to_pydatetime()
    except ValueError as exc:  # fromisoformat; pandas' OutOfBoundsDatetime is a ValueError too
        detail = f"datetime must be ISO 8601, e.g. 2027-01-05T17:00 ({exc})"
        if isinstance(exc, pd.errors.OutOfBoundsDatetime):
            detail = "datetime out of supported range"
        raise HTTPException(422, detail=detail) from None
    except OverflowError:
        raise HTTPException(422, detail="datetime out of supported range") from None


def _parse_day(value: str) -> date:
    """A calendar date given as ``YYYY-MM-DD``; anything else is a 422."""
    text = value.strip()
    try:
        if not _DATE_PATTERN.fullmatch(text):
            raise ValueError("expected YYYY-MM-DD")
        day = date.fromisoformat(text)
    except ValueError as exc:
        detail = f"date must be YYYY-MM-DD, e.g. 2027-01-05 ({exc})"
        raise HTTPException(422, detail=detail) from None
    try:  # the day and its 00-01 hours' service date (the day before) must fit in pandas
        pd.Timestamp(day).as_unit("ns") - pd.Timedelta(days=1)
    except (pd.errors.OutOfBoundsDatetime, OverflowError):
        raise HTTPException(422, detail="date out of supported range") from None
    return day


def _client_key(request: Request, proxy_hops: int = 0) -> str:
    """The caller's address from ``X-Forwarded-For``, else the socket peer.

    With ``proxy_hops`` = N > 0 (the entries the host's proxies add, caller included), the key is
    the N-th entry from the right: entries to its left came from the caller and can be faked.
    With 0, or a header shorter than N, it is the first entry. Truncated, so a huge header
    cannot fill the limiter's memory.
    """
    entries = [e.strip() for e in request.headers.get("x-forwarded-for", "").split(",")]
    entries = [e for e in entries if e]
    if entries:
        pick = entries[-proxy_hops] if 0 < proxy_hops <= len(entries) else entries[0]
        return pick[:CLIENT_KEY_CHARS]
    return request.client.host if request.client else "unknown"


def _rate_limit_from_env() -> int:
    return int(os.environ.get("TTC_RATE_LIMIT_PER_MIN", DEFAULT_RATE_LIMIT_PER_MIN))


def _trusted_rate_limit_from_env() -> int:
    return int(os.environ.get("TTC_TRUSTED_RATE_LIMIT_PER_MIN", DEFAULT_TRUSTED_RATE_LIMIT_PER_MIN))


def _global_rate_limit_from_env() -> int:
    return int(os.environ.get("TTC_GLOBAL_RATE_LIMIT_PER_MIN", DEFAULT_GLOBAL_RATE_LIMIT_PER_MIN))


def _proxy_hops_from_env() -> int:
    return int(os.environ.get("TTC_PROXY_HOPS", 0))


def _forwarded_entries(request: Request) -> int:
    """How many addresses ``X-Forwarded-For`` carries (0 without the header)."""
    return sum(1 for e in request.headers.get("x-forwarded-for", "").split(",") if e.strip())


def _is_trusted(request: Request, token: str) -> bool:
    """Both the configured token and the header are non-empty, and they match."""
    header = request.headers.get(TRUSTED_HEADER, "")
    if not token or not header:
        return False
    return hmac.compare_digest(header.encode("utf-8"), token.encode("utf-8"))


def _weather_tuple(given: dict[str, float | None]) -> tuple[float | None, ...]:
    return tuple(given[name] for name in serving.WEATHER_INPUTS)


def _service_date(when: datetime) -> str:
    day = pd.Series([pd.Timestamp(when).normalize()])
    return service_dates(day, pd.Series([when.hour], dtype="int64")).iloc[0].date().isoformat()


def _day_service_dates(day: date) -> list[str]:
    """The service date of each hour 0-23 of ``day``, in one vectorised call."""
    days = pd.Series([pd.Timestamp(day)] * 24)
    dates = service_dates(days, pd.Series(range(24), dtype="int64"))
    return [d.date().isoformat() for d in dates]


def _datetime_of(day: date, hour: int) -> datetime:
    return datetime(day.year, day.month, day.day, hour)


def _toronto_today() -> date:
    return datetime.now(serving.TORONTO).date()


def create_app(
    serving_dir: Path,
    today: Callable[[], date] | None = None,
    rate_limit_per_min: int | None = None,
    now: Callable[[], float] | None = None,
    trusted_client_token: str | None = None,
    trusted_rate_limit_per_min: int | None = None,
    global_rate_limit_per_min: int | None = None,
    proxy_hops: int | None = None,
) -> FastAPI:
    """An app serving the snapshot in ``serving_dir`` (loaded once, here).

    ``today`` returns the current Toronto date for ``/health``'s expiry fields (tests inject it).
    ``rate_limit_per_min`` (``None``: ``$TTC_RATE_LIMIT_PER_MIN``, default 30; 0 disables) caps
    each client's ``/predict`` and ``/predict/day`` requests in any 60 s; ``now`` is its
    monotonic clock in seconds (tests inject it). ``trusted_client_token`` (``None``:
    ``$TTC_TRUSTED_CLIENT_TOKEN``; empty: nobody is trusted) and ``trusted_rate_limit_per_min``
    (``None``: ``$TTC_TRUSTED_RATE_LIMIT_PER_MIN``, default 120; 0 disables) set the page's
    shared bucket. ``global_rate_limit_per_min`` (``None``: ``$TTC_GLOBAL_RATE_LIMIT_PER_MIN``,
    default 600; 0 disables) caps all other requests together. ``proxy_hops`` (``None``:
    ``$TTC_PROXY_HOPS``, default 0) says which ``X-Forwarded-For`` entry is the caller (see
    ``_client_key``). The first rate-limited request
    logs how many ``X-Forwarded-For`` entries it carried, never the addresses.
    """
    today = today or _toronto_today
    if rate_limit_per_min is None:
        rate_limit_per_min = _rate_limit_from_env()
    if trusted_client_token is None:
        trusted_client_token = os.environ.get("TTC_TRUSTED_CLIENT_TOKEN", "")
    if trusted_rate_limit_per_min is None:
        trusted_rate_limit_per_min = _trusted_rate_limit_from_env()
    if global_rate_limit_per_min is None:
        global_rate_limit_per_min = _global_rate_limit_from_env()
    if proxy_hops is None:
        proxy_hops = _proxy_hops_from_env()
    clock = {"now": now} if now else {}
    limiter = SlidingWindowLimiter(rate_limit_per_min, **clock)
    trusted_limiter = SlidingWindowLimiter(trusted_rate_limit_per_min, **clock)
    global_limiter = SlidingWindowLimiter(global_rate_limit_per_min, **clock)
    entries_logged = threading.Lock()  # acquired once, never released
    bundle, history = serving.load_serving(Path(serving_dir))
    since = serving.servable_from(bundle, history)
    until = serving.servable_until(bundle)
    threshold = float(bundle["threshold"])
    app = FastAPI(title="TTC subway delay predictor", version="1.0")
    app.state.limiter = limiter
    app.state.trusted_limiter = trusted_limiter

    def rate_limited(request: Request) -> None:
        """Counts every request to the endpoint, cached or refused, before anything else."""
        if entries_logged.acquire(blocking=False):  # not /health: the host's checks come first
            logger.info("xff_entries=%d", _forwarded_entries(request))
        detail = RATE_LIMIT_DETAIL
        if _is_trusted(request, trusted_client_token):
            wait = trusted_limiter.check(TRUSTED_KEY)
        else:
            wait = limiter.check(_client_key(request, proxy_hops))
            if wait is None:  # a request refused above uses none of the overall budget
                wait = global_limiter.check(GLOBAL_KEY)
                detail = BUSY_DETAIL
        if wait is not None:
            raise HTTPException(429, detail=detail, headers={"Retry-After": str(wait)})

    @lru_cache(maxsize=CACHE_SIZE)
    def score(line: str, when: datetime, weather: tuple[float | None, ...]):
        """Outcome for a normalised request: ``("ok", probability, alert)`` or a refusal.

        Refusals are cached too, so repeated bad requests skip ``build_request_rows``.
        """
        try:
            rows = serving.build_request_rows(
                line, when, dict(zip(serving.WEATHER_INPUTS, weather, strict=True)), bundle, history
            )
        except serving.NotServable as exc:
            return (exc.reason, str(exc), None)
        probability, alert = bundle_predict(bundle, rows, calibrated=False)
        return ("ok", float(probability[0]), bool(alert[0]))

    @lru_cache(maxsize=DAY_CACHE_SIZE)
    def score_day(line: str, day: date, weather: tuple[float | None, ...]):
        """``("ok", ((hour, status, probability, alert, reason, service_date), ...))`` for hours
        0-23, or a refusal ``(reason, message)``. Scores the day's servable rows in one model
        call; the service dates are computed here too, so a cached reply skips them."""
        try:
            rows, reasons = serving.build_day_rows(
                line, day, dict(zip(serving.WEATHER_INPUTS, weather, strict=True)), bundle, history
            )
        except serving.NotServable as exc:
            return (exc.reason, str(exc))
        probability, alert = bundle_predict(bundle, rows, calibrated=False)
        scored = {
            int(h): (float(p), bool(a))
            for h, p, a in zip(rows["hour"], probability, alert, strict=True)
        }
        hours = []
        for hour, sdate in enumerate(_day_service_dates(day)):
            if hour in scored:
                hours.append((hour, "ok", *scored[hour], None, sdate))
            elif reasons[hour] == "closed":
                hours.append((hour, "closed", None, False, None, sdate))
            else:
                message = reasons[hour].removeprefix("unavailable: ")
                hours.append((hour, "unavailable", None, False, message, sdate))
        return ("ok", tuple(hours))

    @app.get("/health")
    def health() -> dict:
        days_left = (until - today()).days
        return {
            "status": "ok",
            "model": bundle["model_name"],
            "gap_days": int(bundle["gap_days"]),
            "data_end": bundle["data_end"],
            "servable_from": since.isoformat(),
            "servable_until": until.isoformat(),
            "threshold": threshold,
            "expired": days_left < 0,
            "days_left": days_left,
        }

    @app.get("/predict", dependencies=[Depends(rate_limited)])
    def predict(
        line: str,
        datetime: str,  # noqa: A002 - the query parameter is called "datetime"
        temp_c: TempC = None,
        precip_mm: PrecipMm = None,
        rel_hum_pct: RelHumPct = None,
        pressure_kpa: PressureKpa = None,
    ) -> dict:
        line = _parse_line(line)
        when = _parse_local_hour(datetime)
        given = {
            "temp_c": temp_c,
            "precip_mm": precip_mm,
            "rel_hum_pct": rel_hum_pct,
            "pressure_kpa": pressure_kpa,
        }
        outcome, value, alert = score(line, when, _weather_tuple(given))
        if outcome not in ("ok", "closed"):
            raise HTTPException(422, detail=value)
        common = {
            "line": line,
            "datetime": when.isoformat(),
            "service_date": _service_date(when),
        }
        if outcome == "closed":
            return {"status": "closed", "probability": None, "alert": False, **common}
        return {
            "status": "ok",
            **common,
            "probability": value,
            "alert": alert,
            "threshold": threshold,
            "alert_rate": ALERT_RATE,
            "model": bundle["model_name"],
            "weather_provided": [n for n in serving.WEATHER_INPUTS if given[n] is not None],
        }

    @app.get("/predict/day", dependencies=[Depends(rate_limited)])
    def predict_day(
        line: str,
        date: str,  # noqa: A002 - the query parameter is called "date"
        temp_c: TempC = None,
        precip_mm: PrecipMm = None,
        rel_hum_pct: RelHumPct = None,
        pressure_kpa: PressureKpa = None,
    ) -> dict:
        """Hours 0-23 of one calendar date in one call; each "ok" hour equals ``/predict``."""
        line = _parse_line(line)
        day = _parse_day(date)
        given = {
            "temp_c": temp_c,
            "precip_mm": precip_mm,
            "rel_hum_pct": rel_hum_pct,
            "pressure_kpa": pressure_kpa,
        }
        outcome, value = score_day(line, day, _weather_tuple(given))
        if outcome != "ok":
            raise HTTPException(422, detail=value)
        hours = []
        for hour, status, probability, alert, reason, sdate in value:
            entry = {
                "hour": hour,
                "datetime": _datetime_of(day, hour).isoformat(),
                "service_date": sdate,
                "status": status,
                "probability": probability,
                "alert": alert,
            }
            if reason is not None:
                entry["reason"] = reason
            hours.append(entry)
        return {
            "status": "ok",
            "line": line,
            "date": day.isoformat(),
            "threshold": threshold,
            "alert_rate": ALERT_RATE,
            "model": bundle["model_name"],
            "hours": hours,
        }

    return app


def app_from_env() -> FastAPI:
    """Factory for uvicorn: the snapshot in ``$TTC_SERVING_DIR`` (default ``serving``)."""
    if not logger.handlers:  # uvicorn sets up only its own loggers, which would drop INFO here
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)
    return create_app(Path(os.environ.get("TTC_SERVING_DIR", "serving")))
