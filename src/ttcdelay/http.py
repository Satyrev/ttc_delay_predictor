"""HTTP helpers: a retrying session and an atomic, content-checked download."""

import os
from pathlib import Path
from typing import Literal

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

USER_AGENT = "ttcdelay-ingest/0.1"
CHUNK_SIZE = 64 * 1024


class DownloadError(Exception):
    """Raised when a download fails or its content is not what was expected."""


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _check_content(part: Path, expect: Literal["csv", "xlsx"]) -> None:
    with part.open("rb") as f:
        head = f.read(512)
    if expect == "xlsx":
        if head[:2] != b"PK":
            raise DownloadError("expected an xlsx (zip) file but content is not a zip")
        return
    text = head.removeprefix(b"\xef\xbb\xbf").lstrip()
    if not text:
        raise DownloadError("downloaded csv is empty")
    if text.startswith(b"<"):
        raise DownloadError("expected a csv but got HTML (server error page?)")


def download(
    session: requests.Session,
    url: str,
    dest: Path,
    *,
    expect: Literal["csv", "xlsx"],
    params: dict | None = None,
    timeout: float = 60,
) -> Path:
    """Stream ``url`` to ``dest`` atomically; never leaves a partial file at ``dest``."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        with session.get(url, params=params, timeout=timeout, stream=True) as resp:
            if not resp.ok:
                raise DownloadError(f"GET {url} returned HTTP {resp.status_code}")
            with part.open("wb") as f:
                for chunk in resp.iter_content(CHUNK_SIZE):
                    f.write(chunk)
        _check_content(part, expect)
        try:
            os.replace(part, dest)
        except OSError as err:
            raise DownloadError(f"cannot replace {dest} (file open in another program?)") from err
    except requests.RequestException as exc:
        raise DownloadError(f"GET {url} failed: {exc}") from exc
    finally:
        part.unlink(missing_ok=True)
    return dest
