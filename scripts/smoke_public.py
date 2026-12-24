"""Check a deployed API: ``python scripts/smoke_public.py <api_url>``.

Waits for ``/health`` (a sleeping free instance takes about a minute to wake), then asks for one
whole day. Prints one ``OK ...`` line and exits 0, or ``FAIL: <reason>`` and exits 1.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))

import client  # noqa: E402  (web/ is not a package)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-check a deployed prediction API.")
    parser.add_argument("api_url", help="for example https://ttc-delay-api.onrender.com")
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="seconds to wait per call (default 120)"
    )
    args = parser.parse_args(argv)
    api = client.ApiClient(args.api_url, timeout=args.timeout)
    try:
        start = time.monotonic()
        health = api.health()
        woke = time.monotonic()
        api.day("1", health.servable_until - timedelta(days=1))
        done = time.monotonic()
    except (client.Waking, client.RateLimited, client.Refused, client.ApiError) as exc:
        print(f"FAIL: {exc}")
        return 1
    print(
        f"OK model={health.model} servable_until={health.servable_until} "
        f"wake_seconds={woke - start:.1f} day_seconds={done - woke:.1f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
