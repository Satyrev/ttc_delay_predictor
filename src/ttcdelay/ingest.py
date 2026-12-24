"""One-command CLI: download TTC delay data and weather into ``raw/``."""

import argparse
import sys
from datetime import date
from pathlib import Path

from ttcdelay.config import load_config
from ttcdelay.http import DownloadError, make_session
from ttcdelay.ingest_ttc import IngestReport, ingest_ttc
from ttcdelay.ingest_weather import ingest_weather


def _print_report(name: str, report: IngestReport) -> None:
    print(
        f"{name}: {len(report.downloaded)} downloaded, "
        f"{len(report.skipped)} skipped, {len(report.failed)} failed"
    )
    for label, message in report.failed:
        print(f"FAILED {label}: {message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttc-ingest", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--only", choices=["ttc", "weather"], help="run a single source")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    session = make_session()
    ok = True

    if args.only in (None, "ttc"):
        try:
            report = ingest_ttc(session, cfg)
        except DownloadError as exc:
            print(f"FAILED ttc: {exc}")
            ok = False
        else:
            _print_report("ttc", report)
            ok = ok and not report.failed
    if args.only in (None, "weather"):
        try:
            report = ingest_weather(session, cfg, date.today())
        except ValueError as exc:
            print(f"FAILED weather: {exc}")
            ok = False
        else:
            _print_report("weather", report)
            ok = ok and not report.failed
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
