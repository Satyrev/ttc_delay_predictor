"""Download TTC subway delay files listed by the Toronto Open Data CKAN API."""

import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

from ttcdelay.config import Config
from ttcdelay.http import DownloadError, download

MANIFEST_NAME = "manifest.json"
DOWNLOADABLE_FORMATS = {"XLSX", "CSV"}


@dataclass(frozen=True)
class Resource:
    name: str
    format: str
    url: str
    last_modified: str | None
    url_type: str | None


@dataclass
class IngestReport:
    downloaded: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (url or label, error message)


def list_resources(session: requests.Session, base_url: str, package_id: str) -> list[Resource]:
    """Fetch the CKAN package and return its resources; raises DownloadError on any failure."""
    url = f"{base_url.rstrip('/')}/api/3/action/package_show"
    try:
        resp = session.get(url, params={"id": package_id}, timeout=60)
        if not resp.ok:
            raise DownloadError(f"GET {url} returned HTTP {resp.status_code}")
        payload = resp.json()
    except requests.RequestException as exc:  # includes JSON decode errors
        raise DownloadError(f"package_show failed for {package_id!r}: {exc}") from exc
    if not isinstance(payload, dict) or not payload.get("success"):
        raise DownloadError(f"CKAN package_show for {package_id!r} was not successful")
    try:
        return [
            Resource(
                name=r["name"],
                format=r["format"],
                url=r["url"],
                last_modified=r.get("last_modified"),
                url_type=r.get("url_type"),
            )
            for r in payload["result"]["resources"]
        ]
    except (KeyError, TypeError) as exc:
        raise DownloadError(f"unexpected package_show response shape: {exc!r}") from exc


def select_downloadable(resources: list[Resource]) -> list[Resource]:
    """Pick XLSX/CSV file resources, dropping datastore duplicates and other formats.

    A missing, None or empty ``url_type`` counts as "not datastore".
    """
    return [
        r
        for r in resources
        if (r.format or "").upper() in DOWNLOADABLE_FORMATS and r.url_type != "datastore"
    ]


def filename_for(resource: Resource) -> str:
    return unquote(Path(urlparse(resource.url).path).name)


def _unsafe_filename(name: str) -> bool:
    return (
        not name
        or "/" in name
        or "\\" in name
        or ":" in name  # Windows drive-relative path (C:x) or NTFS alternate data stream
        or name.startswith(".")
        or name.lower() == MANIFEST_NAME.lower()
    )


def _load_manifest(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_manifest(path: Path, manifest: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    os.replace(tmp, path)


def ingest_ttc(session: requests.Session, cfg: Config) -> IngestReport:
    """Download new or changed TTC files into ``raw_dir/ttc_subway``.

    A file is skipped when it exists on disk and the manifest's ``last_modified`` equals the
    resource's; ``None == None`` counts as equal, so a resource without a timestamp is
    downloaded once and then skipped. Per-file failures are collected in ``report.failed``;
    a failure to list resources raises DownloadError.
    """
    out_dir = cfg.raw_dir / "ttc_subway"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST_NAME
    manifest = _load_manifest(manifest_path)

    resources = select_downloadable(
        list_resources(session, cfg.ttc.ckan_base_url, cfg.ttc.package_id)
    )
    report = IngestReport()
    for resource in resources:
        name = filename_for(resource)
        if _unsafe_filename(name):
            report.failed.append((resource.url, f"unsafe filename: {name}"))
            continue
        dest = out_dir / name
        entry = manifest.get(name)
        if (
            dest.exists()
            and entry is not None
            and entry.get("last_modified") == resource.last_modified
        ):
            report.skipped.append(dest)
            continue
        expect = "xlsx" if resource.format.upper() == "XLSX" else "csv"
        try:
            download(session, resource.url, dest, expect=expect)
        except DownloadError as err:
            report.failed.append((resource.url, str(err)))
            continue
        manifest[name] = {
            "url": resource.url,
            "last_modified": resource.last_modified,
            "downloaded_at": datetime.now(UTC).isoformat(),
        }
        _write_manifest(manifest_path, manifest)
        report.downloaded.append(dest)
    return report
