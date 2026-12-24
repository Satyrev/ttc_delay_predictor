import json
from pathlib import Path

import pytest
import responses

from ttcdelay.http import DownloadError, make_session
from ttcdelay.ingest_ttc import (
    Resource,
    filename_for,
    ingest_ttc,
    list_resources,
    select_downloadable,
)

FIXTURE = Path(__file__).parent / "fixtures" / "ckan_package_show.json"
BASE = "https://ckan.example.test"
PACKAGE = "ttc-subway-delay-data"
SHOW_URL = f"{BASE}/api/3/action/package_show?id={PACKAGE}"
CSV_2025 = "TTC Subway Delay Data since 2025.csv"


def fixture_payload() -> dict:
    return json.loads(FIXTURE.read_text())


def fixture_resources() -> list[Resource]:
    return list_resources_from(fixture_payload())


def list_resources_from(payload: dict) -> list[Resource]:
    with responses.RequestsMock() as rsps:
        rsps.get(SHOW_URL, json=payload)
        return list_resources(make_session(), BASE, PACKAGE)


def mock_site(rsps, payload: dict) -> None:
    """Register package_show plus a body for every downloadable resource."""
    rsps.get(SHOW_URL, json=payload)
    for r in payload["result"]["resources"]:
        if r.get("url_type") == "datastore" or r["format"] not in ("CSV", "XLSX"):
            continue
        body = b"PK\x03\x04data" if r["format"] == "XLSX" else b"a,b\n1,2\n"
        rsps.get(r["url"], body=body)


def bumped_payload() -> dict:
    payload = fixture_payload()
    for r in payload["result"]["resources"]:
        if r["name"] == CSV_2025:
            r["last_modified"] = "2026-12-20T00:00:00"
    return payload


@pytest.fixture
def raw_ttc(cfg):
    return cfg.raw_dir / "ttc_subway"


def test_list_resources_parses_fixture():
    resources = fixture_resources()
    raw = fixture_payload()["result"]["resources"]
    assert len(resources) == 6
    assert [(r.name, r.format, r.url, r.last_modified, r.url_type) for r in resources] == [
        (x["name"], x["format"], x["url"], x["last_modified"], x.get("url_type")) for x in raw
    ]


@responses.activate
def test_list_resources_raises_when_success_false():
    responses.get(SHOW_URL, json={"success": False, "error": {"message": "nope"}})
    with pytest.raises(DownloadError):
        list_resources(make_session(), BASE, PACKAGE)


@responses.activate
def test_list_resources_wraps_http_and_json_errors():
    responses.get(SHOW_URL, status=404)
    with pytest.raises(DownloadError):
        list_resources(make_session(), BASE, PACKAGE)
    responses.replace(responses.GET, SHOW_URL, body="not json")
    with pytest.raises(DownloadError):
        list_resources(make_session(), BASE, PACKAGE)


def test_select_downloadable_keeps_new_xlsx_and_drops_duplicates():
    new = Resource(
        "ttc-subway-delay-data-2026", "XLSX", "https://x.test/ttc-subway-delay-2026.xlsx",
        "2027-01-20", None,
    )  # fmt: skip
    picked = {r.name for r in select_downloadable(fixture_resources() + [new])}
    assert picked == {
        "ttc-subway-delay-codes",
        "ttc-subway-delay-data-2024",
        CSV_2025,
        "Code Descriptions.csv",
        "ttc-subway-delay-data-2026",
    }


def test_select_downloadable_treats_empty_url_type_as_file():
    r = Resource("a", "csv", "https://x.test/a.csv", None, "")
    assert select_downloadable([r]) == [r]


def test_filename_for_uses_url_basename():
    r = next(r for r in fixture_resources() if r.name == CSV_2025)
    assert filename_for(r) == "ttc-subway-delay-data-since-2025.csv"
    quoted = Resource("n", "CSV", "https://x.test/d/my%20file.csv", None, None)
    assert filename_for(quoted) == "my file.csv"


@responses.activate
def test_ingest_ttc_downloads_all_and_writes_manifest(cfg, raw_ttc):
    mock_site(responses, fixture_payload())
    report = ingest_ttc(make_session(), cfg)
    assert len(report.downloaded) == 4
    assert report.skipped == [] and report.failed == []
    assert sum(1 for p in raw_ttc.iterdir() if p.name != "manifest.json") == 4
    manifest = json.loads((raw_ttc / "manifest.json").read_text())
    assert len(manifest) == 4
    entry = manifest["ttc-subway-delay-data-since-2025.csv"]
    assert set(entry) == {"url", "last_modified", "downloaded_at"}
    assert entry["last_modified"] == "2026-11-23T20:02:35.015801"


@responses.activate
def test_ingest_ttc_skips_unchanged_on_rerun(cfg):
    mock_site(responses, fixture_payload())
    ingest_ttc(make_session(), cfg)
    report = ingest_ttc(make_session(), cfg)
    assert report.downloaded == []
    assert len(report.skipped) == 4


@responses.activate
def test_ingest_ttc_redownloads_when_last_modified_changes(cfg, raw_ttc):
    mock_site(responses, fixture_payload())
    ingest_ttc(make_session(), cfg)
    responses.reset()
    mock_site(responses, bumped_payload())
    report = ingest_ttc(make_session(), cfg)
    assert report.downloaded == [raw_ttc / "ttc-subway-delay-data-since-2025.csv"]
    assert len(report.skipped) == 3
    manifest = json.loads((raw_ttc / "manifest.json").read_text())
    assert manifest["ttc-subway-delay-data-since-2025.csv"]["last_modified"] == (
        "2026-12-20T00:00:00"
    )


@responses.activate
def test_ingest_ttc_redownloads_when_file_missing(cfg, raw_ttc):
    mock_site(responses, fixture_payload())
    ingest_ttc(make_session(), cfg)
    (raw_ttc / "code-descriptions.csv").unlink()
    report = ingest_ttc(make_session(), cfg)
    assert report.downloaded == [raw_ttc / "code-descriptions.csv"]
    assert len(report.skipped) == 3


@responses.activate
def test_ingest_ttc_records_failure_and_continues(cfg, raw_ttc):
    payload = fixture_payload()
    mock_site(responses, payload)
    bad = next(r for r in payload["result"]["resources"] if r["name"] == "Code Descriptions.csv")
    responses.replace(responses.GET, bad["url"], status=404)
    report = ingest_ttc(make_session(), cfg)
    assert len(report.downloaded) == 3
    assert [url for url, _ in report.failed] == [bad["url"]]
    assert "404" in report.failed[0][1]
    manifest = json.loads((raw_ttc / "manifest.json").read_text())
    assert "code-descriptions.csv" not in manifest
    assert len(manifest) == 3


@responses.activate
def test_ingest_ttc_propagates_listing_failure(cfg):
    responses.get(SHOW_URL, status=404)
    with pytest.raises(DownloadError):
        ingest_ttc(make_session(), cfg)


def _payload_with_url(url: str) -> dict:
    return {
        "success": True,
        "result": {
            "resources": [{"name": "evil", "format": "CSV", "url": url, "last_modified": None}]
        },
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://x.example.test/d/..%2F..%2Fevil.csv",
        "https://x.example.test/d/..%5C..%5Cevil.csv",
        "https://x.example.test/d/manifest.json",
        "https://x.example.test/d/MANIFEST.JSON",
        "https://x.example.test/d/.hidden.csv",
        "https://x.example.test/",
        "https://x.example.test/d/C%3Aevil.csv",  # Windows drive-relative path
        "https://x.example.test/d/C:evil.csv",
        "https://x.example.test/d/evil.csv%3Astream",  # NTFS alternate data stream
    ],
)
@responses.activate
def test_ingest_ttc_rejects_unsafe_filenames(cfg, raw_ttc, url):
    responses.get(SHOW_URL, json=_payload_with_url(url))
    manifest_path = raw_ttc / "manifest.json"
    raw_ttc.mkdir(parents=True)
    manifest_path.write_text('{"keep": {}}')
    report = ingest_ttc(make_session(), cfg)
    assert report.downloaded == []
    assert [u for u, _ in report.failed] == [url]
    assert "unsafe filename" in report.failed[0][1]
    assert manifest_path.read_text() == '{"keep": {}}'
    assert sorted(p.name for p in raw_ttc.iterdir()) == ["manifest.json"]
    assert not (raw_ttc.parent / "evil.csv").exists()
    assert not (raw_ttc.parent.parent / "evil.csv").exists()


@responses.activate
def test_ingest_ttc_tolerates_non_dict_manifest(cfg, raw_ttc):
    raw_ttc.mkdir(parents=True)
    (raw_ttc / "manifest.json").write_text("[1, 2]")
    mock_site(responses, fixture_payload())
    report = ingest_ttc(make_session(), cfg)
    assert len(report.downloaded) == 4
    assert isinstance(json.loads((raw_ttc / "manifest.json").read_text()), dict)
