import pytest
import requests
import responses

from ttcdelay.http import DownloadError, download, make_session

URL = "https://example.test/data.csv"
HTML = "<!DOCTYPE html><html>The database is currently unavailable</html>"


@pytest.fixture
def session():
    return requests.Session()


@responses.activate
def test_download_writes_csv(tmp_path, session):
    responses.add(responses.GET, URL, body="a,b\n1,2\n")
    dest = tmp_path / "sub" / "x.csv"
    assert download(session, URL, dest, expect="csv") == dest
    assert dest.read_bytes() == b"a,b\n1,2\n"
    assert [p.name for p in dest.parent.iterdir()] == ["x.csv"]


@responses.activate
def test_download_accepts_csv_with_bom(tmp_path, session):
    responses.add(responses.GET, URL, body="\ufeffDate/Time,Temp\n".encode())
    dest = tmp_path / "x.csv"
    download(session, URL, dest, expect="csv")
    assert dest.exists()


@responses.activate
def test_download_rejects_html_when_csv_expected(tmp_path, session):
    responses.add(responses.GET, URL, body=HTML, content_type="text/html")
    with pytest.raises(DownloadError, match="HTML"):
        download(session, URL, tmp_path / "x.csv", expect="csv")
    assert list(tmp_path.iterdir()) == []


@responses.activate
def test_download_rejects_empty_csv(tmp_path, session):
    responses.add(responses.GET, URL, body=b"")
    with pytest.raises(DownloadError, match="empty"):
        download(session, URL, tmp_path / "x.csv", expect="csv")
    assert list(tmp_path.iterdir()) == []


@responses.activate
def test_download_rejects_non_zip_when_xlsx_expected(tmp_path, session):
    responses.add(responses.GET, URL, body=b"<html>")
    with pytest.raises(DownloadError, match="xlsx"):
        download(session, URL, tmp_path / "x.xlsx", expect="xlsx")
    assert list(tmp_path.iterdir()) == []


@responses.activate
def test_download_accepts_zip_when_xlsx_expected(tmp_path, session):
    responses.add(responses.GET, URL, body=b"PK\x03\x04rest")
    dest = tmp_path / "x.xlsx"
    download(session, URL, dest, expect="xlsx")
    assert dest.read_bytes() == b"PK\x03\x04rest"


@responses.activate
def test_download_raises_on_404(tmp_path, session):
    responses.add(responses.GET, URL, status=404, body="nope")
    with pytest.raises(DownloadError, match="404"):
        download(session, URL, tmp_path / "x.csv", expect="csv")
    assert list(tmp_path.iterdir()) == []


@responses.activate
def test_download_leaves_no_partial_file_on_error(tmp_path, session, monkeypatch):
    responses.add(responses.GET, URL, body="a,b\n1,2\n")
    seen_part = []

    def broken_iter_content(self, chunk_size=1, decode_unicode=False):
        yield b"a,b\n"
        seen_part.extend(p.name for p in tmp_path.iterdir())
        raise requests.ConnectionError("dropped")

    monkeypatch.setattr(requests.Response, "iter_content", broken_iter_content)
    dest = tmp_path / "x.csv"
    with pytest.raises(DownloadError):
        download(session, URL, dest, expect="csv")
    assert seen_part == ["x.csv.part"]  # the partial file really existed mid-stream
    assert list(tmp_path.iterdir()) == []


@responses.activate
def test_download_leaves_no_partial_file_on_connection_error(tmp_path, session):
    responses.add(responses.GET, URL, body=requests.ConnectionError("boom"))
    with pytest.raises(DownloadError):
        download(session, URL, tmp_path / "x.csv", expect="csv")
    assert list(tmp_path.iterdir()) == []


@responses.activate
def test_download_does_not_clobber_existing_file_on_failure(tmp_path, session):
    dest = tmp_path / "x.csv"
    dest.write_bytes(b"old")
    responses.add(responses.GET, URL, body=HTML, content_type="text/html")
    with pytest.raises(DownloadError):
        download(session, URL, dest, expect="csv")
    assert dest.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["x.csv"]


def test_make_session_sets_user_agent_and_retries():
    s = make_session()
    assert s.headers["User-Agent"] == "ttcdelay-ingest/0.1"
    retry = s.get_adapter("https://example.test").max_retries
    assert retry.total == 3
    assert retry.backoff_factor == 1
    assert set(retry.status_forcelist) == {429, 500, 502, 503, 504}


@responses.activate
def test_download_wraps_replace_failure_in_download_error(tmp_path, session, monkeypatch):
    responses.add(responses.GET, URL, body="a,b\n1,2\n")
    dest = tmp_path / "x.csv"
    dest.write_bytes(b"old")

    def locked(src, dst):
        raise PermissionError("file is open in another program")

    monkeypatch.setattr("ttcdelay.http.os.replace", locked)
    with pytest.raises(DownloadError, match="cannot replace"):
        download(session, URL, dest, expect="csv")
    assert dest.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["x.csv"]
