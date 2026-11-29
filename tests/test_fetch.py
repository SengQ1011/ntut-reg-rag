"""下載程式的測試，用假資料與假的 get，不連網。"""

import csv
import hashlib
import http.client
import io
import urllib.request
from datetime import datetime
from email.message import Message

import pytest

from regrag.ingest import fetch

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=fetch.TAIPEI)
PDF = b"%PDF-1.7\nfake"
HTML = b"<html>fake</html>"
FIELDS = ["doc_id", "kind", "url", "fetched_at", "sha256", "bytes", "http_status"]


def _row(doc_id="fake-a", priority="MVP", fmt="pdf-text", history_url=""):
    return {
        "doc_id": doc_id,
        "url": f"https://example.invalid/{doc_id}.pdf",
        "format": fmt,
        "priority": priority,
        "history_url": history_url,
    }


def _response(body=PDF, content_type="application/pdf", status=200):
    return fetch.Response(status=status, content_type=content_type, body=body)


def _read_manifest(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Recorder:
    """記錄 sleep 與 get 的呼叫順序，依網址回傳假回應。"""

    def __init__(self, responses=None):
        self.responses = responses or {}
        self.calls = []

    def get(self, url):
        self.calls.append(("get", url))
        result = self.responses.get(url, _response())
        if isinstance(result, Exception):
            raise result
        return result

    def sleep(self, seconds):
        self.calls.append(("sleep", seconds))

    @property
    def urls(self):
        return [value for name, value in self.calls if name == "get"]


def _run(tmp_path, rows, recorder):
    return fetch.download(
        rows,
        raw_dir=tmp_path / "raw",
        manifest=tmp_path / "manifest.csv",
        get=recorder.get,
        sleep=recorder.sleep,
        now=lambda: NOW,
    )


@pytest.mark.parametrize(
    ("content_type", "body", "expected"),
    [
        ("application/pdf", PDF, "pdf"),
        ("Application/PDF; charset=binary", PDF, "pdf"),
        ("text/html; charset=utf-8", HTML, "html"),
        ("application/pdf", b"", None),
        ("text/html", b"", None),
        ("application/pdf", HTML, None),
        ("application/octet-stream", PDF, None),
        ("", PDF, None),
    ],
)
def test_detect_ext(content_type, body, expected):
    assert fetch.detect_ext(content_type, body) == expected


@pytest.mark.parametrize(
    ("n", "expected"),
    [(None, "fake-a/20260102.pdf"), (2, "fake-a/history-20260102-2.pdf")],
)
def test_snapshot_path(tmp_path, n, expected):
    path = fetch.snapshot_path(tmp_path, "fake-a", NOW.date(), "pdf", n)
    assert path == tmp_path / expected


def test_record_snapshot_writes_file_and_manifest_row(tmp_path):
    manifest = tmp_path / "manifest.csv"
    target = tmp_path / "raw" / "fake-a" / "20260102.pdf"

    saved = fetch.record_snapshot(
        target, manifest, "fake-a", "main", "https://example.invalid/a.pdf", PDF, NOW, 200
    )

    assert saved is True
    assert target.read_bytes() == PDF
    assert _read_manifest(manifest) == [
        {
            "doc_id": "fake-a",
            "kind": "main",
            "url": "https://example.invalid/a.pdf",
            "fetched_at": "2026-01-02T03:04:05+08:00",
            "sha256": hashlib.sha256(PDF).hexdigest(),
            "bytes": str(len(PDF)),
            "http_status": "200",
        }
    ]


def test_record_snapshot_does_not_overwrite(tmp_path):
    manifest = tmp_path / "manifest.csv"
    target = tmp_path / "20260102.pdf"
    target.write_bytes(b"old")

    saved = fetch.record_snapshot(target, manifest, "fake-a", "main", "u", PDF, NOW, 200)

    assert saved is False
    assert target.read_bytes() == b"old"
    assert not manifest.exists()


def test_manifest_has_one_header_lf_and_no_bom(tmp_path):
    manifest = tmp_path / "manifest.csv"
    for name in ("fake-a", "fake-b"):
        fetch.record_snapshot(tmp_path / name, manifest, name, "main", "u", PDF, NOW, 200)

    data = manifest.read_bytes()
    assert data.startswith(",".join(FIELDS).encode() + b"\n")
    assert b"\r" not in data
    assert data.count(b"\n") == 3


def test_record_snapshot_removes_file_when_manifest_fails(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.mkdir()  # 目錄無法開檔寫入
    target = tmp_path / "20260102.pdf"

    with pytest.raises(OSError):
        fetch.record_snapshot(target, manifest, "fake-a", "main", "u", PDF, NOW, 200)

    assert not target.exists()


@pytest.mark.parametrize("existing_rows", [0, 1])
@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
def test_record_snapshot_restores_manifest(tmp_path, monkeypatch, existing_rows, error):
    manifest = tmp_path / "manifest.csv"
    if existing_rows:
        fetch.record_snapshot(tmp_path / "old.pdf", manifest, "fake-a", "main", "u", PDF, NOW, 200)
    before = manifest.read_bytes() if existing_rows else None

    def append_then_fail(path, row):
        with open(path, "ab") as f:
            f.write(b"fake-b,main,")
        raise error

    monkeypatch.setattr(fetch, "_append_row", append_then_fail)
    target = tmp_path / "new.pdf"

    with pytest.raises(type(error)):
        fetch.record_snapshot(target, manifest, "fake-b", "main", "u", PDF, NOW, 200)

    assert not target.exists()
    assert (manifest.read_bytes() if manifest.exists() else None) == before


@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
def test_record_snapshot_removes_partial_file(tmp_path, monkeypatch, error):
    target = tmp_path / "20260102.pdf"

    def write_half(self, data):
        with open(self, "wb") as f:
            f.write(data[:3])
        raise error

    monkeypatch.setattr(type(target), "write_bytes", write_half)

    with pytest.raises(type(error)):
        fetch.record_snapshot(
            target, tmp_path / "manifest.csv", "fake-a", "main", "u", PDF, NOW, 200
        )

    assert not target.exists()
    assert not (tmp_path / "manifest.csv").exists()


def test_select_rows_puts_mvp_first_and_drops_skip():
    rows = [_row("fake-a", "later"), _row("fake-b", "skip"), _row("fake-c", "MVP")]
    assert [r["doc_id"] for r in fetch.select_rows(rows)] == ["fake-c", "fake-a"]


def test_select_rows_only_keeps_requested_ids():
    rows = [_row("fake-a"), _row("fake-b"), _row("fake-c")]
    selected = fetch.select_rows(rows, only=["fake-c", "fake-a"])
    assert [r["doc_id"] for r in selected] == ["fake-a", "fake-c"]


@pytest.mark.parametrize("doc_id", ["fake-missing", "fake-skip"])
def test_select_rows_rejects_unknown_or_skip_id(doc_id):
    rows = [_row("fake-a"), _row("fake-skip", "skip")]
    with pytest.raises(ValueError, match=doc_id):
        fetch.select_rows(rows, only=[doc_id])


def test_download_saves_main_snapshot(tmp_path):
    recorder = Recorder()

    assert _run(tmp_path, [_row()], recorder) == []

    assert (tmp_path / "raw" / "fake-a" / "20260102.pdf").read_bytes() == PDF
    assert [r["kind"] for r in _read_manifest(tmp_path / "manifest.csv")] == ["main"]


def test_download_waits_before_every_request(tmp_path):
    recorder = Recorder()

    _run(tmp_path, [_row("fake-a"), _row("fake-b")], recorder)

    assert [name for name, _ in recorder.calls] == ["sleep", "get", "sleep", "get"]
    assert all(value >= 1 for name, value in recorder.calls if name == "sleep")


def test_download_skips_existing_snapshot_without_request(tmp_path):
    target = tmp_path / "raw" / "fake-a" / "20260102.pdf"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old")
    recorder = Recorder()

    assert _run(tmp_path, [_row()], recorder) == []

    assert recorder.calls == []
    assert target.read_bytes() == b"old"
    assert not (tmp_path / "manifest.csv").exists()


@pytest.mark.parametrize(
    "result",
    [
        _response(body=b""),
        _response(body=HTML, content_type="text/html"),
        _response(body=PDF, content_type="application/octet-stream"),
        _response(status=206),
        OSError("HTTP Error 404"),
        ValueError("unknown url type"),
        UnicodeEncodeError("ascii", "修", 0, 1, "ordinal not in range"),
    ],
    ids=[
        "empty",
        "html-for-pdf",
        "wrong-type",
        "not-200",
        "request-error",
        "bad-url",
        "non-ascii-url",
    ],
)
def test_download_rejects_bad_response_and_continues(tmp_path, result):
    rows = [_row("fake-a"), _row("fake-b")]
    recorder = Recorder({rows[0]["url"]: result})

    failures = _run(tmp_path, rows, recorder)

    assert [doc_id for doc_id, _, _ in failures] == ["fake-a"]
    assert not (tmp_path / "raw" / "fake-a").exists()
    assert [r["doc_id"] for r in _read_manifest(tmp_path / "manifest.csv")] == ["fake-b"]


def test_download_reports_snapshot_created_during_request(tmp_path):
    target = tmp_path / "raw" / "fake-a" / "20260102.pdf"

    class Racing(Recorder):
        def get(self, url):
            # 模擬另一個程序在請求期間存了同一個快照
            target.parent.mkdir(parents=True)
            target.write_bytes(b"other")
            return super().get(url)

    failures = _run(tmp_path, [_row()], Racing())

    assert [doc_id for doc_id, _, _ in failures] == ["fake-a"]
    assert target.read_bytes() == b"other"
    assert not (tmp_path / "manifest.csv").exists()


def test_download_uses_one_date_per_target(tmp_path):
    times = iter([NOW.replace(hour=23, minute=59, second=59), NOW.replace(day=3, hour=0)])

    fetch.download(
        [_row()],
        raw_dir=tmp_path / "raw",
        manifest=tmp_path / "manifest.csv",
        get=Recorder().get,
        sleep=lambda seconds: None,
        now=lambda: next(times),
    )

    assert [p.name for p in (tmp_path / "raw" / "fake-a").iterdir()] == ["20260102.pdf"]
    rows = _read_manifest(tmp_path / "manifest.csv")
    assert [r["fetched_at"][:10] for r in rows] == ["2026-01-02"]


def test_download_accepts_html_when_inventory_says_html(tmp_path):
    row = _row(fmt="html")
    recorder = Recorder({row["url"]: _response(body=HTML, content_type="text/html")})

    assert _run(tmp_path, [row], recorder) == []

    assert (tmp_path / "raw" / "fake-a" / "20260102.html").read_bytes() == HTML


def test_download_reports_unsupported_format_without_request(tmp_path):
    recorder = Recorder()

    failures = _run(tmp_path, [_row(fmt="docx")], recorder)

    assert [doc_id for doc_id, _, _ in failures] == ["fake-a"]
    assert recorder.calls == []


def test_download_history_files_numbered_by_position(tmp_path):
    first = "https://example.invalid/h1.pdf"
    second = "https://example.invalid/h2.html"
    row = _row(history_url=f"{first}; {second}")
    recorder = Recorder(
        {
            first: OSError("timeout"),
            second: _response(body=HTML, content_type="text/html"),
        }
    )

    failures = _run(tmp_path, [row], recorder)

    assert [(doc_id, url) for doc_id, url, _ in failures] == [("fake-a", first)]
    assert recorder.urls == [row["url"], first, second]
    assert (tmp_path / "raw" / "fake-a" / "history-20260102-2.html").read_bytes() == HTML
    assert [r["kind"] for r in _read_manifest(tmp_path / "manifest.csv")] == ["main", "history"]


def test_download_skips_existing_history_snapshot(tmp_path):
    history = "https://example.invalid/h1.html"
    folder = tmp_path / "raw" / "fake-a"
    folder.mkdir(parents=True)
    (folder / "20260102.pdf").write_bytes(b"old")
    (folder / "history-20260102-1.html").write_bytes(b"old")
    recorder = Recorder()

    assert _run(tmp_path, [_row(history_url=history)], recorder) == []

    assert recorder.calls == []


def test_redirect_is_not_followed():
    handler = fetch.NoRedirect()
    request = urllib.request.Request("https://example.invalid/a.pdf")

    followed = handler.redirect_request(
        request, None, 302, "Found", Message(), "https://example.invalid/login"
    )

    assert followed is None


def test_http_get_returns_status_type_and_body(monkeypatch):
    class FakeReply:
        status = 200
        headers = {"Content-Type": "application/pdf"}

        length = 0

        def read(self, amt):
            return PDF[:amt]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    sent = []

    def fake_open(request, timeout):
        sent.append((request.get_method(), request.full_url, request.get_header("User-agent")))
        return FakeReply()

    monkeypatch.setattr(fetch.OPENER, "open", fake_open)

    result = fetch.http_get("https://example.invalid/a.pdf")

    assert result == _response()
    assert sent == [("GET", "https://example.invalid/a.pdf", fetch.USER_AGENT)]


def _raw_reply(declared_length, body):
    """用假 socket 組出真的 HTTPResponse。"""
    head = [
        "HTTP/1.1 200 OK",
        "Content-Type: application/pdf",
        f"Content-Length: {declared_length}",
        "",
        "",
    ]
    data = "\r\n".join(head).encode() + body

    class FakeSocket:
        def makefile(self, mode):
            return io.BytesIO(data)

    reply = http.client.HTTPResponse(FakeSocket())
    reply.begin()
    return reply


def test_http_get_rejects_truncated_body(monkeypatch):
    reply = _raw_reply(len(PDF) + 10, PDF)
    monkeypatch.setattr(fetch.OPENER, "open", lambda request, timeout: reply)

    with pytest.raises(http.client.IncompleteRead):
        fetch.http_get("https://example.invalid/a.pdf")


@pytest.mark.parametrize(("limit", "accepted"), [(len(PDF), True), (len(PDF) - 1, False)])
def test_http_get_limits_body_size(monkeypatch, limit, accepted):
    reply = _raw_reply(len(PDF), PDF)
    monkeypatch.setattr(fetch.OPENER, "open", lambda request, timeout: reply)
    monkeypatch.setattr(fetch, "MAX_BYTES", limit)

    if accepted:
        assert fetch.http_get("https://example.invalid/a.pdf").body == PDF
    else:
        with pytest.raises(OSError):
            fetch.http_get("https://example.invalid/a.pdf")


def _write_inventory(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(("status", "exit_code"), [(200, 0), (503, 1)])
def test_main_reads_inventory_and_reports_failures(tmp_path, monkeypatch, status, exit_code):
    inventory = tmp_path / "inventory.csv"
    _write_inventory(inventory, [_row("fake-a"), _row("fake-b")])
    recorder = Recorder({_row("fake-b")["url"]: _response(status=status)})
    monkeypatch.setattr(fetch, "http_get", recorder.get)
    monkeypatch.setattr(fetch.time, "sleep", recorder.sleep)

    result = fetch.main(
        [
            "--inventory",
            str(inventory),
            "--raw",
            str(tmp_path / "raw"),
            "--manifest",
            str(tmp_path / "manifest.csv"),
            "--only",
            "fake-b",
        ]
    )

    assert result == exit_code
    assert recorder.urls == [_row("fake-b")["url"]]


def test_main_rejects_unknown_only_id_without_traceback(tmp_path, capsys):
    inventory = tmp_path / "inventory.csv"
    _write_inventory(inventory, [_row("fake-a")])

    with pytest.raises(SystemExit) as error:
        fetch.main(["--inventory", str(inventory), "--only", "fake-typo"])

    assert error.value.code == 2
    assert "fake-typo" in capsys.readouterr().err
