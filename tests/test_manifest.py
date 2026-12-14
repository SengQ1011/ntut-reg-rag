"""測試 regrag.ingest 的 manifest 入口 load_latest_main_snapshots。"""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from regrag.ingest import SnapshotRecord, load_latest_main_snapshots

FIELDS = ["doc_id", "kind", "url", "fetched_at", "sha256", "bytes", "http_status"]


def _write_manifest(path: Path, rows: list[tuple[str, str, str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for doc_id, kind, url, fetched_at in rows:
            writer.writerow(
                {
                    "doc_id": doc_id,
                    "kind": kind,
                    "url": url,
                    "fetched_at": fetched_at,
                    "sha256": f"sha-{doc_id}-{fetched_at[:10]}",
                    "bytes": "1",
                    "http_status": "200",
                }
            )


def test_keeps_latest_main_snapshot_per_doc(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        [
            ("fake-a", "main", "https://example.invalid/a.pdf", "2025-01-01T09:00:00+08:00"),
            ("fake-b", "main", "https://example.invalid/b.pdf", "2026-11-29T09:00:00+08:00"),
            ("fake-a", "main", "https://example.invalid/a.pdf", "2026-11-29T10:00:00+08:00"),
            ("fake-a", "history", "https://example.invalid/h.pdf", "2026-12-01T10:00:00+08:00"),
        ],
    )

    snapshots = load_latest_main_snapshots(manifest, tmp_path / "raw")

    assert set(snapshots) == {"fake-a", "fake-b"}
    assert snapshots["fake-a"] == SnapshotRecord(
        doc_id="fake-a",
        url="https://example.invalid/a.pdf",
        fetched_at="2026-11-29T10:00:00+08:00",
        sha256="sha-fake-a-2026-11-29",
        path=tmp_path / "raw" / "fake-a" / "20261129.pdf",
    )
    # 先取各法規最新快照再取最早：重抓過的舊日期不算
    earliest = min(s.fetched_at[:10] for s in snapshots.values())
    assert earliest == "2026-11-29"


def test_older_row_after_newer_does_not_replace_it(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        [
            ("fake-a", "main", "https://example.invalid/a.pdf", "2026-11-29T10:00:00+08:00"),
            ("fake-a", "main", "https://example.invalid/a.pdf", "2025-01-01T09:00:00+08:00"),
        ],
    )

    snapshots = load_latest_main_snapshots(manifest)

    assert snapshots["fake-a"].fetched_at == "2026-11-29T10:00:00+08:00"


@pytest.mark.parametrize(
    ("url", "formats", "ext"),
    [
        ("https://example.invalid/a.pdf", None, "pdf"),
        ("https://example.invalid/a.php", None, "html"),
        ("https://example.invalid/a.php", {"fake-a": "pdf-text"}, "pdf"),
    ],
)
def test_path_extension_follows_format_then_url(
    tmp_path: Path, url: str, formats: dict[str, str] | None, ext: str
) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [("fake-a", "main", url, "2026-11-29T10:00:00+08:00")])

    snapshots = load_latest_main_snapshots(manifest, tmp_path, formats=formats)

    assert snapshots["fake-a"].path == tmp_path / "fake-a" / f"20261129.{ext}"


def test_default_raw_dir_is_data_raw(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest, [("fake-a", "main", "https://example.invalid/a.pdf", "2026-11-29T10:00:00+08:00")]
    )

    snapshots = load_latest_main_snapshots(str(manifest))

    assert snapshots["fake-a"].path == Path("data/raw/fake-a/20261129.pdf")


def test_no_main_rows_gives_empty_dict(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        [("fake-a", "history", "https://example.invalid/h.pdf", "2026-11-29T10:00:00+08:00")],
    )

    assert load_latest_main_snapshots(manifest) == {}


def test_missing_manifest_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_latest_main_snapshots(tmp_path / "missing.csv")


def test_fetch_runs_as_module_without_runtime_warning() -> None:
    # regrag.ingest 若在套件層級載入到 fetch，python -m 執行它時會跳 RuntimeWarning
    result = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "regrag.ingest.fetch", "--help"],
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
