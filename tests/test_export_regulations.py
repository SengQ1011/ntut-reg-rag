"""scripts/export_regulations.py：網頁「收錄的法規」清單。"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from regrag.ingest import load_chunks

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "export_regulations.py"
FAKE_CHUNKS = ROOT / "tests" / "fixtures" / "chunks.jsonl"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("export_regulations_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest(tmp_path: Path, *rows: tuple[str, str]) -> Path:
    """rows 是 (doc_id, 抓取日)，照給的順序寫成法規本文的紀錄。"""
    path = tmp_path / "manifest.csv"
    lines = [
        f"{doc_id},main,https://example.com/{doc_id}.pdf,{day}T12:00:00+08:00,fake-sha256"
        for doc_id, day in rows
    ]
    header = "doc_id,kind,url,fetched_at,sha256"
    path.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    return path


def test_one_entry_per_document_in_first_seen_order(script: ModuleType) -> None:
    first, second, *_ = load_chunks(FAKE_CHUNKS)
    assert first.doc_id != second.doc_id
    again = first.model_copy(update={"chunk_id": "fake-xueze#art9", "article_no": "第9條"})

    entries = script.list_regulations([second, first, again])

    assert [entry["doc_id"] for entry in entries] == [second.doc_id, first.doc_id]
    assert entries[1] == {
        "doc_id": "fake-xueze",
        "title": "（測試）學則",
        "source_url": "https://example.com/fake/xueze",
        "amended_date": "2025-06-01",
    }


def test_missing_amended_date_is_null(script: ModuleType) -> None:
    chunk = load_chunks(FAKE_CHUNKS)[0].model_copy(update={"amended_date": None})
    assert script.list_regulations([chunk])[0]["amended_date"] is None


@pytest.mark.parametrize(
    ("doc_title", "expected"),
    [
        ("國立臺北科技大學學則", "學則"),
        ("國立臺北科技大學 選課辦法", "選課辦法"),
        ("國立臺北科技大學", "國立臺北科技大學"),
        ("辦理國立臺北科技大學招生要點", "辦理國立臺北科技大學招生要點"),
    ],
)
def test_display_title(script: ModuleType, doc_title: str, expected: str) -> None:
    assert script.display_title(doc_title) == expected


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # 全部重抓過：舊的那幾列不算，日期要往前走
        (
            [("fake-a", "2026-11-29"), ("fake-b", "2026-11-29")]
            + [("fake-a", "2026-12-20"), ("fake-b", "2026-12-20")],
            "2026-12-20",
        ),
        # 只重抓一部：不能讓人以為全部都是那天抓的
        (
            [("fake-a", "2026-11-29"), ("fake-b", "2026-11-29"), ("fake-a", "2026-12-20")],
            "2026-11-29",
        ),
        # 沒收錄在清單的法規不影響日期
        (
            [("fake-unlisted", "2026-11-01"), ("fake-a", "2026-12-20"), ("fake-b", "2026-12-21")],
            "2026-12-20",
        ),
    ],
)
def test_oldest_snapshot_date(
    script: ModuleType, tmp_path: Path, rows: list[tuple[str, str]], expected: str
) -> None:
    path = _manifest(tmp_path, *rows)
    assert script.oldest_snapshot_date(path, {"fake-a", "fake-b"}) == expected


def test_no_usable_fetched_date_is_null(script: ModuleType, tmp_path: Path) -> None:
    assert script.oldest_snapshot_date(tmp_path / "missing.csv", {"fake-a"}) is None
    assert script.oldest_snapshot_date(_manifest(tmp_path), {"fake-a"}) is None


def test_main_writes_stable_json(script: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "nested" / "regulations.json"
    args = [str(FAKE_CHUNKS), str(out), "--manifest", str(tmp_path / "missing.csv")]

    assert script.main(args) == 0
    first = out.read_bytes()
    script.main(args)

    assert out.read_bytes() == first
    assert first.endswith(b"}\n") and b"\r\n" not in first
    data = json.loads(first)
    assert list(data) == ["fetched_date", "regulations"]
    assert data["fetched_date"] is None
    assert all(entry["doc_id"].startswith("fake-") for entry in data["regulations"])
