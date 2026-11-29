"""檢查 data/inventory.csv 的欄位與值，只讀本機檔案。"""

import csv
import re
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from regrag.ingest import fetch

CSV_PATH = Path(__file__).parent.parent / "data" / "inventory.csv"
FIELDS = (
    "doc_id,title,office,url,format,amended_date,applies_to,"
    "est_articles,priority,notes,aliases,history_url"
).split(",")


@pytest.fixture(scope="module")
def table() -> tuple[list[str], list[dict]]:
    """回傳 (欄名, 資料列)。"""
    # 用 utf-8 讀，檔案若帶 BOM 會讓第一個欄名不符
    with open(CSV_PATH, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


@pytest.fixture(scope="module")
def rows(table) -> list[dict]:
    return table[1]


def _bad(rows: list[dict], column: str, is_ok) -> list[tuple[str, str]]:
    """回傳該欄不合格的 (doc_id, 值)。"""
    return [(r["doc_id"], r[column]) for r in rows if not is_ok(r[column])]


def _duplicates(rows: list[dict], column: str) -> list[str]:
    return [value for value, n in Counter(r[column] for r in rows).items() if n > 1]


def _is_empty_or_date(value: str) -> bool:
    if not value:
        return True
    # fromisoformat 也接受 YYYYMMDD，所以先限定寫法
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _is_history_url_list(value: str) -> bool:
    """每一段都要是 https:// 開頭的 ASCII 網址，空欄位合格。"""
    # 切段方式和 fetch 相同；[!-~] 是不含空白的可見 ASCII 字元
    urls = [url.strip() for url in value.split(";") if url.strip()]
    return all(re.fullmatch(r"https://[!-~]+", url) for url in urls)


def _unsupported_formats(rows: list[dict]) -> list[tuple[str, str]]:
    """回傳要下載但下載程式不支援其格式的 (doc_id, format)。"""
    return [
        (r["doc_id"], r["format"])
        for r in rows
        if r["priority"] in fetch.PRIORITY_ORDER and r["format"] not in fetch.MAIN_EXT
    ]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", True),
        ("https://example.invalid/a.pdf", True),
        ("https://example.invalid/a.pdf; https://example.invalid/b.html;", True),
        ("example.invalid/a.pdf", False),
        ("http://example.invalid/a.pdf", False),
        ("https://example.invalid/修正沿革.pdf", False),
        ("https://example.invalid/a b.pdf", False),
        ("https://example.invalid/a.pdf; b.pdf", False),
    ],
)
def test_history_url_rule(value, expected):
    assert _is_history_url_list(value) is expected


@pytest.mark.parametrize(
    ("priority", "fmt", "rejected"),
    [
        ("MVP", "docx", True),
        ("later", "docx", True),
        ("skip", "docx", False),
        ("MVP", "html", False),
    ],
)
def test_unsupported_format_rule(priority, fmt, rejected):
    row = {"doc_id": "fake-a", "priority": priority, "format": fmt}
    assert _unsupported_formats([row]) == ([("fake-a", fmt)] if rejected else [])


def test_columns_in_order(table):
    assert table[0] == FIELDS


def test_has_rows(rows):
    assert rows


def test_every_row_matches_column_count(rows):
    # 多出的值會放在 None 鍵，缺少的欄位值是 None
    assert [r["doc_id"] for r in rows if None in r or None in r.values()] == []


def test_doc_id_format(rows):
    assert _bad(rows, "doc_id", lambda v: re.fullmatch(r"[a-z0-9-]+", v)) == []


def test_doc_id_unique(rows):
    assert _duplicates(rows, "doc_id") == []


def test_no_fake_doc_id(rows):
    assert _bad(rows, "doc_id", lambda v: not v.startswith("fake-")) == []


@pytest.mark.parametrize("column", ["title", "office"])
def test_required_text(rows, column):
    assert _bad(rows, column, str.strip) == []


def test_url_is_https(rows):
    assert _bad(rows, "url", lambda v: re.fullmatch(r"https://\S+", v)) == []


def test_url_unique(rows):
    assert _duplicates(rows, "url") == []


def test_format_value(rows):
    assert _bad(rows, "format", {"html", "pdf-text", "pdf-scan", "docx"}.__contains__) == []


def test_downloadable_rows_have_supported_format(rows):
    assert _unsupported_formats(rows) == []


def test_history_url(rows):
    assert _bad(rows, "history_url", _is_history_url_list) == []


def test_priority_value(rows):
    assert _bad(rows, "priority", {"MVP", "later", "skip"}.__contains__) == []


def test_amended_date(rows):
    assert _bad(rows, "amended_date", _is_empty_or_date) == []


def test_est_articles(rows):
    assert _bad(rows, "est_articles", lambda v: re.fullmatch(r"([1-9][0-9]*)?", v)) == []


def test_mvp_has_est_articles(rows):
    assert [r["doc_id"] for r in rows if r["priority"] == "MVP" and not r["est_articles"]] == []
