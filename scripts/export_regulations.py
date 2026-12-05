"""匯出「收錄的法規」清單給網頁用（web/ 的 npm run gen:regulations 會呼叫）。

用法：
    uv run python scripts/export_regulations.py data/chunks.jsonl web/src/data/regulations.gen.json
"""

import argparse
import csv
import json
import sys
from collections.abc import Iterable
from datetime import date, datetime
from pathlib import Path
from typing import Any

from regrag.ingest import load_chunks
from regrag.schemas import Chunk

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS = ROOT / "data" / "chunks.jsonl"
DEFAULT_MANIFEST = ROOT / "data" / "manifest.csv"
DEFAULT_OUTPUT = ROOT / "web" / "src" / "data" / "regulations.gen.json"
SCHOOL_PREFIX = "國立臺北科技大學"


def display_title(doc_title: str) -> str:
    """去掉開頭的校名；去掉後是空的就用原名。"""
    return doc_title.removeprefix(SCHOOL_PREFIX).strip() or doc_title


def list_regulations(chunks: Iterable[Chunk]) -> list[dict[str, Any]]:
    """每部法規一筆，依第一次出現的順序。"""
    first_chunks: dict[str, Chunk] = {}
    for chunk in chunks:
        first_chunks.setdefault(chunk.doc_id, chunk)
    return [
        {
            "doc_id": chunk.doc_id,
            "title": display_title(chunk.doc_title),
            "source_url": str(chunk.source_url),
            "amended_date": chunk.amended_date.isoformat() if chunk.amended_date else None,
        }
        for chunk in first_chunks.values()
    ]


def _parse_day(value: str | None) -> date | None:
    try:
        return datetime.fromisoformat(value or "").date()
    except ValueError:
        return None


def earliest_fetched_date(manifest: Path) -> str | None:
    """manifest 裡最早的抓取日期；檔案不存在或沒有可用的日期就是 None。

    取最早而不是最新：只重抓幾部法規時，畫面上的日期才不會讓人以為全部都是那天抓的。
    """
    if not manifest.is_file():
        return None
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        days = [_parse_day(row.get("fetched_at")) for row in csv.DictReader(f)]
    earliest = min((day for day in days if day), default=None)
    return earliest.isoformat() if earliest else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("chunks", type=Path, nargs="?", default=DEFAULT_CHUNKS)
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)

    data = {
        "fetched_date": earliest_fetched_date(args.manifest),
        "regulations": list_regulations(load_chunks(args.chunks)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    args.output.write_text(text + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
