"""匯出「收錄的法規」清單給網頁用（web/ 的 npm run gen:regulations 會呼叫）。

用法：
    uv run python scripts/export_regulations.py data/chunks.jsonl web/src/data/regulations.gen.json
"""

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from regrag.ingest import load_chunks, load_latest_main_snapshots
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


def oldest_snapshot_date(manifest: Path, doc_ids: set[str]) -> str | None:
    """清單上各法規最新一次抓取裡，最早的那天；檔案不存在或沒有紀錄就是 None。

    只重抓幾部時，日期不能讓人以為全部都是那天抓的；全部重抓後則要跟著更新。
    """
    if not manifest.is_file():
        return None
    snapshots = load_latest_main_snapshots(manifest)
    return min((s.fetched_at[:10] for s in snapshots.values() if s.doc_id in doc_ids), default=None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("chunks", type=Path, nargs="?", default=DEFAULT_CHUNKS)
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)

    regulations = list_regulations(load_chunks(args.chunks))
    data = {
        "fetched_date": oldest_snapshot_date(args.manifest, {r["doc_id"] for r in regulations}),
        "regulations": regulations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    args.output.write_text(text + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
