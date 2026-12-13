"""① 資料建置。

對外提供 load_chunks、load_latest_main_snapshots、load_collected_names、normalize_name，
以及 doc2query 問法的 load_expansions、load_query_lookup、load_expansion_records、
coverage_problems。
"""

import json
from pathlib import Path

from regrag.ingest.expand import (
    coverage_problems,
    load_expansion_records,
    load_expansions,
    load_query_lookup,
)
from regrag.ingest.manifest import SnapshotRecord, load_latest_main_snapshots
from regrag.ingest.names import load_collected_names, normalize_name
from regrag.schemas import Chunk

__all__ = [
    "SnapshotRecord",
    "coverage_problems",
    "load_chunks",
    "load_collected_names",
    "load_expansion_records",
    "load_expansions",
    "load_latest_main_snapshots",
    "load_query_lookup",
    "normalize_name",
]


def load_chunks(path: str | Path = "data/chunks.jsonl") -> list[Chunk]:
    """讀 chunks.jsonl，每行驗證成 Chunk；格式不符會直接丟 ValidationError。"""
    chunks: list[Chunk] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(Chunk.model_validate(json.loads(line)))
    return chunks
