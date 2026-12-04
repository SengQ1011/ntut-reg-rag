"""① 資料建置。對外提供 load_chunks 與 load_expansions。"""

import json
from pathlib import Path

from regrag.ingest.expand import load_expansions
from regrag.schemas import Chunk

__all__ = ["load_chunks", "load_expansions"]


def load_chunks(path: str | Path = "data/chunks.jsonl") -> list[Chunk]:
    """讀 chunks.jsonl，每行驗證成 Chunk；格式不符會直接丟 ValidationError。"""
    chunks: list[Chunk] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(Chunk.model_validate(json.loads(line)))
    return chunks
