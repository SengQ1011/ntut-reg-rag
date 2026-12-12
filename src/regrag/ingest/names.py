"""① 收錄的法規名稱：chunks 的篇名加上 inventory.csv 的別名（分號分隔）。"""

import csv
import json
import re
from pathlib import Path

_SCHOOL_PREFIX = re.compile(r"^(國立臺北科技大學|本校)")


def normalize_name(name: str) -> str:
    """去掉空白、換行和校名前綴，讓條文的寫法能和篇名比對。"""
    return _SCHOOL_PREFIX.sub("", "".join(name.split()))


def load_collected_names(
    chunks_path: str | Path = "data/chunks.jsonl",
    inventory_path: str | Path = "data/inventory.csv",
) -> frozenset[str]:
    """回傳有收錄的法規名稱（已 normalize_name）。只列在 inventory、沒進 chunks 的不算。"""
    with open(chunks_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    titles = {row["doc_id"]: row["doc_title"] for row in rows}
    with open(inventory_path, encoding="utf-8-sig", newline="") as f:
        aliases = [
            alias
            for row in csv.DictReader(f)
            if row["doc_id"] in titles
            for alias in (row["aliases"] or "").split(";")
        ]
    return frozenset(normalize_name(n) for n in [*titles.values(), *aliases] if n.strip())
