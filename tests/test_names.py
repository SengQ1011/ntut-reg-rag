"""法規名稱清單：篇名加上 inventory 的別名。只用假資料。"""

import csv
import json
from pathlib import Path

from regrag.ingest import load_collected_names, normalize_name


def write_data(tmp_path: Path) -> tuple[Path, Path]:
    chunks = tmp_path / "chunks.jsonl"
    rows = [
        {
            "chunk_id": f"fake-credit#art{i}",
            "doc_id": "fake-credit",
            "doc_title": "國立臺北科技大學假抵免辦法",
            "article_no": "第一條",
            "text": "假條文",
            "source_url": "https://example.invalid/fake",
            "office": "教務處",
            "amended_date": "2026-01-01",
            "applies_to": None,
            "raw_sha256": "0" * 64,
            "chapter": None,
        }
        for i in (1, 2)
    ]
    chunks.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    inventory = tmp_path / "inventory.csv"
    with open(inventory, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["doc_id", "aliases"])
        writer.writeheader()
        writer.writerow({"doc_id": "fake-credit", "aliases": "假抵免別名;本校假學分辦法"})
        writer.writerow({"doc_id": "fake-skipped", "aliases": "沒收錄的別名"})
    return chunks, inventory


def test_normalize_name_drops_school_prefix_and_spaces():
    assert normalize_name("國立臺北科技大學假辦法") == "假辦法"
    assert normalize_name("本校假\n辦法") == "假辦法"


def test_collected_names_include_titles_and_aliases_of_collected_docs(tmp_path: Path):
    chunks, inventory = write_data(tmp_path)

    names = load_collected_names(chunks, inventory)

    assert names == {"假抵免辦法", "假抵免別名", "假學分辦法"}
