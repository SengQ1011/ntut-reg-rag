"""重建 BM25 索引：uv run python scripts/build_index.py

讀 data/chunks.jsonl（或 --chunks 指定），依 preset 建索引，寫到 index/{preset}.json。
search() 啟動時若 index/ 裡的索引和目前 chunks、詞庫、問法一致就直接載入，否則現場重建。
bm25 會讀 doc2query 問法檔（--expansions，預設看 REGRAG_EXPANSIONS），對不上時印出提醒。
"""

import argparse
import os
import time

from regrag.ingest import load_chunks
from regrag.ingest.expand import coverage_problems, load_expansion_records
from regrag.retrieval.bm25 import DEFAULT_INDEX_DIR, EXPANSIONS_ENV
from regrag.retrieval.presets import DEFAULT_EXPANSIONS, PRESET_NAMES, save_index


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    ap.add_argument("--expansions", default=os.environ.get(EXPANSIONS_ENV, DEFAULT_EXPANSIONS))
    ap.add_argument("--preset", nargs="+", default=list(PRESET_NAMES), choices=PRESET_NAMES)
    args = ap.parse_args(argv)

    chunks = load_chunks(args.chunks)
    if "bm25" in args.preset:
        # 缺問法或條文已改的條文只索引篇章名＋條文，不會報錯，所以在這裡提醒該重產問法
        for problem in coverage_problems(chunks, load_expansion_records(args.expansions)):
            print(f"注意：{problem}（請重跑 doc2query 問法）")
    for name in args.preset:
        start = time.perf_counter()
        path = save_index(name, chunks, args.index_dir, expansions=args.expansions)
        ms = (time.perf_counter() - start) * 1000
        print(f"{name}: {len(chunks)} chunks → {path}（{ms:.0f} ms）")


if __name__ == "__main__":
    main()
