"""法規有相關變動時，提醒重新確認 ③ 的手寫清單（CI 會跑）。

清單是依某一版條文寫的。這裡把確認當時的狀態記在 reviewed_lists.json，之後下列情況會失敗：
清單裡的 id 找不到、收錄或移除了法規、學則的請假休學章節或被比照的條文有增刪或改字。
只負責提醒，要不要改清單由人決定。

抓不到的情況：
- 大學部在請假章節以外新增研究生該比照的條文（只監看 BORROWED 已列的條文）。
- 清單裡的辦法內容修改，例如改了適用對象（辦法只記 doc_id 和名稱）。

用法：
    uv run python scripts/check_lists.py           # 檢查
    uv run python scripts/check_lists.py --update  # 看過清單後，記下目前狀態
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path

from regrag.ingest import load_chunks
from regrag.llm.programs import BORROWED, DOC_PROGRAMS, REFERRERS
from regrag.llm.special_cases import CONDITIONAL_DOCS
from regrag.schemas import Chunk

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS = ROOT / "data" / "chunks.jsonl"
DEFAULT_REVIEWED = ROOT / "scripts" / "reviewed_lists.json"

REGULATIONS_DOC_ID = "ntut-academic-regulations"

Snapshot = dict[str, dict[str, str]]

_HINTS = {
    "docs": "是否只適用特定學制或特定身分？看 DOC_PROGRAMS（programs.py）、"
    "CONDITIONAL_DOCS（special_cases.py）",
    "articles": "研究生是否比照？看 BORROWED、REFERRERS（programs.py）",
}


def listed_ids() -> dict[str, list[str]]:
    """每份手寫清單引用到的 doc_id 或 chunk_id。"""
    return {
        "DOC_PROGRAMS": sorted(DOC_PROGRAMS),
        "CONDITIONAL_DOCS": sorted(CONDITIONAL_DOCS),
        "BORROWED": sorted(BORROWED),
        "REFERRERS": sorted(REFERRERS),
    }


def _is_watched(chunk: Chunk) -> bool:
    """學則裡大學部和研究所的請假章節，加上被比照和寫了比照的條文（不論在哪一章）。"""
    chapter = chunk.chapter or ""
    if chunk.chunk_id in BORROWED or chunk.chunk_id in REFERRERS:
        return True
    return (
        chunk.doc_id == REGULATIONS_DOC_ID
        and "請假" in chapter
        and ("大學部" in chapter or "研究所" in chapter)
    )


def take_snapshot(chunks: Iterable[Chunk]) -> Snapshot:
    """清單所依據的狀態：收錄的法規，以及受監看條文的雜湊。"""
    items = list(chunks)
    return {
        "docs": {c.doc_id: c.doc_title for c in items},
        "articles": {
            c.chunk_id: hashlib.sha256(c.text.encode("utf-8")).hexdigest()
            for c in items
            if _is_watched(c)
        },
    }


def find_missing(chunks: Iterable[Chunk]) -> list[str]:
    """清單裡指不到任何法規或條文的 id。"""
    known = {key for c in chunks for key in (c.doc_id, c.chunk_id)}
    return [
        f"{name} 裡的 {item} 找不到"
        for name, items in listed_ids().items()
        for item in items
        if item not in known
    ]


def find_changes(reviewed: Snapshot, current: Snapshot) -> list[str]:
    """和上次確認時的差異，每行附上要看哪份清單。"""
    labels = {
        "docs": ("新收錄法規", "移除法規", "法規改名"),
        "articles": ("新增條文", "少了條文", "內容改變"),
    }
    lines: list[str] = []
    for key, (added, removed, changed) in labels.items():
        old, new = reviewed.get(key, {}), current[key]
        found = [
            *(f"{added} {i}" for i in sorted(new.keys() - old.keys())),
            *(f"{removed} {i}" for i in sorted(old.keys() - new.keys())),
            *(f"{changed} {i}" for i in sorted(old.keys() & new.keys()) if old[i] != new[i]),
        ]
        lines.extend(f"{line} → {_HINTS[key]}" for line in found)
    return lines


def _save(path: Path, snapshot: Snapshot) -> None:
    text = json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def _report(problems: list[str]) -> int:
    if not problems:
        return 0
    print("手寫清單需要重新確認：")
    for problem in problems:
        print(f"- {problem}")
    print("確認（需要就改清單）後執行：uv run python scripts/check_lists.py --update")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--reviewed", type=Path, default=DEFAULT_REVIEWED)
    parser.add_argument("--update", action="store_true", help="記下目前狀態")
    args = parser.parse_args(argv)

    chunks = load_chunks(args.chunks)
    current = take_snapshot(chunks)
    missing = find_missing(chunks)
    if args.update:
        _save(args.reviewed, current)
        print(f"已更新 {args.reviewed}")
        return _report(missing)
    if not args.reviewed.is_file():
        print(f"找不到 {args.reviewed}，請先用 --update 建立")
        return 1
    reviewed = json.loads(args.reviewed.read_text(encoding="utf-8"))
    return _report(missing + find_changes(reviewed, current))


if __name__ == "__main__":
    sys.exit(main())
