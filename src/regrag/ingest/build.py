"""從 inventory.csv、manifest.csv 與本地 PDF 快照建置 data/chunks.jsonl。"""

import argparse
import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from regrag.ingest.chunker import chunk_text
from regrag.ingest.fetch import MAIN_EXT, snapshot_path
from regrag.ingest.parse_pdf import (
    ParsedDocument,
    find_cross_article_applies_to,
    has_table_like_lines,
    parse_pdf,
    resolve_applies_to,
)
from regrag.ingest.pdf_table import select_rows_in_text
from regrag.schemas import Chunk

# v0 骨架階段先切的 6 份代表性法規
V0_DOC_IDS: tuple[str, ...] = (
    "ntut-academic-regulations",
    "ntut-suspension-withdrawal",
    "ntut-credit-transfer",
    "ntut-minor",
    "ntut-english-graduation-threshold-from-110-2",
    "ntut-certificate-fees",
)


@dataclass(frozen=True)
class SnapshotRecord:
    """單份法規最新的主要快照紀錄。"""

    doc_id: str  # 法規代碼
    url: str  # 原始下載連結
    fetched_at: str  # ISO 擷取時間
    sha256: str  # 原始檔 SHA-256
    path: Path  # 本地快照檔案路徑


@dataclass(frozen=True)
class BuildSummary:
    """建置 chunks.jsonl 後的統計與問題紀錄。"""

    chunk_count: int  # 輸出的有效條文總數
    doc_counts: dict[str, tuple[int, int]]  # 各法規的（有效條數, 刪除條數）對應表，鍵為 doc_id
    issues: list[str]  # 解析與切分過程記錄的問題清單


def load_latest_main_snapshots(
    manifest_path: Path,
    raw_dir: Path,
    formats: dict[str, str] | None = None,
) -> dict[str, SnapshotRecord]:
    """讀取 manifest.csv，為每個 doc_id 選出 kind=main 且 fetched_at 最新的快照。"""
    latest: dict[str, SnapshotRecord] = {}
    with open(manifest_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("kind") != "main":
                continue
            doc_id = row["doc_id"]
            fetched_at = row["fetched_at"]
            if doc_id in latest and fetched_at <= latest[doc_id].fetched_at:
                continue
            day = datetime.fromisoformat(fetched_at).date()
            fmt = (formats or {}).get(doc_id, "")
            ext = MAIN_EXT.get(fmt) or (
                "html" if row["url"].lower().endswith((".html", ".htm", ".php")) else "pdf"
            )
            latest[doc_id] = SnapshotRecord(
                doc_id=doc_id,
                url=row["url"],
                fetched_at=fetched_at,
                sha256=row["sha256"],
                path=snapshot_path(raw_dir, doc_id, day, ext),
            )
    return latest


def _build_doc_chunks(
    inv_row: dict[str, str],
    snapshot: SnapshotRecord,
    parser: Callable[[str | Path], ParsedDocument],
) -> tuple[list[Chunk], int, list[str]]:
    doc_id = inv_row["doc_id"]
    parsed = parser(snapshot.path)
    chunked = chunk_text(parsed.text, doc_id)
    raw_by_id = {a.chunk_id: a.text for a in chunk_text(parsed.raw_text, doc_id).articles}
    issues = [f"{doc_id}: {msg}" for msg in [*parsed.issues, *chunked.issues]]

    est_raw = inv_row.get("est_articles", "").strip()
    if est_raw.isdigit():
        est = int(est_raw)
        if est > 0 and abs(len(chunked.articles) - est) / est > 0.2:
            issues.append(f"{doc_id}: 切出條數 {len(chunked.articles)} 與估計 {est} 差超過 20%")

    applies_to = resolve_applies_to(inv_row.get("applies_to", ""))
    chunks: list[Chunk] = []
    for art in chunked.articles:
        raw_article = raw_by_id.get(art.chunk_id, art.text)
        unmerged = select_rows_in_text(parsed.unmerged_rows, raw_article)
        if unmerged:
            issues.append(f"{art.chunk_id}: {len(unmerged)} 列表格未能依框線還原")
        if has_table_like_lines(raw_article):
            issues.append(f"{art.chunk_id}: 條文疑似含表格內容，請人工確認")
        for hit in find_cross_article_applies_to(art.text):
            issues.append(f"{art.chunk_id}: 附則跨條指定適用學年度（{hit}）")
        chunks.append(
            Chunk.model_validate(
                {
                    "chunk_id": art.chunk_id,
                    "doc_id": doc_id,
                    "doc_title": inv_row["title"],
                    "article_no": art.article_no,
                    "text": art.text,
                    "source_url": inv_row["url"],
                    "office": inv_row["office"],
                    "amended_date": parsed.amended_date,
                    "applies_to": applies_to,
                    "raw_sha256": snapshot.sha256,
                    "chapter": art.chapter,
                }
            )
        )
    return chunks, len(chunked.deleted), issues


def build_chunks(
    inventory_path: Path = Path("data/inventory.csv"),
    manifest_path: Path = Path("data/manifest.csv"),
    raw_dir: Path = Path("data/raw"),
    output_path: Path = Path("data/chunks.jsonl"),
    doc_ids: set[str] | None = None,
    parser: Callable[[str | Path], ParsedDocument] = parse_pdf,
) -> BuildSummary:
    """讀取盤點表與快照清單，只切 priority=MVP 的法規並輸出固定順序的 chunks.jsonl。"""
    with open(inventory_path, encoding="utf-8", newline="") as f:
        inv_rows = list(csv.DictReader(f))

    formats = {r["doc_id"]: r.get("format", "") for r in inv_rows}
    snapshots = load_latest_main_snapshots(manifest_path, raw_dir, formats=formats)
    all_chunks: list[Chunk] = []
    doc_counts: dict[str, tuple[int, int]] = {}
    all_issues: list[str] = []

    for row in inv_rows:
        if row.get("priority") != "MVP":
            continue
        doc_id = row["doc_id"]
        if doc_ids is not None and doc_id not in doc_ids:
            continue
        snapshot = snapshots.get(doc_id)
        if snapshot is None:
            all_issues.append(f"{doc_id}: manifest.csv 找不到 kind=main 的快照")
            continue
        if not snapshot.path.exists():
            all_issues.append(f"{doc_id}: 找不到本地快照檔 {snapshot.path}")
            continue
        chunks, del_count, issues = _build_doc_chunks(row, snapshot, parser)
        all_chunks.extend(chunks)
        doc_counts[doc_id] = (len(chunks), del_count)
        all_issues.extend(issues)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        for chunk in all_chunks:
            payload = chunk.model_dump(mode="json", exclude={"refs"})
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    return BuildSummary(
        chunk_count=len(all_chunks),
        doc_counts=doc_counts,
        issues=all_issues,
    )


def main(argv: list[str] | None = None) -> int:
    """命令列入口，支援以 --v0 只建置 6 份骨架法規或以 --doc-ids 指定清單。"""
    argp = argparse.ArgumentParser(description="建置 data/chunks.jsonl")
    argp.add_argument("--inventory", type=Path, default=Path("data/inventory.csv"))
    argp.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    argp.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    argp.add_argument("--output", type=Path, default=Path("data/chunks.jsonl"))
    argp.add_argument("--v0", action="store_true", help="只切 v0 的 6 份法規")
    argp.add_argument("--doc-ids", nargs="+", help="只切指定的 doc_id 清單")
    args = argp.parse_args(argv)

    target_ids: set[str] | None = None
    if args.v0:
        target_ids = set(V0_DOC_IDS)
    elif args.doc_ids:
        target_ids = set(args.doc_ids)

    summary = build_chunks(
        inventory_path=args.inventory,
        manifest_path=args.manifest,
        raw_dir=args.raw_dir,
        output_path=args.output,
        doc_ids=target_ids,
    )
    print(f"已寫出 {summary.chunk_count} 條至 {args.output}（共 {len(summary.doc_counts)} 份法規）")
    for doc_id, (valid, deleted) in summary.doc_counts.items():
        print(f"  {doc_id}: {valid} 有效 / {deleted} 刪除")
    if summary.issues:
        print(f"問題清單（{len(summary.issues)} 筆）：")
        for issue in summary.issues:
            print(f"  - {issue}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
