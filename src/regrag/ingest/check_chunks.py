"""對 data/chunks.jsonl 執行全量一致性檢查。

涵蓋逐條 text 與解析結果一致、chunk_id 唯一、條號連續、篇章歸屬、雜湊一致與應輸出法規齊全。
"""

import argparse
import csv
import hashlib
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from regrag.ingest import load_chunks
from regrag.ingest.build import V0_DOC_IDS
from regrag.ingest.chunker import chunk_text, format_article_key
from regrag.ingest.manifest import load_latest_main_snapshots
from regrag.ingest.parse_pdf import ParsedDocument, parse_pdf
from regrag.schemas import Chunk

_ART_ID_RE = re.compile(r"#art(\d+)(?:-(\d+))?$")
# 不共用切條程式的標題規則，避免同一個錯誤同時通過
_HEADING_RE = re.compile(r"^第[^條篇章]{1,9}([篇章])(?:\s|$)")


def _parse_chunk_num(chunk_id: str) -> tuple[int, int] | None:
    match = _ART_ID_RE.search(chunk_id)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def _bare(text: str) -> str:
    return re.sub(r"\s+", "", text)


def check_sequence(
    doc_id: str,
    emitted_ids: list[str],
    deleted_ids: list[str],
) -> list[str]:
    """檢查單部法規的條號或點號是否從 1 開始連續，已知刪除條不視為缺號。"""
    errors: list[str] = []
    nums: list[tuple[int, int]] = []
    for cid in [*emitted_ids, *deleted_ids]:
        parsed = _parse_chunk_num(cid)
        if parsed is None:
            errors.append(f"{doc_id}: 無法解析條號格式 {cid}")
            continue
        nums.append(parsed)

    if not nums:
        return errors

    nums.sort()
    missing: list[str] = []
    first_num, first_sub = nums[0]
    if first_num > 1:
        missing.extend(str(n) for n in range(1, first_num))
    if first_sub > 0:
        missing.append(str(first_num))
        missing.extend(format_article_key(first_num, s) for s in range(1, first_sub))

    prev_n, prev_s = first_num, first_sub
    for cur_n, cur_s in nums[1:]:
        if cur_n == prev_n:
            if cur_s == prev_s:
                errors.append(f"{doc_id}: 條號重複 {format_article_key(cur_n, cur_s)}")
            elif cur_s > prev_s + 1:
                missing.extend(format_article_key(cur_n, s) for s in range(prev_s + 1, cur_s))
        elif cur_n == prev_n + 1:
            if cur_s > 0:
                missing.append(str(cur_n))
                missing.extend(format_article_key(cur_n, s) for s in range(1, cur_s))
        else:
            missing.extend(str(n) for n in range(prev_n + 1, cur_n))
            if cur_s > 0:
                missing.append(str(cur_n))
                missing.extend(format_article_key(cur_n, s) for s in range(1, cur_s))
        prev_n, prev_s = cur_n, cur_s

    if missing:
        errors.append(f"{doc_id}: 條號跳號，缺少 {', '.join(missing)}")
    return errors


def load_mvp_doc_ids(inventory_path: Path) -> set[str]:
    """讀取盤點表，回傳 priority=MVP 的 doc_id 集合。"""
    with open(inventory_path, encoding="utf-8", newline="") as f:
        return {row["doc_id"] for row in csv.DictReader(f) if row.get("priority") == "MVP"}


def _heading_pattern(article_no: str) -> re.Pattern[str]:
    if article_no.endswith("點"):
        return re.compile(rf"^{article_no[1:-1]}\s*、")
    return re.compile(r"\s*".join(map(re.escape, article_no)) + r"(?=\s|$)")


def _is_heading_of(line: str, chunk: Chunk) -> bool:
    match = _heading_pattern(chunk.article_no).match(line)
    if not match:
        return False
    rest, text = _bare(line[match.end() :]), _bare(chunk.text)
    return rest.startswith(text) or text.startswith(rest)


def check_texts(parsed: ParsedDocument, chunks: list[Chunk]) -> list[str]:
    """比對同一部法規各條的 text 與 parse_pdf + chunk_text 的解析結果，每條最多回報一筆。

    依序檢查：是解析後全文的子字串；去空白後等於接行前原文切出的同一條；
    含換行等於接行後切出的同一條。
    基準與建檔用同一套程式，抓得到手改、舊版殘留與接行漏行，
    抓不到 pypdf 抽字錯誤或頁首頁尾誤刪，這部分靠人工抽樣對照 PDF。
    """
    errors: list[str] = []
    flat_full = _bare(parsed.text)
    doc_id = chunks[0].doc_id
    raw_texts = {a.chunk_id: a.text for a in chunk_text(parsed.raw_text, doc_id).articles}
    final_texts = {a.chunk_id: a.text for a in chunk_text(parsed.text, doc_id).articles}
    for chunk in chunks:
        raw = raw_texts.get(chunk.chunk_id)
        final = final_texts.get(chunk.chunk_id)
        if _bare(chunk.text) not in flat_full:
            errors.append(f"{chunk.chunk_id}: text 不是解析後全文的子字串")
        elif raw is not None and _bare(chunk.text) != _bare(raw):
            errors.append(f"{chunk.chunk_id}: text 與接行前原文的同一條不符")
        elif final is not None and chunk.text != final:
            errors.append(f"{chunk.chunk_id}: text 的換行或空白與解析結果不符")
    return errors


def check_chapters(raw_text: str, chunks: list[Chunk]) -> list[str]:
    """由接行前原文的標題順序推出各條所屬篇章，與 chapter 逐條比對，忽略空白差異。

    chunks 須為同一部法規且依原文順序排列。標題行的內文須與該條開頭相符，
    避免把折行到行首的引用當成標題。
    """
    errors: list[str] = []
    part, chapter = "", ""
    pending = iter(chunks)
    current = next(pending, None)
    for line in (ln.strip() for ln in raw_text.splitlines()):
        if current is None:
            break
        heading = _HEADING_RE.match(line)
        if heading and heading.group(1) == "篇":
            part, chapter = line, ""
        elif heading:
            chapter = line
        elif _is_heading_of(line, current):
            expected = _bare(part + chapter)
            actual = _bare(current.chapter or "")
            if actual != expected:
                errors.append(
                    f"{current.chunk_id}: chapter 應為「{expected or None}」，"
                    f"實際為「{actual or None}」"
                )
            current = next(pending, None)
    if current is not None:
        errors.append(f"{current.chunk_id}: 原文找不到條標題，無法核對此條起的 chapter")
    return errors


def check_chunks(
    chunks_path: Path = Path("data/chunks.jsonl"),
    manifest_path: Path = Path("data/manifest.csv"),
    raw_dir: Path = Path("data/raw"),
    expected_doc_ids: set[str] | None = None,
    parser: Callable[[str | Path], ParsedDocument] = parse_pdf,
) -> list[str]:
    """對 chunks.jsonl 執行全量檢查，回傳錯誤清單（空清單表示全數通過）。"""
    chunks = load_chunks(chunks_path)
    snapshots = load_latest_main_snapshots(manifest_path, raw_dir)
    errors: list[str] = []

    seen_ids: set[str] = set()
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        if chunk.chunk_id in seen_ids:
            errors.append(f"chunk_id 重複：{chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)
        by_doc[chunk.doc_id].append(chunk)

    if expected_doc_ids is not None:
        missing_docs = sorted(expected_doc_ids - set(by_doc))
        if missing_docs:
            errors.append(f"缺少應輸出的法規：{', '.join(missing_docs)}")

    for doc_id, doc_chunks in by_doc.items():
        snapshot = snapshots.get(doc_id)
        if snapshot is None or not snapshot.path.exists():
            errors.append(f"{doc_id}: 找不到對應本地快照，無法驗證原文子字串與刪除條")
            continue

        actual_sha = hashlib.sha256(snapshot.path.read_bytes()).hexdigest()
        if actual_sha != snapshot.sha256:
            errors.append(f"{doc_id}: 本地快照 SHA-256 與 manifest.csv 不符")
        for chunk in doc_chunks:
            if chunk.raw_sha256 != actual_sha:
                errors.append(f"{chunk.chunk_id}: raw_sha256 與快照檔不符")

        parsed = parser(snapshot.path)
        errors.extend(check_texts(parsed, doc_chunks))

        # 以接行前原文切條作為獨立基準，偵測接行造成的漏切（含之N與末條）
        raw_chunked = chunk_text(parsed.raw_text, doc_id)
        expected_ids = [a.chunk_id for a in raw_chunked.articles]
        emitted_ids = [c.chunk_id for c in doc_chunks]
        missing_ids = [cid for cid in expected_ids if cid not in set(emitted_ids)]
        extra_ids = [cid for cid in emitted_ids if cid not in set(expected_ids)]
        if missing_ids:
            errors.append(f"{doc_id}: 漏切條文 {', '.join(missing_ids)}")
        if extra_ids:
            errors.append(f"{doc_id}: 多出非預期條文 {', '.join(extra_ids)}")

        errors.extend(check_sequence(doc_id, emitted_ids, raw_chunked.deleted))
        errors.extend(check_chapters(parsed.raw_text, doc_chunks))

    return errors


def main(argv: list[str] | None = None) -> int:
    """命令列入口，無錯誤回傳 0，有錯誤列出明細並回傳 1。"""
    argp = argparse.ArgumentParser(description="全量檢查 data/chunks.jsonl")
    argp.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    argp.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    argp.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    argp.add_argument("--inventory", type=Path, default=Path("data/inventory.csv"))
    argp.add_argument("--v0", action="store_true", help="檢查是否涵蓋 v0 全部 6 份法規")
    argp.add_argument("--doc-ids", nargs="+", help="檢查是否涵蓋指定的 doc_id 清單")
    args = argp.parse_args(argv)

    if args.v0:
        expected = set(V0_DOC_IDS)
    elif args.doc_ids:
        expected = set(args.doc_ids)
    else:
        expected = load_mvp_doc_ids(args.inventory)

    errors = check_chunks(
        chunks_path=args.chunks,
        manifest_path=args.manifest,
        raw_dir=args.raw_dir,
        expected_doc_ids=expected,
    )
    if errors:
        print(f"檢查失敗，共 {len(errors)} 筆錯誤：")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(
        "全量檢查通過：chunk_id 無重複、雜湊一致、text 與解析結果一致、"
        "條號無漏切且連續、篇章一致、應輸出法規齊全。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
