"""對 data/chunks.jsonl 執行全量一致性檢查：原文子字串、chunk_id 唯一、條號連續與雜湊一致。"""

import argparse
import hashlib
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from regrag.ingest import load_chunks
from regrag.ingest.build import V0_DOC_IDS, load_latest_main_snapshots
from regrag.ingest.chunker import chunk_text, format_article_key
from regrag.ingest.parse_pdf import ParsedDocument, parse_pdf
from regrag.schemas import Chunk

_ART_ID_RE = re.compile(r"#art(\d+)(?:-(\d+))?$")


def _parse_chunk_num(chunk_id: str) -> tuple[int, int] | None:
    match = _ART_ID_RE.search(chunk_id)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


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
        flat_full = re.sub(r"\s+", "", parsed.text)
        for chunk in doc_chunks:
            flat_chunk = re.sub(r"\s+", "", chunk.text)
            if flat_chunk not in flat_full:
                errors.append(f"{chunk.chunk_id}: text 不是解析後全文的子字串")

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

    return errors


def main(argv: list[str] | None = None) -> int:
    """命令列入口，無錯誤回傳 0，有錯誤列出明細並回傳 1。"""
    argp = argparse.ArgumentParser(description="全量檢查 data/chunks.jsonl")
    argp.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    argp.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    argp.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    argp.add_argument("--v0", action="store_true", help="檢查是否涵蓋 v0 全部 6 份法規")
    argp.add_argument("--doc-ids", nargs="+", help="檢查是否涵蓋指定的 doc_id 清單")
    args = argp.parse_args(argv)

    expected: set[str] | None = None
    if args.v0:
        expected = set(V0_DOC_IDS)
    elif args.doc_ids:
        expected = set(args.doc_ids)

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
    print("全量檢查通過：chunk_id 無重複、雜湊一致、全數為原文子字串、條號無漏切且連續。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
