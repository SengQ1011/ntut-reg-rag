"""用 pdftotext 另抽一份 PDF 文字，逐條對照 chunks.jsonl 的 text。

check_chunks 的基準與建檔共用 parse_pdf，抓不到 pypdf 抽字錯誤或頁首頁尾誤刪。
這裡改用獨立的抽字工具當基準，只做報表，不當交付前的關卡。
"""

import argparse
import difflib
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from regrag.ingest import load_chunks
from regrag.ingest.check_chunks import _bare
from regrag.ingest.manifest import load_latest_main_snapshots
from regrag.ingest.parse_pdf import has_table_like_lines
from regrag.schemas import Chunk

_ANCHOR_LEN = 12
# pdftotext 可能把條標題排成獨立欄位，插進條文之間；之N 限十九以內，避免吃掉後面的款號
_HEADING_TOKEN_RE = re.compile(
    r"第[〇零一二三四五六七八九十百]+條(?:之(?:十[一二三四五六七八九]?|[一二三四五六七八九]))?"
)
_PAGE_NUMBER_LINE_RE = re.compile(r"^\s*\d+\s*$", re.MULTILINE)

MATCH = "一致"
LAYOUT_ONLY = "只差條標題或頁碼"
TABLE = "表格，需看 PDF"
DIFF = "不一致，需看 PDF"
NOT_FOUND = "找不到對應位置，需看 PDF"
PASSED = (MATCH, LAYOUT_ONLY)


@dataclass(frozen=True)
class SpotResult:
    chunk_id: str
    status: str
    detail: str = ""


def find_pdftotext(override: str | None = None) -> str:
    """回傳 pdftotext 執行檔路徑，找不到時丟 FileNotFoundError。"""
    path = override or shutil.which("pdftotext")
    if not path:
        raise FileNotFoundError(
            "找不到 pdftotext。請安裝 poppler 或 xpdf（Git Bash 內建於 /mingw64/bin），"
            "或用 --pdftotext 指定路徑。"
        )
    return path


def extract_with_pdftotext(pdf_path: Path, exe: str) -> str:
    """用 pdftotext 抽出 PDF 全文，固定以 UTF-8 解碼，避免 Windows 預設 cp950。"""
    result = subprocess.run(
        [exe, "-enc", "UTF-8", str(pdf_path), "-"],
        capture_output=True,
        check=True,
    )
    return result.stdout.decode("utf-8")


def reference_text(pdftotext_output: str) -> str:
    """刪除只有頁碼的行後去空白，作為比對基準。"""
    return _bare(_PAGE_NUMBER_LINE_RE.sub("", pdftotext_output))


def _find_all(text: str, sub: str) -> list[int]:
    return [m.start() for m in re.finditer(re.escape(sub), text)]


def _diff_parts(chunk_bare: str, region: str) -> tuple[list[str], list[str]]:
    """回傳（pdftotext 多出的片段, chunk 多出的片段）。"""
    extra: list[str] = []
    missing: list[str] = []
    matcher = difflib.SequenceMatcher(None, chunk_bare, region, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op in ("insert", "replace"):
            extra.append(region[j1:j2])
        if op in ("delete", "replace"):
            missing.append(chunk_bare[i1:i2])
    return extra, missing


def _layout_only(chunk_bare: str, region: str) -> bool:
    """兩邊都去掉條標題後相同，代表差異只來自 pdftotext 的排版。"""
    return _HEADING_TOKEN_RE.sub("", chunk_bare) == _HEADING_TOKEN_RE.sub("", region)


def _diff_size(extra: list[str], missing: list[str]) -> int:
    return sum(map(len, extra)) + sum(map(len, missing))


def _locate(chunk_bare: str, ref_bare: str) -> tuple[str, list[str], list[str]] | None:
    """用 chunk 開頭與結尾各一段字定位對應區段，回傳（區段, pdftotext 多出, chunk 多出）。

    開頭或結尾的字在全文重複出現時，優先取只差條標題的區段，否則取差異最少的區段。
    """
    head, tail = chunk_bare[:_ANCHOR_LEN], chunk_bare[-_ANCHOR_LEN:]
    max_len = 2 * len(chunk_bare) + 100
    tails = _find_all(ref_bare, tail)
    best: tuple[int, str, list[str], list[str]] | None = None
    for start in _find_all(ref_bare, head):
        for end in tails:
            region = ref_bare[start : end + len(tail)]
            if end < start or len(region) > max_len:
                continue
            if _layout_only(chunk_bare, region):
                return region, [], []
            extra, missing = _diff_parts(chunk_bare, region)
            size = _diff_size(extra, missing)
            if best is None or size < best[0]:
                best = (size, region, extra, missing)
    return (best[1], best[2], best[3]) if best else None


def compare_chunk(chunk: Chunk, ref_bare: str) -> SpotResult:
    """以去空白後的文字比對單一 chunk，不做 Unicode 正規化。"""
    chunk_bare = _bare(chunk.text)
    if chunk_bare in ref_bare:
        return SpotResult(chunk.chunk_id, MATCH)

    located = _locate(chunk_bare, ref_bare)
    if located is None:
        status = TABLE if has_table_like_lines(chunk.text) else NOT_FOUND
        return SpotResult(chunk.chunk_id, status)

    region, extra, missing = located
    if _layout_only(chunk_bare, region):
        return SpotResult(chunk.chunk_id, LAYOUT_ONLY)
    detail = f"pdftotext 多出 {extra}；chunk 多出 {missing}"
    status = TABLE if has_table_like_lines(chunk.text) else DIFF
    return SpotResult(chunk.chunk_id, status, detail)


def spot_check(
    chunks: list[Chunk],
    pdf_paths: dict[str, Path],
    extractor: Callable[[Path], str],
) -> tuple[list[SpotResult], list[str]]:
    """逐條比對，回傳（比對結果, 略過的 doc_id）。非 PDF 快照略過。"""
    results: list[SpotResult] = []
    skipped: list[str] = []
    by_doc: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_id, []).append(chunk)

    for doc_id, doc_chunks in by_doc.items():
        path = pdf_paths.get(doc_id)
        if path is None or path.suffix.lower() != ".pdf" or not path.exists():
            skipped.append(doc_id)
            continue
        ref_bare = reference_text(extractor(path))
        results.extend(compare_chunk(chunk, ref_bare) for chunk in doc_chunks)
    return results, skipped


def main(argv: list[str] | None = None) -> int:
    """命令列入口。全數一致回傳 0；有需人工確認的項目回傳 1。"""
    parser = argparse.ArgumentParser(description="用 pdftotext 對照 chunks.jsonl 的 text。")
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--doc-ids", nargs="+", help="只檢查這些 doc_id")
    parser.add_argument("--pdftotext", help="pdftotext 執行檔路徑")
    args = parser.parse_args(argv)

    try:
        exe = find_pdftotext(args.pdftotext)
    except FileNotFoundError as err:
        print(err)
        return 2

    chunks = load_chunks(args.chunks)
    if args.doc_ids:
        wanted = set(args.doc_ids)
        chunks = [c for c in chunks if c.doc_id in wanted]
    snapshots = load_latest_main_snapshots(args.manifest, args.raw_dir)
    pdf_paths = {doc_id: snap.path for doc_id, snap in snapshots.items()}

    results, skipped = spot_check(chunks, pdf_paths, lambda p: extract_with_pdftotext(p, exe))

    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    print("、".join(f"{status} {n} 條" for status, n in counts.items()) or "沒有可比對的條文")
    if skipped:
        print(f"略過（非 PDF 或找不到快照）：{', '.join(skipped)}")

    pending = [r for r in results if r.status not in PASSED]
    for r in pending:
        print(f"  - [{r.status}] {r.chunk_id} {r.detail}".rstrip())
    if pending:
        print(f"共 {len(pending)} 條需人工對照 PDF 確認。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
