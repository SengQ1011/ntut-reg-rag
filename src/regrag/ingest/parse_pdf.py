"""從文字型 PDF 抽取純文字，去除頁碼頁首頁尾、接回排版換行並抽取沿革日期。"""

import re
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from pypdf import PdfReader

from regrag.ingest.chunker import BODY_END_RE, parse_number
from regrag.ingest.pdf_table import (
    TableRow,
    extract_table_rows,
    find_unmerged_rows,
    merge_table_rows,
)

_PAGE_NUM_RE = re.compile(
    r"^(?:"
    r"\d+"
    r"|[-－—]\s*\d+\s*[-－—]"
    r"|(?:修訂歷程\s*)?第\s*\d+\s*頁(?:\s*/\s*共?\s*\d+\s*頁)?"
    r"|\d+\s*/\s*\d+"
    r")$"
)

_CN_NUM_SPACED = r"(?:\s*[一二三四五六七八九十百零〇○])+"

# 保留換行的下一行開頭：條、點、篇章標題與常見項款編號
_KEEP_NEXT_RE = re.compile(
    rf"^(?:"
    rf"第(?:{_CN_NUM_SPACED}|\s*[0-9０-９]+(?:[-－][0-9０-９]+)?)"
    rf"\s*條(?:\s*之\s*[一二三四五六七八九十百零〇○0-9０-９]+)?(?=\s|$)"
    rf"|第(?:{_CN_NUM_SPACED}|\s*[0-9０-９]+)\s*[篇章](?=\s|$)"
    rf"|[一二三四五六七八九十]+、"
    rf"|[（(][一二三四五六七八九十]+[)）]"
    rf"|[0-9０-９]+(?:[.．](?![0-9０-９])|、)"
    rf")"
)

# 獨立的篇章標題行，後方保留換行以免內文黏上標題
_STANDALONE_HEADING_RE = re.compile(rf"^第(?:{_CN_NUM_SPACED}|\s*[0-9０-９]+)\s*[篇章](?:\s+.*)?$")

_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")

_BODY_START_RE = re.compile(r"(?m)^\s*(?:第\s*[一1]\s*條|一\s*、|壹)")
_DATE_NUM = r"[0-9０-９]{1,3}|[元一二三四五六七八九十百零]{1,7}"
_ROC_DATE_RE = re.compile(rf"({_DATE_NUM})[年.]({_DATE_NUM})[月年.]({_DATE_NUM})日?")
_APPROVAL_RE = re.compile(r".{0,12}(?:教育部|臺|台|科[技會]部?)?.{0,20}(?:字第|函)")
_CROSS_ARTICLE_APPLIES_RE = re.compile(
    r"第[一二三四五六七八九十百零〇○0-9０-９]+條[^。條]{0,20}\d{2,3}\s*學年度[^。]{0,15}適用"
)
_TABLE_ROW_RE = re.compile(r"^\S+(?:\s+\S+)*\s+\d+(?:\s+\S.*)?$")

_SHORT_LINE_RATIO = 0.85
_TRAILING_SPACE_ENDINGS = ("。", "：", ")", "）")


@dataclass(frozen=True)
class ParsedDocument:
    """單份 PDF 解析結果。"""

    text: str  # 去除頁碼頁首頁尾、接回排版換行並還原表格列後的純文字
    raw_text: str  # 去除頁碼頁首頁尾、接行前的純文字，供驗證基準與表格偵測用
    amended_date: date | None  # 沿革中最後一筆會議通過日期，無則為 None
    issues: list[str]  # 跨行連字號等需人工確認的紀錄
    unmerged_rows: list[TableRow] = field(default_factory=list)  # 未能併成一行的表格列


def extract_pages(reader: PdfReader) -> list[str]:
    """從文字型 PDF 逐頁抽出純文字。"""
    return [page.extract_text() or "" for page in reader.pages]


def _is_page_number(line: str) -> bool:
    return bool(_PAGE_NUM_RE.fullmatch(line.strip()))


def _display_width(text: str) -> int:
    """計算字串顯示寬度，全形與寬字元計 2，其餘計 1。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def strip_page_artifacts(pages: list[str]) -> list[str]:
    """去除每頁頭尾的獨立頁碼，以及跨多頁重複出現的頁首與頁尾。"""
    # 先去除每頁頭尾的空行與獨立頁碼，再偵測跨頁重複的頁首頁尾
    trimmed: list[list[str]] = []
    for page in pages:
        lines = page.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        start = 0
        while start < len(lines) and (not lines[start].strip() or _is_page_number(lines[start])):
            start += 1
        end = len(lines)
        while end > start and (not lines[end - 1].strip() or _is_page_number(lines[end - 1])):
            end -= 1
        trimmed.append(lines[start:end])

    common_header: str | None = None
    common_footer: str | None = None
    if len(trimmed) >= 3:
        firsts = [lines[0].strip() for lines in trimmed if lines]
        lasts = [lines[-1].strip() for lines in trimmed if lines]
        threshold = len(trimmed) / 2
        if firsts:
            top_h, top_h_cnt = Counter(firsts).most_common(1)[0]
            if top_h_cnt > threshold:
                common_header = top_h
        if lasts:
            top_f, top_f_cnt = Counter(lasts).most_common(1)[0]
            if top_f_cnt > threshold:
                common_footer = top_f

    cleaned_pages: list[str] = []
    for lines in trimmed:
        start = 0
        while start < len(lines) and (
            not lines[start].strip()
            or lines[start].strip() == common_header
            or _is_page_number(lines[start])
        ):
            start += 1
        end = len(lines)
        while end > start and (
            not lines[end - 1].strip()
            or lines[end - 1].strip() == common_footer
            or _is_page_number(lines[end - 1])
        ):
            end -= 1
        cleaned_pages.append("\n".join(lines[start:end]))

    return cleaned_pages


def _should_keep_newline(
    prev_phys: str,
    next_line: str,
    page_width: int,
    prev_has_trailing_space: bool,
) -> bool:
    if _KEEP_NEXT_RE.match(next_line):
        return True
    if _STANDALONE_HEADING_RE.match(prev_phys):
        return True
    if prev_has_trailing_space and prev_phys.endswith(_TRAILING_SPACE_ENDINGS):
        return True
    if prev_phys.endswith(("。", "：")) and page_width > 0:
        if _display_width(prev_phys) < page_width * _SHORT_LINE_RATIO:
            return True
    return False


def _align_trailing_flags(
    merged_lines: list[str], raw_pairs: list[tuple[str, bool]]
) -> list[tuple[str, bool]]:
    """將表格併列後的各行對齊回併列前的行尾空白旗標。

    merged_lines 須由 raw_pairs 的文字依原序併列而成且不改動非空白字元；
    回傳與 merged_lines 等長的 (文字, 是否有行尾空白) 清單，
    併列產生的表格列旗標固定為 False。
    """
    aligned: list[tuple[str, bool]] = []
    pos = 0
    for ln in merged_lines:
        if pos < len(raw_pairs) and raw_pairs[pos][0] == ln:
            aligned.append(raw_pairs[pos])
            pos += 1
            continue
        target_len = len(re.sub(r"\s+", "", ln))
        consumed = 0
        while pos < len(raw_pairs) and consumed < target_len:
            consumed += len(re.sub(r"\s+", "", raw_pairs[pos][0]))
            pos += 1
        aligned.append((ln, False))
    return aligned


def _keeps_newline_in_row(prev: str, next_line: str) -> bool:
    # 儲存格沒有可比對的行寬，以句尾標點當作項的結尾
    return bool(_KEEP_NEXT_RE.match(next_line)) or prev.endswith(("。", "："))


def _join_wrapped_lines(prev_line: str, next_line: str, issues: list[str]) -> str:
    # 換行前為英文字母後的連字號且下一行接英文字母時，記錄問題不自行斷字
    if (
        len(prev_line) >= 2
        and prev_line.endswith("-")
        and _ASCII_ALPHA_RE.fullmatch(prev_line[-2])
        and _ASCII_ALPHA_RE.fullmatch(next_line[0])
    ):
        issues.append(f"跨行連字號需人工確認：{prev_line[-15:]} / {next_line[:15]}")
        return prev_line + next_line

    if _ASCII_ALNUM_RE.fullmatch(prev_line[-1]) and _ASCII_ALNUM_RE.fullmatch(next_line[0]):
        return f"{prev_line} {next_line}"
    return prev_line + next_line


def reflow_pages(
    pages: list[str], table_rows: list[list[TableRow]] | None = None
) -> tuple[str, list[str]]:
    """將去頁碼後的各頁文字接回排版換行，保留項款與表格列的換行，並回傳問題紀錄。

    table_rows 為逐頁的表格列，頁序須與 pages 相同；None 表示沒有表格。
    """
    issues: list[str] = []
    row_lines: set[str] = set()
    tagged_lines: list[tuple[str, int, bool]] = []
    for idx, page in enumerate(pages):
        # 在 strip 前保留行尾空白訊號，供項結尾判斷使用
        raw_pairs = [
            (ln.strip(), len(ln) > len(ln.rstrip())) for ln in page.split("\n") if ln.strip()
        ]
        if not raw_pairs:
            continue
        # 行寬取併列前的實體行，避免併好的表格列撐大行寬
        page_width = max(_display_width(ln) for ln, _ in raw_pairs)
        if table_rows and table_rows[idx]:
            page, merged = merge_table_rows(
                page,
                table_rows[idx],
                lambda a, b: _join_wrapped_lines(a, b, issues),
                _keeps_newline_in_row,
            )
            row_lines.update(merged)
            raw_pairs = _align_trailing_flags(page.split("\n"), raw_pairs)
        for ln, has_trailing in raw_pairs:
            tagged_lines.append((ln, page_width, has_trailing))

    if not tagged_lines:
        return "", []

    out_lines: list[str] = [tagged_lines[0][0]]
    prev_phys, prev_width, prev_trailing = tagged_lines[0]
    in_body = bool(_BODY_START_RE.match(prev_phys))

    for line, page_width, has_trailing in tagged_lines[1:]:
        if not in_body and _BODY_START_RE.match(line):
            in_body = True
            out_lines.append(line)
            prev_phys, prev_width, prev_trailing = line, page_width, has_trailing
            continue

        # 正文開始前的標題與沿革保留換行
        if not in_body:
            out_lines.append(line)
            prev_phys, prev_width, prev_trailing = line, page_width, has_trailing
            continue

        is_row_edge = prev_phys in row_lines or line in row_lines
        if is_row_edge or _should_keep_newline(prev_phys, line, prev_width, prev_trailing):
            out_lines.append(line)
        else:
            out_lines[-1] = _join_wrapped_lines(out_lines[-1], line, issues)
        prev_phys, prev_width, prev_trailing = line, page_width, has_trailing

    return "\n".join(out_lines), issues


def _parse_roc_part(token: str) -> int:
    return 1 if token == "元" else parse_number(token)


def _extract_dates_from_segment(segment: str) -> list[date]:
    flat = re.sub(r"\s+", "", segment)
    matches = list(_ROC_DATE_RE.finditer(flat))
    found: list[date] = []
    for i, match in enumerate(matches):
        next_start = matches[i + 1].start() if i + 1 < len(matches) else match.end() + 60
        after = flat[match.end() : next_start]
        if "會" not in after or _APPROVAL_RE.match(after):
            continue
        year, month, day = (_parse_roc_part(g) for g in match.groups())
        try:
            found.append(date(year + 1911, month, day))
        except ValueError:
            warnings.warn(f"日期不存在，略過：{year + 1911}-{month}-{day}", stacklevel=2)
    return found


def extract_amended_date(text: str) -> date | None:
    """從文首與文末沿革找出最後一筆會議通過日期，不採備查或核定函日期。"""
    start = _BODY_START_RE.search(text)
    head = text[: start.start()] if start else text[:1500]
    found = _extract_dates_from_segment(head)

    end_matches = list(BODY_END_RE.finditer(text))
    if end_matches:
        tail = text[end_matches[0].end() :]
        if tail.strip():
            found.extend(_extract_dates_from_segment(tail))

    return max(found, default=None)


def resolve_applies_to(inventory_applies_to: str) -> str | None:
    """依盤點表的整部適用學年度回傳 applies_to，空白則回傳 None。"""
    cleaned = inventory_applies_to.strip()
    return cleaned or None


def find_cross_article_applies_to(text: str) -> list[str]:
    """檢查條文是否以附則跨條指定其他條的適用學年度，供記錄於問題清單。"""
    flat = re.sub(r"\s+", "", text)
    return [m.group(0) for m in _CROSS_ARTICLE_APPLIES_RE.finditer(flat)]


def has_table_like_lines(raw_article_text: str) -> bool:
    """判斷接行前的條文是否夾帶多列空白分隔的數字表格列。"""
    hits = 0
    for line in raw_article_text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.endswith(("。", "；", "：")):
            continue
        if _TABLE_ROW_RE.match(stripped):
            hits += 1
            if hits >= 3:
                return True
    return False


def parse_pdf(pdf_path: str | Path) -> ParsedDocument:
    """解析文字型 PDF，回傳純文字、接行前原文、修正日期、問題清單與未併的表格列。"""
    reader = PdfReader(str(pdf_path))
    cleaned_pages = strip_page_artifacts(extract_pages(reader))
    table_rows = [extract_table_rows(page) for page in reader.pages]
    raw_text = "\n".join(p for p in cleaned_pages if p)
    text, issues = reflow_pages(cleaned_pages, table_rows)
    amended = extract_amended_date(text)
    all_rows = [row for rows in table_rows for row in rows]
    return ParsedDocument(
        text=text,
        raw_text=raw_text,
        amended_date=amended,
        issues=issues,
        unmerged_rows=find_unmerged_rows(all_rows, text),
    )
