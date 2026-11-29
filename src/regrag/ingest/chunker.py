"""將法規純文字依條或點切分為條文結構，並追蹤所屬篇名與章名。"""

import re
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Literal

_CN_NUM = r"[一二三四五六七八九十百零〇○]"
_ARABIC_NUM = r"[0-9０-９]"
_SUB_NUM = r"[一二三四五六七八九十百零〇○0-9０-９]"

_DIGITS: dict[str, int] = {
    "〇": 0,
    "○": 0,
    "零": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

# 條標題只在行首辨識，條號後必須接空白或行尾以避開內文引用
_ARTICLE_RE = re.compile(
    rf"^\s*(第(?:\s*{_CN_NUM}(?:\s*{_CN_NUM})*|\s*{_ARABIC_NUM}+(?:[-－]{_ARABIC_NUM}+)?)"
    rf"\s*條(?:\s*之\s*{_SUB_NUM}+)?)(?=\s|$)(.*)$"
)
_ARTICLE_PARTS_RE = re.compile(
    rf"^第\s*({_CN_NUM}+|{_ARABIC_NUM}+)(?:[-－]({_ARABIC_NUM}+))?\s*條(?:之({_SUB_NUM}+))?$"
)

# 點標題只在行首辨識
_POINT_RE = re.compile(r"^\s*([一二三四五六七八九十]+)\s*、(.*)$")

# 篇與章標題只在行首辨識，後方必須接空白或行尾以避開內文引用
_PART_CHAPTER_RE = re.compile(
    rf"^\s*第(?:\s*{_CN_NUM}(?:\s*{_CN_NUM})*|\s*{_ARABIC_NUM}+)\s*([篇章])(?=\s|$)"
)

_DELETED_RE = re.compile(r"[（(]\s*刪\s*除\s*[)）]。?")
_BODY_END_RE = re.compile(r"修\s*[正訂]\s*時\s*亦\s*同\s*。")


@dataclass(frozen=True)
class Article:
    """單一條文或點的切分結果。"""

    chunk_id: str  # 格式為 "{doc_id}#art{n}" 或 "{doc_id}#art{n}-{sub}"
    article_no: str  # 去掉條號內空白的原文寫法，點寫成「第X點」
    text: str  # 條文內容（不含標題），與原文一致，僅去頭尾空白
    chapter: str | None  # "篇名 章名"、篇名、章名，無篇章為 None
    number: int  # 條號或點號的整數部分
    sub: int = 0  # 「之N」或「-N」的整數部分，無支號為 0


@dataclass(frozen=True)
class ChunkResult:
    """整份法規純文字的切分結果。"""

    unit: Literal["條", "點", "無"]  # 偵測到的最上層切分單位
    articles: list[Article]  # 有效條文（已排除僅含「（刪除）」的條）
    deleted: list[str]  # 已刪除條文的 chunk_id 清單
    issues: list[str]  # 跳號、找不到標題或正文結束句等需確認項目


@dataclass
class _Candidate:
    number: int
    sub: int
    article_no: str
    rest: str


@dataclass
class _RawArticle:
    number: int
    sub: int
    article_no: str
    chapter: str | None
    body_lines: list[str] = field(default_factory=list)


def parse_number(text: str) -> int:
    """將中文數字、全形或半形數字轉為整數（例如「一百零一」-> 101）。

    輸入為空或含不支援字元時拋出 ValueError。
    """
    cleaned = re.sub(r"\s+", "", text)
    if not cleaned:
        raise ValueError("數字字串不可為空")
    if cleaned.isdigit():
        return int(cleaned)
    try:
        if not set(cleaned) & {"十", "百"}:
            return int("".join(str(_DIGITS[ch]) for ch in cleaned))
        total = 0
        current = 0
        for ch in cleaned:
            if ch == "百":
                total += (current or 1) * 100
                current = 0
            elif ch == "十":
                total += (current or 1) * 10
                current = 0
            else:
                current = _DIGITS[ch]
        return total + current
    except KeyError as exc:
        raise ValueError(f"無法解析數字：{text!r}") from exc


def format_article_key(number: int, sub: int = 0) -> str:
    """將條號整數與支號組合成 chunk_id 尾端鍵值（例如 (12, 1) -> "12-1"）。"""
    return f"{number}-{sub}" if sub else str(number)


def _match_article(line: str) -> _Candidate | None:
    match = _ARTICLE_RE.match(line)
    if not match:
        return None
    raw_heading = re.sub(r"\s+", "", match.group(1))
    parts = _ARTICLE_PARTS_RE.fullmatch(raw_heading)
    if not parts:
        return None
    number = parse_number(parts.group(1))
    sub_str = parts.group(2) or parts.group(3)
    sub = parse_number(sub_str) if sub_str else 0
    return _Candidate(number=number, sub=sub, article_no=raw_heading, rest=match.group(2).lstrip())


def _match_point(line: str) -> _Candidate | None:
    match = _POINT_RE.match(line)
    if not match:
        return None
    raw_num = match.group(1)
    return _Candidate(
        number=parse_number(raw_num),
        sub=0,
        article_no=f"第{raw_num}點",
        rest=match.group(2).lstrip(),
    )


def _detect_unit(lines: list[str]) -> Literal["條", "點", "無"]:
    for line in lines:
        if _match_article(line):
            return "條"
        if _match_point(line):
            return "點"
    return "無"


def _find_candidates(lines: list[str], unit: Literal["條", "點"]) -> dict[int, _Candidate]:
    matcher = _match_article if unit == "條" else _match_point
    candidates: dict[int, _Candidate] = {}
    for idx, line in enumerate(lines):
        cand = matcher(line)
        if cand is not None:
            candidates[idx] = cand
    return candidates


def _find_body_end(
    lines: list[str],
    candidates: dict[int, _Candidate],
    unit: Literal["條", "點"],
) -> tuple[tuple[int, int] | None, list[str]]:
    """找出正文結束句（行號, 欄位移）與略過紀錄。"""
    if not candidates:
        return None, ["找不到正文結束句（修正時亦同／修訂時亦同）"]

    full_text = "\n".join(lines)
    line_starts: list[int] = []
    offset = 0
    for line in lines:
        line_starts.append(offset)
        offset += len(line) + 1

    cand_indices = sorted(candidates)
    first_cand_line = cand_indices[0]
    issues: list[str] = []

    for match in _BODY_END_RE.finditer(full_text):
        end_pos = match.end()
        end_line = bisect_right(line_starts, end_pos - 1) - 1
        if end_line < first_cand_line:
            continue
        next_pos = bisect_right(cand_indices, end_line)
        if next_pos >= len(cand_indices):
            return (end_line, end_pos - line_starts[end_line]), issues
        next_cand = candidates[cand_indices[next_pos]]
        if (next_cand.number, next_cand.sub) == (1, 0):
            return (end_line, end_pos - line_starts[end_line]), issues
        issues.append(f"正文內出現結束句但後文仍有後續{unit}號（第 {end_line + 1} 行），已略過")

    issues.append("找不到正文結束句（修正時亦同／修訂時亦同）")
    return None, issues


def _format_chapter(part: str | None, chapter: str | None) -> str | None:
    if part and chapter:
        return f"{part} {chapter}"
    return part or chapter


def _has_later_candidate(
    candidates: dict[int, _Candidate],
    after_idx: int,
    target: tuple[int, int],
    stop_at_restart: bool,
) -> bool:
    for idx in sorted(candidates):
        if idx <= after_idx:
            continue
        cand = candidates[idx]
        cur = (cand.number, cand.sub)
        if cur == target:
            return True
        if stop_at_restart and cur == (1, 0):
            return False
    return False


def _is_part_or_chapter(line: str) -> Literal["篇", "章"] | None:
    match = _PART_CHAPTER_RE.match(line)
    if not match:
        return None
    return "篇" if match.group(1) == "篇" else "章"


def _split_articles(
    lines: list[str],
    candidates: dict[int, _Candidate],
    unit: Literal["條", "點"],
    has_body_end: bool,
) -> tuple[list[_RawArticle], list[str]]:
    """依編號接續規則切分條文並追蹤所屬篇名與章名。"""
    raw_articles: list[_RawArticle] = []
    issues: list[str] = []
    current_part: str | None = None
    current_chapter: str | None = None
    last = (0, 0)

    for idx, line in enumerate(lines):
        cand = candidates.get(idx)
        if cand is not None:
            cur = (cand.number, cand.sub)
            is_next = (cur[0] == last[0] + 1 and cur[1] == 0) or (
                cur[0] == last[0] and cur[1] == last[1] + 1
            )
            accepted = False
            if is_next:
                accepted = True
            elif cur <= last:
                issues.append(f"正文內略過非接續候選標題：{cand.article_no}（第 {idx + 1} 行）")
            else:
                expected = (last[0], last[1] + 1) if cur[0] == last[0] else (last[0] + 1, 0)
                if _has_later_candidate(
                    candidates, idx, expected, stop_at_restart=not has_body_end
                ):
                    issues.append(f"正文內略過跳號候選標題：{cand.article_no}（第 {idx + 1} 行）")
                else:
                    accepted = True
                    cur_key = format_article_key(cur[0], cur[1])
                    if last == (0, 0):
                        issues.append(f"{unit}號未從 1 開始：直接出現 {cur_key}")
                    else:
                        last_key = format_article_key(last[0], last[1])
                        issues.append(f"{unit}號跳號：{last_key} 後直接出現 {cur_key}")

            if accepted:
                last = cur
                body_lines = [cand.rest] if cand.rest else []
                raw_articles.append(
                    _RawArticle(
                        number=cand.number,
                        sub=cand.sub,
                        article_no=cand.article_no,
                        chapter=_format_chapter(current_part, current_chapter),
                        body_lines=body_lines,
                    )
                )
            elif raw_articles:
                raw_articles[-1].body_lines.append(line)
        else:
            heading_kind = _is_part_or_chapter(line)
            if heading_kind == "篇":
                current_part = line.strip()
                current_chapter = None  # 換篇時清掉上一篇的章
            elif heading_kind == "章":
                current_chapter = line.strip()
            elif raw_articles:
                raw_articles[-1].body_lines.append(line)

    return raw_articles, issues


def _build_articles(
    raw_articles: list[_RawArticle],
    doc_id: str,
) -> tuple[list[Article], list[str], list[str]]:
    """組裝輸出條文、過濾刪除條並檢查異常內容。"""
    articles: list[Article] = []
    deleted: list[str] = []
    issues: list[str] = []

    for raw in raw_articles:
        body = "\n".join(raw.body_lines).strip()
        key = format_article_key(raw.number, raw.sub)
        chunk_id = f"{doc_id}#art{key}"
        if _DELETED_RE.fullmatch(body):
            deleted.append(chunk_id)
            continue
        if not body:
            issues.append(f"{chunk_id} 條文內容為空")
        elif _DELETED_RE.match(body):
            issues.append(f"{chunk_id} 以「（刪除）」開頭但含其他文字，仍保留為有效條文")
        articles.append(
            Article(
                chunk_id=chunk_id,
                article_no=raw.article_no,
                text=body,
                chapter=raw.chapter,
                number=raw.number,
                sub=raw.sub,
            )
        )

    return articles, deleted, issues


def chunk_text(text: str, doc_id: str) -> ChunkResult:
    """將法規純文字切分為條文清單，回傳含已刪除條號與問題清單的 ChunkResult。

    找不到任何條或點標題時，回傳 unit="無"、空清單並記錄於 issues。
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    unit = _detect_unit(lines)
    if unit == "無":
        return ChunkResult(unit="無", articles=[], deleted=[], issues=["找不到條或點標題，未切分"])

    candidates = _find_candidates(lines, unit)
    body_end, end_issues = _find_body_end(lines, candidates, unit)

    if body_end is not None:
        end_line, end_col = body_end
        active_lines = [*lines[:end_line], lines[end_line][:end_col]]
        active_candidates = _find_candidates(active_lines, unit)
    else:
        active_lines = lines
        active_candidates = candidates

    raw_articles, split_issues = _split_articles(
        active_lines,
        active_candidates,
        unit,
        has_body_end=body_end is not None,
    )
    articles, deleted, build_issues = _build_articles(raw_articles, doc_id)
    return ChunkResult(
        unit=unit,
        articles=articles,
        deleted=deleted,
        issues=[*end_issues, *split_issues, *build_issues],
    )
