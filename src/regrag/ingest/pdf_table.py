"""依 PDF 表格框線還原表格列，只決定換行與空白的位置，不改動文字。"""

import re
from bisect import bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pypdf import PageObject

_RULE_THICKNESS = 1.5  # 框線的最大粗細，單位為 PDF 點
_MIN_RULE_LENGTH = 5.0  # 短於此長度的細矩形不算框線
_TOLERANCE = 2.0  # 座標相差在此範圍內視為同一條線
_FULL_WIDTH_RATIO = 0.95  # 橫線涵蓋表格寬度達此比例才是列的分界


@dataclass(frozen=True)
class TableRow:
    """框線推出的一列表格。"""

    cells: tuple[str, ...]  # 由左到右的非空儲存格，文字已去除空白
    mergeable: bool = True  # 列內有部分橫線（合併格）時為 False，不併成一行


@dataclass(frozen=True)
class Rect:
    """頁面上的矩形，用來表示細長的框線。"""

    x: float  # 左緣
    y: float  # 下緣
    width: float  # 寬度，不為負
    height: float  # 高度，不為負


@dataclass(frozen=True)
class Fragment:
    """抽字過程回報的一段文字與起點座標。"""

    x: float  # 起點橫座標
    y: float  # 基線縱座標
    text: str  # 原始文字


@dataclass(frozen=True)
class _Segment:
    pos: float  # 橫線的 y 或直線的 x
    start: float
    end: float


@dataclass(frozen=True)
class _Table:
    separators: list[float]  # 列分界的 y，由上到下
    partial_rules: list[float]  # 未橫跨整張表的橫線 y
    columns: list[float]  # 直線的 x，由左到右


def _cluster(values: Iterable[float]) -> list[float]:
    merged: list[float] = []
    for value in sorted(values):
        if not merged or value - merged[-1] > _TOLERANCE:
            merged.append(value)
    return merged


def _split_rules(rects: list[Rect]) -> tuple[list[_Segment], list[_Segment]]:
    horizontal: list[_Segment] = []
    vertical: list[_Segment] = []
    for r in rects:
        if r.height <= _RULE_THICKNESS and r.width >= _MIN_RULE_LENGTH:
            horizontal.append(_Segment(r.y, r.x, r.x + r.width))
        elif r.width <= _RULE_THICKNESS and r.height >= _MIN_RULE_LENGTH:
            vertical.append(_Segment(r.x, r.y, r.y + r.height))
    return horizontal, vertical


def _covered_length(segments: list[_Segment]) -> float:
    total = 0.0
    reached = float("-inf")
    for seg in sorted(segments, key=lambda s: s.start):
        total += max(0.0, seg.end - max(seg.start, reached))
        reached = max(reached, seg.end)
    return total


def _group_by_table(horizontal: list[_Segment], vertical: list[_Segment]) -> list[list[float]]:
    # 相鄰橫線之間有直線貫穿才屬於同一張表
    groups: list[list[float]] = []
    for y in reversed(_cluster(seg.pos for seg in horizontal)):
        if groups:
            middle = (groups[-1][-1] + y) / 2
            if any(v.start <= middle <= v.end for v in vertical):
                groups[-1].append(y)
                continue
        groups.append([y])
    return [g for g in groups if len(g) >= 2]


def _find_tables(rects: list[Rect]) -> list[_Table]:
    horizontal, vertical = _split_rules(rects)
    tables: list[_Table] = []
    for ys in _group_by_table(horizontal, vertical):
        columns = _cluster(v.pos for v in vertical if v.start < ys[0] and v.end > ys[-1])
        if len(columns) < 3:
            continue  # 單欄外框不是表格
        full = (columns[-1] - columns[0]) * _FULL_WIDTH_RATIO
        separators = [
            y
            for y in ys
            if _covered_length([h for h in horizontal if abs(h.pos - y) <= _TOLERANCE]) >= full
        ]
        partial = [y for y in ys if y not in separators]
        tables.append(_Table(separators, partial, columns))
    return tables


def find_table_rows(rects: list[Rect], fragments: list[Fragment]) -> list[TableRow]:
    """由框線與文字座標找出表格列，依由上到下的順序回傳，只含兩格以上有文字的列。"""
    rows: list[TableRow] = []
    for table in _find_tables(rects):
        for top, bottom in zip(table.separators, table.separators[1:], strict=False):
            cells = [""] * (len(table.columns) + 1)
            for frag in fragments:
                if bottom < frag.y < top:
                    column = bisect_right(table.columns, frag.x + _TOLERANCE)
                    cells[column] += re.sub(r"\s+", "", frag.text)
            # 首尾兩格在框線外，有文字表示框線與文字重疊而不可靠
            inside = tuple(cell for cell in cells[1:-1] if cell)
            if len(inside) >= 2 and not cells[0] and not cells[-1]:
                has_partial = any(bottom < y < top for y in table.partial_rules)
                rows.append(TableRow(inside, mergeable=not has_partial))
    return rows


def extract_table_rows(page: PageObject) -> list[TableRow]:
    """讀取一頁的矩形框線與文字座標，回傳其中的表格列。"""
    rects: list[Rect] = []
    fragments: list[Fragment] = []

    def on_operand(operator: bytes, operands: list[Any], cm: list[float], _tm: list[float]) -> None:
        if operator != b"re":
            return
        x, y, width, height = (float(v) for v in operands)
        x, y = x * cm[0] + cm[4], y * cm[3] + cm[5]
        width, height = width * cm[0], height * cm[3]
        rects.append(Rect(min(x, x + width), min(y, y + height), abs(width), abs(height)))

    def on_text(text: str, cm: list[float], tm: list[float], _font: object, _size: float) -> None:
        if text.strip():
            x, y = tm[4] * cm[0] + cm[4], tm[5] * cm[3] + cm[5]
            fragments.append(Fragment(x, y, text))

    page.extract_text(visitor_operand_before=on_operand, visitor_text=on_text)
    return find_table_rows(rects, fragments)


def find_unmerged_rows(rows: list[TableRow], text: str) -> list[TableRow]:
    """回傳沒有在 text 中自成一行的表格列。"""
    bare_lines = {re.sub(r"\s+", "", line) for line in text.split("\n")}
    return [row for row in rows if "".join(row.cells) not in bare_lines]


def select_rows_in_text(rows: list[TableRow], text: str) -> list[TableRow]:
    """回傳所有儲存格文字都出現在 text 中的表格列。"""
    bare = re.sub(r"\s+", "", text)
    return [row for row in rows if all(cell in bare for cell in row.cells)]


def merge_table_rows(
    page: str,
    rows: list[TableRow],
    join_wrapped: Callable[[str, str], str],
    keeps_newline: Callable[[str, str], bool],
) -> tuple[str, list[str]]:
    """把頁面文字中屬於同一表格列的連續行併成一行，回傳新頁面與併好的列。

    跨行的儲存格之間補一個空格，儲存格內的換行交給 join_wrapped 接回。
    文字順序與框線推出的列不符、列內有合併格，或 keeps_newline 判定
    前後兩行之間的換行要保留時，保持原樣。
    """
    lines = [ln.strip() for ln in page.split("\n") if ln.strip()]
    bare = [re.sub(r"\s+", "", ln) for ln in lines]
    queue = [row for row in rows if row.mergeable]
    out: list[str] = []
    merged: list[str] = []
    idx = 0
    while idx < len(lines):
        row, end = _match_any_row(bare, idx, queue)
        if row is not None:
            queue.remove(row)
        pairs = zip(lines[idx:end], lines[idx + 1 : end], strict=False)
        if row is None or any(keeps_newline(a, b) for a, b in pairs):
            out.append(lines[idx])
            idx += 1
            continue
        line = _join_row(lines[idx:end], row, join_wrapped)
        out.append(line)
        merged.append(line)
        idx = end
    return "\n".join(out), merged


def _match_any_row(
    bare: list[str], start: int, rows: list[TableRow]
) -> tuple[TableRow | None, int]:
    for row in rows:
        end = _match_row(bare, start, row)
        if end is not None:
            return row, end
    return None, start


def _match_row(bare: list[str], start: int, row: TableRow) -> int | None:
    target = "".join(row.cells)
    joined = ""
    for end in range(start, len(bare)):
        joined += bare[end]
        if joined == target:
            return end + 1
        if not target.startswith(joined):
            return None
    return None


def _join_row(lines: list[str], row: TableRow, join_wrapped: Callable[[str, str], str]) -> str:
    boundaries: set[int] = set()
    total = 0
    for cell in row.cells:
        total += len(cell)
        boundaries.add(total)

    result = lines[0]
    for line in lines[1:]:
        at_boundary = len(re.sub(r"\s+", "", result)) in boundaries
        result = f"{result} {line}" if at_boundary else join_wrapped(result, line)
    return result
