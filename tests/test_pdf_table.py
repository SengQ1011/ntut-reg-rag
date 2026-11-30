"""測試 regrag.ingest.pdf_table 的框線還原、併列與 PDF 讀取，以及 parse_pdf 的表格列換行。"""

import re
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from regrag.ingest.parse_pdf import parse_pdf, reflow_pages
from regrag.ingest.pdf_table import (
    Fragment,
    Rect,
    TableRow,
    extract_table_rows,
    find_table_rows,
    find_unmerged_rows,
    merge_table_rows,
    select_rows_in_text,
)


def _grid(xs: list[float], ys: list[float]) -> list[Rect]:
    """產生完整格線，xs 由左到右，ys 由上到下，逐格畫線。"""
    rects = [Rect(x1, y, x2 - x1, 0.5) for y in ys for x1, x2 in zip(xs, xs[1:], strict=False)]
    rects += [Rect(x, y2, 0.5, y1 - y2) for x in xs for y1, y2 in zip(ys, ys[1:], strict=False)]
    return rects


def _plain_join(a: str, b: str) -> str:
    return a + b


def _never(_a: str, _b: str) -> bool:
    return False


def test_find_table_rows_groups_wrapped_cell_by_rules() -> None:
    rects = _grid([80, 300, 360], [700, 680, 640])
    fragments = [
        Fragment(200, 720, "表格上方的內文"),
        Fragment(90, 686, "假想證明"),
        Fragment(310, 686, "20"),
        Fragment(90, 666, "假想影本加蓋鋼"),
        Fragment(90, 648, "印(不含影本)"),
        Fragment(310, 657, "10"),
        Fragment(90, 600, "表格下方的內文"),
    ]
    assert find_table_rows(rects, fragments) == [
        TableRow(("假想證明", "20")),
        TableRow(("假想影本加蓋鋼印(不含影本)", "10")),
    ]


def test_find_table_rows_ignores_text_frame_and_single_rule() -> None:
    inside = [Fragment(90, 690, "框內文字")]
    assert find_table_rows(_grid([80, 300], [700, 680]), inside) == []
    assert find_table_rows([Rect(80, 700, 200, 0.5)], inside) == []
    assert find_table_rows([], inside) == []


def test_find_table_rows_marks_merged_cell_row_unmergeable() -> None:
    # 左欄跨兩列合併，中間橫線只畫在右欄，併成一行會失去右欄的列對應
    rects = _grid([80, 300, 360], [700, 660]) + [Rect(300, 680, 60, 0.5)]
    fragments = [
        Fragment(90, 680.5, "合併格"),
        Fragment(310, 686, "甲"),
        Fragment(310, 666, "乙"),
    ]
    assert find_table_rows(rects, fragments) == [TableRow(("合併格", "甲乙"), mergeable=False)]


def test_find_table_rows_separates_two_tables_on_one_page() -> None:
    rects = _grid([80, 300, 360], [700, 680]) + _grid([80, 300, 360], [600, 580])
    fragments = [
        Fragment(90, 690, "上表"),
        Fragment(310, 690, "1"),
        Fragment(90, 640, "兩表之間"),
        Fragment(310, 640, "9"),
        Fragment(90, 590, "下表"),
        Fragment(310, 590, "2"),
    ]
    assert find_table_rows(rects, fragments) == [
        TableRow(("上表", "1")),
        TableRow(("下表", "2")),
    ]


def test_merge_table_rows_joins_cells_with_space_and_keeps_text() -> None:
    rows: list[TableRow] = [
        TableRow(("假想證明", "20")),
        TableRow(("假想影本加蓋鋼印(不含影本)", "10")),
    ]
    page = "如下：\n假想證明 20 \n假想影本加蓋鋼\n印(不含影本) \n10 \n二、後文。"
    text, merged = merge_table_rows(page, rows, _plain_join, _never)

    assert merged == ["假想證明 20", "假想影本加蓋鋼印(不含影本) 10"]
    assert text == "如下：\n假想證明 20\n假想影本加蓋鋼印(不含影本) 10\n二、後文。"
    assert re.sub(r"\s", "", text) == re.sub(r"\s", "", page)


def test_merge_table_rows_keeps_lines_when_order_differs() -> None:
    page = "20\n假想證明\n後文。"
    rows = [TableRow(("假想證明", "20"))]
    assert merge_table_rows(page, rows, _plain_join, _never) == (page, [])
    assert find_unmerged_rows(rows, page) == rows
    assert find_unmerged_rows(rows, "前文\n假想證明 20\n後文") == []


def test_merge_table_rows_keeps_lines_of_merged_cell_row() -> None:
    page = "合併格\n20\n10"
    rows = [TableRow(("合併格", "2010"), mergeable=False)]
    assert merge_table_rows(page, rows, _plain_join, _never) == (page, [])


def test_reflow_pages_keeps_item_newlines_inside_cell() -> None:
    page = "一、處理方式如下：\n處分 一、申誡；\n二、小過。\n說明 甲說明。\n乙說明。"
    rows = [TableRow(("處分", "一、申誡；二、小過。")), TableRow(("說明", "甲說明。乙說明。"))]
    text, _ = reflow_pages([page], [rows])
    assert "處分 一、申誡；\n二、小過。" in text
    assert "甲說明。乙說明。" not in text
    assert find_unmerged_rows(rows, text) == rows


def test_select_rows_in_text_ignores_rows_outside_article() -> None:
    inside, outside = TableRow(("處分", "申誡")), TableRow(("附表", "申誡"))
    assert select_rows_in_text([inside, outside], "處 分如下\n申誡") == [inside]


def test_reflow_pages_keeps_table_row_newlines_without_changing_prose_width() -> None:
    page = "一、本標準所指收費如下：\n證件名稱 元/份\n假想證明\n20\n二、申請時應繳費並\n出示證件。"
    rows: list[TableRow] = [TableRow(("證件名稱", "元/份")), TableRow(("假想證明", "20"))]

    text, issues = reflow_pages([page], [rows])
    assert issues == []
    assert text == (
        "一、本標準所指收費如下：\n證件名稱 元/份\n假想證明 20\n二、申請時應繳費並出示證件。"
    )
    # 沒有框線資訊時維持接行
    assert "證件名稱 元/份假想證明20" in reflow_pages([page])[0]


def test_reflow_pages_row_does_not_widen_page_width() -> None:
    # 併好的列比滿行的內文長，滿行內文仍要接回下一行
    page = (
        "一、申請人應依下列所有規定。\n並備妥文件後提出。\n假想很長的證明名稱\n補充說明的文字\n20"
    )
    rows: list[TableRow] = [TableRow(("假想很長的證明名稱補充說明的文字", "20"))]
    text, _ = reflow_pages([page], [rows])
    assert text == (
        "一、申請人應依下列所有規定。並備妥文件後提出。\n假想很長的證明名稱補充說明的文字 20"
    )


def _write_table_pdf(path: Path) -> None:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    ops = [f"{r.x} {r.y} {r.width} {r.height} re f" for r in _grid([70, 300, 400], [700, 680, 640])]
    texts = [(75, 720, "Fees"), (75, 686, "Copy"), (305, 686, "20")]
    texts += [(75, 666, "Sealed"), (75, 648, "copy"), (305, 657, "10"), (75, 620, "End")]
    for x, y, text in texts:
        ops.append(f"BT /F1 12 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET")
    stream = DecodedStreamObject()
    stream.set_data("\n".join(ops).encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    with open(path, "wb") as f:
        writer.write(f)


def test_extract_table_rows_and_parse_pdf_from_ruled_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "fake-table.pdf"
    _write_table_pdf(pdf_path)

    assert extract_table_rows(PdfReader(str(pdf_path)).pages[0]) == [
        TableRow(("Copy", "20")),
        TableRow(("Sealedcopy", "10")),
    ]
    parsed = parse_pdf(pdf_path)
    assert re.sub(r"\s", "", parsed.text) == re.sub(r"\s", "", parsed.raw_text)
    assert "Sealed copy 10" in parsed.text.split("\n")
    assert "Sealed copy 10" not in parsed.raw_text
    assert parsed.unmerged_rows == []
