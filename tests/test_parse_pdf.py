"""測試 regrag.ingest.parse_pdf 的去頁碼、接行、日期抽取、表格偵測與 PDF 讀取。"""

from datetime import date
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from regrag.ingest.parse_pdf import (
    _align_trailing_flags,
    extract_amended_date,
    extract_pages,
    find_cross_article_applies_to,
    has_table_like_lines,
    parse_pdf,
    reflow_pages,
    resolve_applies_to,
    strip_page_artifacts,
)
from regrag.ingest.pdf_table import TableRow


def _write_minimal_pdf(path: Path, page_texts: list[list[str]]) -> None:
    """用 pypdf 建立含內建 Helvetica 字型的最小文字型 PDF 供測試用。"""
    writer = PdfWriter()
    for lines in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        ops = ["BT", "/F1 12 Tf", "72 720 Td"]
        for i, line in enumerate(lines):
            if i > 0:
                ops.append("0 -18 Td")
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"({escaped}) Tj")
        ops.append("ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    with open(path, "wb") as f:
        writer.write(f)


def test_extract_pages_and_parse_pdf_roundtrip(tmp_path: Path) -> None:
    pdf_path = tmp_path / "fake.pdf"
    _write_minimal_pdf(
        pdf_path,
        [
            ["1", "Header", "Hello", "world"],
            ["2", "Header", "Second", "page"],
            ["3", "Header", "Third", "page"],
        ],
    )
    pages = extract_pages(PdfReader(str(pdf_path)))
    assert len(pages) == 3
    assert "Hello" in pages[0]

    parsed = parse_pdf(pdf_path)
    assert "Header" not in parsed.text
    assert "1\n" not in parsed.text
    assert "Hello" in parsed.text
    assert "Third" in parsed.raw_text
    assert parsed.amended_date is None
    assert parsed.issues == []


def test_strip_page_artifacts_removes_page_numbers_and_running_headers() -> None:
    pages = [
        "1 \n假想大學校規\n第一條 甲。\n頁尾文字",
        "2 \n假想大學校規\n第二條 乙。\n頁尾文字",
        "3 \n假想大學校規\n第三條 丙。\n頁尾文字",
    ]
    cleaned = strip_page_artifacts(pages)

    assert cleaned == ["第一條 甲。", "第二條 乙。", "第三條 丙。"]


def test_strip_page_artifacts_header_threshold_and_variants() -> None:
    # 未超過半數（2/4 頁）的頁首不可誤刪
    pages_below = [
        "重複行\n第一條 甲。",
        "重複行\n第二條 乙。",
        "第三條 丙。",
        "第四條 丁。",
    ]
    cleaned_below = strip_page_artifacts(pages_below)
    assert cleaned_below[0].startswith("重複行")

    pages = [
        " - 1 - \n第一條 甲。\n第 1 頁",
        "2 / 2\n第二條 乙。\n修訂歷程第 1 頁",
    ]
    assert strip_page_artifacts(pages) == ["第一條 甲。", "第二條 乙。"]


def test_reflow_pages_preserves_multiline_paragraph_breaks() -> None:
    # 多行段落（第一行滿行、第二行短且以「。」或「：」結尾）必須保留換行
    page = (
        "第一條 本校學生修讀雙主修課程應依規定辦理相關申請作業並經系主任同意，\n"
        "始得修習。\n"
        "前項申請條件如下：\n"
        "（一）前一學期成績及格。\n"
        "(二)操行成績達八十分以上。\n"
        "1.檢附歷年成績單。\n"
        "２．檢附申請表。\n"
        "未依限提出者，不予受理。"
    )
    text, issues = reflow_pages([page])

    assert issues == []
    assert text == (
        "第一條 本校學生修讀雙主修課程應依規定辦理相關申請作業並經系主任同意，始得修習。\n"
        "前項申請條件如下：\n"
        "（一）前一學期成績及格。\n"
        "(二)操行成績達八十分以上。\n"
        "1.檢附歷年成績單。\n"
        "２．檢附申請表。\n"
        "未依限提出者，不予受理。"
    )


def test_reflow_pages_joins_wrapped_lines_and_decimals_not_treated_as_items() -> None:
    pages = [
        "國立假想科技大學辦法\n112年6月1日教務會議通過\n第一條 本校學生修習課程應於第\n12 週前完成",
        "加退選，並通過 Test of\nEnglish 檢定達\n4.5 級或\n2018.2 月後成績。",
    ]
    text, issues = reflow_pages(pages)

    assert issues == []
    lines = text.split("\n")
    assert lines[0] == "國立假想科技大學辦法"
    assert lines[1] == "112年6月1日教務會議通過"
    # 4.5 級與 2018.2 月不應被誤判為款目編號而斷行
    assert lines[2] == (
        "第一條 本校學生修習課程應於第12 週前完成加退選，"
        "並通過 Test of English 檢定達4.5 級或2018.2 月後成績。"
    )


def test_reflow_pages_preserves_spaced_and_sub_headings_after_unpunctuated_line() -> None:
    # 前一行沒有句號且為滿行，確保是靠標題規則而非短行規則保住換行
    page = (
        "第一百條 前一條文未斷句的完整滿行內容繼續延伸到行尾\n"
        "第 一 百 零 一 條 下一條未斷句的完整滿行內容繼續延伸到行尾\n"
        "第一百零一條之一 支號條文內容。"
    )
    text, issues = reflow_pages([page])

    assert issues == []
    assert text.split("\n") == [
        "第一百條 前一條文未斷句的完整滿行內容繼續延伸到行尾",
        "第 一 百 零 一 條 下一條未斷句的完整滿行內容繼續延伸到行尾",
        "第一百零一條之一 支號條文內容。",
    ]


def test_reflow_pages_records_hyphen_across_lines_without_removing_it() -> None:
    page = "第一條 學生應提交 self-\ndirected 學習計畫書。"
    text, issues = reflow_pages([page])

    assert "self-directed" in text
    assert len(issues) == 1
    assert "連字號" in issues[0]


def test_reflow_pages_keeps_newline_on_item_ending_with_trailing_space() -> None:
    # 以 。/：/)/） 結尾且有行尾空白時保留換行；其餘接回
    page = (
        "第一條 學生申請休學應經家長或監護人同意，並依規定程序辦理始得申請休學。 \n"
        "前項休學期間以學期為單位，並應於規定期限內完成相關手續（相關表格另訂） \n"
        "第二項補充說明(教育學程另訂之) \n"
        "各系辦理原則如下： \n"
        "同段內折行雖剛好以句號結尾但沒有行尾空白，因此不應切開成兩段。\n"
        "接續前句的同段說明文字，且行尾逗號帶空白也不應切開， \n"
        "最後一句仍在同一段內。"
    )
    text, issues = reflow_pages([page])

    assert issues == []
    assert text.split("\n") == [
        "第一條 學生申請休學應經家長或監護人同意，並依規定程序辦理始得申請休學。",
        "前項休學期間以學期為單位，並應於規定期限內完成相關手續（相關表格另訂）",
        "第二項補充說明(教育學程另訂之)",
        "各系辦理原則如下：",
        "同段內折行雖剛好以句號結尾但沒有行尾空白，因此不應切開成兩段。接續前句的同段說明文字，且行尾逗號帶空白也不應切開，最後一句仍在同一段內。",
    ]


def test_align_trailing_flags_maps_merged_and_unmerged_lines() -> None:
    raw_pairs = [
        ("第一條 收費如下：", True),
        ("項目", False),
        ("金額", True),
        ("後段說明。", True),
        ("未併行", False),
    ]
    merged_lines = ["第一條 收費如下：", "項目 金額", "後段說明。", "未併行"]

    assert _align_trailing_flags(merged_lines, raw_pairs) == [
        ("第一條 收費如下：", True),
        ("項目 金額", False),
        ("後段說明。", True),
        ("未併行", False),
    ]


def test_reflow_pages_preserves_trailing_space_signal_alongside_merged_table_rows() -> None:
    # 同頁有表格併列時，非表格行的項結尾空白訊號不可遺失
    page = (
        "第一條 收費項目如下表：\n"
        "項目\n"
        "金額\n"
        "前項收費標準如遇法規修正時，由教務處提報行政會議通過後公告實施。 \n"
        "未依規定繳納者不予受理申請。"
    )
    text, issues = reflow_pages([page], table_rows=[[TableRow(("項目", "金額"))]])

    assert issues == []
    assert text.split("\n") == [
        "第一條 收費項目如下表：",
        "項目 金額",
        "前項收費標準如遇法規修正時，由教務處提報行政會議通過後公告實施。",
        "未依規定繳納者不予受理申請。",
    ]


def test_extract_amended_date_head_only_and_tail_ignoring_approval() -> None:
    # 僅有文首沿革時能取出會議通過日，且忽略較晚的備查函日期
    head_only = (
        "國立假想科技大學辦法\n"
        "112 年 5 月 15 日教務會議修正通過\n"
        "112 年 7 月 20 日教育部臺教技(四)字第 1120001111 號函備查\n"
        "第一條 內容，修正時亦同。\n"
    )
    assert extract_amended_date(head_only) == date(2023, 5, 15)

    # 文末完整修訂歷程有更新日期時取最新會議通過日，同樣忽略備查日
    with_tail = (
        "國立假想科技大學學則\n"
        "110 年 5 月 10 日教務會議修正通過\n"
        "第一條 內容。\n"
        "第二條 本學則經校務會議通過後實施，修正時亦同。\n"
        "完整修訂歷程\n"
        "115 年 6 月 2 日 114 學年度第 2 學期校務會議修正通過\n"
        "115 年 8 月 5 日臺教技(四)字第 1150070055 號函備查\n"
    )
    assert extract_amended_date(with_tail) == date(2026, 6, 2)


def test_extract_amended_date_parses_chinese_hundred_years() -> None:
    text = "假想辦法\n中華民國一百一十二年十二月三十一日 校務會議通過\n第一條 內容。"
    assert extract_amended_date(text) == date(2023, 12, 31)
    short = "假想辦法\n中華民國九十九年六月一日 校務會議通過\n第一條 內容。"
    assert extract_amended_date(short) == date(2010, 6, 1)
    # 範例文件的佔位符不是日期
    placeholder = "假想辦法\n中華民國 114 年○月○日 校務會議通過\n第一條 內容。"
    assert extract_amended_date(placeholder) is None


def test_extract_amended_date_returns_none_when_missing() -> None:
    assert extract_amended_date("假想說明\n第一條 沒有沿革日期。") is None


def test_resolve_applies_to_cross_article_and_table_detection() -> None:
    assert resolve_applies_to("105至113學年度入學") == "105至113學年度入學"
    assert resolve_applies_to("  ") is None
    assert resolve_applies_to("") is None

    hits = find_cross_article_applies_to("第十條 第五條自 113 學年度入學者適用。")
    assert hits == ["第五條自113學年度入學者適用"]

    table_text = "收費如下：\n在學證明書 20 免費\n學生證補發 200\n歷年成績單 15"
    assert has_table_like_lines(table_text) is True
    assert has_table_like_lines("第一條 本辦法經會議通過後實施。") is False
