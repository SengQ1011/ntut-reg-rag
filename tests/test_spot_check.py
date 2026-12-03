"""測試 regrag.ingest.spot_check 的 pdftotext 對照，不需安裝 pdftotext。"""

import subprocess
from datetime import date
from pathlib import Path

import pytest

from regrag.ingest import spot_check as sc
from regrag.schemas import Chunk


def _chunk(chunk_id: str, text: str, doc_id: str = "fake-doc") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_title="（測試）法規",
        article_no="第1條",
        text=text,
        source_url="https://example.com/fake",
        office="教務處",
        amended_date=date(2025, 6, 1),
        applies_to=None,
        raw_sha256="0000",
    )


LONG_TEXT = "學生學期學業成績不及格學分達修習學分二分之一者，應予輔導並通知家長。"


def test_compare_chunk_match_ignores_whitespace() -> None:
    ref = sc._bare("第一條 學生學期學業成績不及格學分達\n修習學分二分之一者，應予輔導並通知家長。")
    result = sc.compare_chunk(_chunk("fake-doc#art1", LONG_TEXT), ref)
    assert result.status == sc.MATCH


def test_reference_text_drops_page_number_lines() -> None:
    ref = sc.reference_text(LONG_TEXT.replace("二分之一", "\n\n2\n\f二分之一"))
    result = sc.compare_chunk(_chunk("fake-doc#art1", LONG_TEXT), ref)
    assert result.status == sc.MATCH


def test_compare_chunk_layout_only_heading_column() -> None:
    ref = sc._bare(LONG_TEXT.replace("二分之一", "第七條之一第八條二分之一"))
    result = sc.compare_chunk(_chunk("fake-doc#art1", LONG_TEXT), ref)
    assert result.status == sc.LAYOUT_ONLY


def test_compare_chunk_heading_does_not_eat_item_number() -> None:
    # 「第一百零八條之一」後面緊接款號「六、」，六不可被當成之N 的一部分
    text = "學生有下列情形之一者，應令退學：五、成績不及格者。六、操行成績不及格者，經會議決議。"
    ref = sc._bare(text.replace("六、", "第一百零八條之一六、"))
    result = sc.compare_chunk(_chunk("fake-doc#art1", text), ref)
    assert result.status == sc.LAYOUT_ONLY


def test_compare_chunk_picks_matching_region_among_repeats() -> None:
    # 開頭與結尾在全文出現兩次，只有第二段是本條
    text = "學生如因重大傷病不能參加期末考試者，得申請經科主任及教務處核准後以休學論處。"
    other = text.replace("考試者", "考試及會考者").replace("科主任", "系主任")
    noisy = text.replace("得申請", "第十八條得申請")
    result = sc.compare_chunk(_chunk("fake-doc#art1", text), sc._bare(other + noisy))
    assert result.status == sc.LAYOUT_ONLY


def test_compare_chunk_reports_missing_segment() -> None:
    # pdftotext 多出非數字內容，例如被誤刪的頁首
    ref = sc._bare("學生學期學業成績不及格學分達修習學分頁首二分之一者，應予輔導並通知家長。")
    result = sc.compare_chunk(_chunk("fake-doc#art1", LONG_TEXT), ref)
    assert result.status == sc.DIFF
    assert "頁首" in result.detail


def test_compare_chunk_reports_wrong_character() -> None:
    # chunk 是相容字元 ⼀，pdftotext 是一般的 一，不可被正規化掉
    text = LONG_TEXT.replace("二分之一", "二分之⼀")
    result = sc.compare_chunk(_chunk("fake-doc#art1", text), sc._bare(LONG_TEXT))
    assert result.status == sc.DIFF


def test_compare_chunk_not_found() -> None:
    result = sc.compare_chunk(_chunk("fake-doc#art1", LONG_TEXT), "完全無關的內容")
    assert result.status == sc.NOT_FOUND


def test_compare_chunk_marks_table() -> None:
    table = "收費標準如下\n學士班 100 200 300\n碩士班 150 250 350\n博士班 200 300 400"
    result = sc.compare_chunk(_chunk("fake-doc#art1", table), "完全無關的內容")
    assert result.status == sc.TABLE


def test_spot_check_skips_html_and_missing(tmp_path: Path) -> None:
    pdf = tmp_path / "a.pdf"
    pdf.write_text("x", encoding="utf-8")
    html = tmp_path / "b.html"
    html.write_text("x", encoding="utf-8")
    chunks = [
        _chunk("fake-a#art1", LONG_TEXT, "fake-a"),
        _chunk("fake-b#art1", LONG_TEXT, "fake-b"),
        _chunk("fake-c#art1", LONG_TEXT, "fake-c"),
    ]
    results, skipped = sc.spot_check(
        chunks, {"fake-a": pdf, "fake-b": html}, extractor=lambda _p: LONG_TEXT
    )
    assert [r.chunk_id for r in results] == ["fake-a#art1"]
    assert results[0].status == sc.MATCH
    assert skipped == ["fake-b", "fake-c"]


def test_find_pdftotext_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="poppler"):
        sc.find_pdftotext()


def test_find_pdftotext_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc.shutil, "which", lambda _name: None)
    assert sc.find_pdftotext("C:/tools/pdftotext.exe") == "C:/tools/pdftotext.exe"


def test_extract_with_pdftotext_decodes_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(cmd)
        assert "text" not in kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout="學則第一條".encode())

    monkeypatch.setattr(sc.subprocess, "run", fake_run)
    assert sc.extract_with_pdftotext(Path("fake.pdf"), "pdftotext") == "學則第一條"
    assert calls[0][:3] == ["pdftotext", "-enc", "UTF-8"]
    assert calls[0][-1] == "-"


def test_main_reports_missing_pdftotext(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sc.shutil, "which", lambda _name: None)
    assert sc.main([]) == 2
    assert "pdftotext" in capsys.readouterr().out
