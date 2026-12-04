"""測試 regrag.ingest.chunker 的條文切分、編號轉換與邊界處理。"""

from pathlib import Path

import pytest

from regrag.ingest.chunker import chunk_text, format_article_key, parse_number

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", 1),
        ("12", 12),
        ("１２", 12),
        ("一", 1),
        ("十", 10),
        ("十二", 12),
        ("二十", 20),
        ("三十五", 35),
        ("一百", 100),
        ("一百零一", 101),
        ("一百〇八", 108),
        ("一〇一", 101),
        ("一○一", 101),
        ("一 百 零 一", 101),
        ("一百一十五", 115),
    ],
)
def test_parse_number(raw: str, expected: int) -> None:
    assert parse_number(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "abc", "第1條"])
def test_parse_number_invalid_raises_value_error(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_number(raw)


def test_format_article_key() -> None:
    assert format_article_key(12) == "12"
    assert format_article_key(12, 1) == "12-1"


def test_fixture_regulations_article_mode() -> None:
    raw = (FIXTURES_DIR / "fake-regulations.txt").read_text(encoding="utf-8")
    result = chunk_text(raw, doc_id="fake-regulations")

    assert result.unit == "條"
    assert result.issues == []
    assert result.deleted == ["fake-regulations#art4"]
    assert [a.chunk_id for a in result.articles] == [
        "fake-regulations#art1",
        "fake-regulations#art2",
        "fake-regulations#art3",
        "fake-regulations#art3-1",
        "fake-regulations#art5",
        "fake-regulations#art6",
    ]
    assert [a.article_no for a in result.articles] == [
        "第一條",
        "第二條",
        "第三條",
        "第三條之一",
        "第5條",
        "第六條",
    ]

    # 篇名與章名對應，且換篇後沒有章不沿用上一篇
    assert [a.chapter for a in result.articles] == [
        "第一篇 總則",
        "第一篇 總則",
        "第二篇 大學部 第一章 入學與選課",
        "第二篇 大學部 第一章 入學與選課",
        "第二篇 大學部 第一章 入學與選課",
        "第三篇 附則",
    ]

    # 條內的一、二、不切，且原文逐字保留
    assert result.articles[1].text == "本校學生分下列二類：\n一、大學部學生。\n二、研究所學生。"
    # 最後一條中段含「亦同。」不提前截斷，且修訂歷程不進 text
    assert result.articles[-1].text == (
        "本學則如有未盡事宜，依相關法令辦理；他校轉入者，亦同。\n"
        "本學則經教務會議通過，陳請校長核定後實施，修正時亦同。"
    )
    assert "完整修訂歷程" not in result.articles[-1].text


def test_fixture_guidelines_point_mode_with_attachment_and_bylaw() -> None:
    raw = (FIXTURES_DIR / "fake-guidelines.txt").read_text(encoding="utf-8")
    result = chunk_text(raw, doc_id="fake-guidelines")

    assert result.unit == "點"
    assert result.issues == []
    assert result.deleted == []
    assert [a.chunk_id for a in result.articles] == [
        "fake-guidelines#art1",
        "fake-guidelines#art2",
        "fake-guidelines#art3",
    ]
    assert [a.article_no for a in result.articles] == ["第一點", "第二點", "第三點"]
    assert all(a.chapter is None for a in result.articles)
    # 跨行「修訂\n時亦同。」能辨識，且後續附件與附錄不進 text
    assert result.articles[-1].text == "本要點經教務會議通過後實施，修訂\n時亦同。"


def test_article_heading_whitespace_sub_and_fullwidth() -> None:
    # 涵蓋空白條號、全形數字與減號、之一、-1，以及無效的「第 條」
    text = (
        "第 11 條 第十一條內容。\n"
        "第 條 這行不是標題，應留在第十一條內文。\n"
        "第 12 條 第十二條內容。\n"
        "第12-1條 減號支號內容。\n"
        "第１２－２條 全形減號支號內容。\n"
        "第十二條之３ 全形支號內容。\n"
        "第 十三       條 空白較多的條號。\n"
        "第１４條 全形條號。\n"
        "第 一 百 零 一 條 跳號且含空白。\n"
        "第 一 百 零 一 條 之 一 空白支號內容。\n"
        "第一百○二條 圓圈零條號，修正時亦同。\n"
    )
    # 從第 11 條開始會記錄未從 1 開始與跳號（14 -> 101）兩筆問題
    result = chunk_text(text, doc_id="fake-space")

    assert [a.chunk_id for a in result.articles] == [
        "fake-space#art11",
        "fake-space#art12",
        "fake-space#art12-1",
        "fake-space#art12-2",
        "fake-space#art12-3",
        "fake-space#art13",
        "fake-space#art14",
        "fake-space#art101",
        "fake-space#art101-1",
        "fake-space#art102",
    ]
    assert [a.article_no for a in result.articles] == [
        "第11條",
        "第12條",
        "第12-1條",
        "第１２－２條",
        "第十二條之３",
        "第十三條",
        "第１４條",
        "第一百零一條",
        "第一百零一條之一",
        "第一百○二條",
    ]
    assert "第 條 這行不是標題" in result.articles[0].text
    assert result.issues == [
        "條號未從 1 開始：直接出現 11",
        "條號跳號：14 後直接出現 101",
    ]


def test_mid_body_end_phrase_skipped_when_followed_by_next_article() -> None:
    text = (
        "第一條 附表由教務處定之，修正時亦同。\n"
        "第二條 乙。\n"
        "第三條 本辦法經核定後實施，修正時亦同。\n"
    )
    result = chunk_text(text, doc_id="fake-mid-end")

    assert [a.chunk_id for a in result.articles] == [
        "fake-mid-end#art1",
        "fake-mid-end#art2",
        "fake-mid-end#art3",
    ]
    assert result.articles[0].text == "附表由教務處定之，修正時亦同。"
    assert any("略過" in issue for issue in result.issues)


def test_preamble_end_phrase_ignored_without_issue() -> None:
    # 第一個標題之前的「修正時亦同。」直接略過，不記為正文內略過
    text = (
        "中華民國 113 年 6 月 1 日 核定實施，修正時亦同。\n"
        "第一條 正文內容。\n"
        "第二條 本辦法經核定後實施，修正時亦同。\n"
    )
    result = chunk_text(text, doc_id="fake-preamble-end")

    assert result.issues == []
    assert [a.chunk_id for a in result.articles] == [
        "fake-preamble-end#art1",
        "fake-preamble-end#art2",
    ]


def test_end_phrase_followed_by_art1_sub1_not_body_end() -> None:
    # 編號回到 1 必須是 (1, 0)，後接「第一條之一」不算正文結束
    text = (
        "第一條 附表由教務處定之，修正時亦同。\n"
        "第一條之一 補充規定。\n"
        "第二條 本辦法經核定後實施，修正時亦同。\n"
    )
    result = chunk_text(text, doc_id="fake-sub-after-end")

    assert [a.chunk_id for a in result.articles] == [
        "fake-sub-after-end#art1",
        "fake-sub-after-end#art1-1",
        "fake-sub-after-end#art2",
    ]
    assert any("略過" in issue for issue in result.issues)


def test_same_line_text_after_body_end_is_truncated() -> None:
    text = "第一條 本辦法經核定後實施，修正時亦同。 （附表略）\n"
    result = chunk_text(text, doc_id="fake-tail")

    assert result.issues == []
    assert result.articles[0].text == "本辦法經核定後實施，修正時亦同。"


def test_line_start_citation_not_split() -> None:
    # 行首是「第十二條規定……」且上一條是第 11 條時不可切開
    text = (
        "第十一條 本條依\n第十二條規定辦理相關事宜。\n第十二條 本條為第十二條正文，修正時亦同。\n"
    )
    result = chunk_text(text, doc_id="fake-cite")

    assert [a.chunk_id for a in result.articles] == ["fake-cite#art11", "fake-cite#art12"]
    assert result.articles[0].text == "本條依\n第十二條規定辦理相關事宜。"
    assert result.articles[1].text == "本條為第十二條正文，修正時亦同。"


def test_line_start_chapter_citation_not_dropped() -> None:
    # 內文行首引用「第二章規定……」不可刪字，也不可覆寫後續章名
    text = (
        "第一章 總則\n"
        "第一條 學生依\n"
        "第二章規定辦理者，應\n"
        "檢附文件。\n"
        "第二條 本辦法經核定後實施，修正時亦同。\n"
    )
    result = chunk_text(text, doc_id="fake-chap-cite")

    assert result.issues == []
    assert result.articles[0].text == "學生依\n第二章規定辦理者，應\n檢附文件。"
    assert [a.chapter for a in result.articles] == ["第一章 總則", "第一章 總則"]


def test_gap_without_deleted_marker_recorded_as_issue() -> None:
    # 原文漏印「（刪除）」直接從第 1 條跳到第 3 條
    text = "第一條 第一條內容。\n第三條 第三條內容，修正時亦同。\n"
    result = chunk_text(text, doc_id="fake-gap")

    assert [a.chunk_id for a in result.articles] == ["fake-gap#art1", "fake-gap#art3"]
    assert len(result.issues) == 1
    assert "跳號" in result.issues[0]


def test_gap_lookahead_bounded_by_body_end_and_attachment_restart() -> None:
    # 有結束句時，跳號往後看不可跨過結束句看到附件的三、
    with_end = (
        "一、甲。\n"
        "二、乙。\n"
        "四、丁。\n"
        "五、本要點經核定後實施，修正時亦同。\n"
        "附件\n"
        "一、x。\n"
        "二、y。\n"
        "三、z。\n"
    )
    res_with_end = chunk_text(with_end, doc_id="fake-gap-end")
    assert [a.chunk_id for a in res_with_end.articles] == [
        "fake-gap-end#art1",
        "fake-gap-end#art2",
        "fake-gap-end#art4",
        "fake-gap-end#art5",
    ]
    assert any("跳號：2 後直接出現 4" in issue for issue in res_with_end.issues)

    # 無結束句時，跳號往後看遇到編號回到 1 就停止
    without_end = "一、甲。\n二、乙。\n四、丁。\n附件\n一、x。\n二、y。\n三、z。\n"
    res_without_end = chunk_text(without_end, doc_id="fake-gap-no-end")
    assert [a.chunk_id for a in res_without_end.articles] == [
        "fake-gap-no-end#art1",
        "fake-gap-no-end#art2",
        "fake-gap-no-end#art4",
    ]
    assert any("跳號：2 後直接出現 4" in issue for issue in res_without_end.issues)

    # 有結束句時，跳號往後看不會因為中間夾著重編的一、而停止
    restart_in_body = (
        "一、甲。\n"
        "三、內文引用第三點。\n"
        "一、表內第一項。\n"
        "二、真正的第二點。\n"
        "三、本要點經核定後實施，修正時亦同。\n"
    )
    res_restart = chunk_text(restart_in_body, doc_id="fake-gap-restart")
    assert [a.chunk_id for a in res_restart.articles] == [
        "fake-gap-restart#art1",
        "fake-gap-restart#art2",
        "fake-gap-restart#art3",
    ]
    assert "三、內文引用第三點。\n一、表內第一項。" in res_restart.articles[0].text


def test_gap_rejected_when_expected_next_appears_later() -> None:
    # 內文行首誤出現「第三條 」，但後文有真正的「第二條」，應把前者當內文並記入問題
    text = (
        "第一條 依下列規定：\n"
        "第三條 所列項目應優先處理。\n"
        "第二條 第二條正文。\n"
        "第三條 第三條正文，修正時亦同。\n"
    )
    result = chunk_text(text, doc_id="fake-lookahead")

    assert [a.chunk_id for a in result.articles] == [
        "fake-lookahead#art1",
        "fake-lookahead#art2",
        "fake-lookahead#art3",
    ]
    assert "第三條 所列項目應優先處理。" in result.articles[0].text
    assert any("略過跳號候選標題" in issue for issue in result.issues)


def test_sub_number_gap_and_lookahead() -> None:
    # 同號支號跳號（1 -> 1-2）接受並記問題
    gap_text = "第一條 甲。\n第一條之二 乙，修正時亦同。\n"
    gap_res = chunk_text(gap_text, doc_id="fake-sub-gap")
    assert [a.chunk_id for a in gap_res.articles] == ["fake-sub-gap#art1", "fake-sub-gap#art1-2"]
    assert any("跳號：1 後直接出現 1-2" in issue for issue in gap_res.issues)

    # 後文仍有 1-1 時，前方的 1-2 當內文並記問題
    lookahead_text = (
        "第一條 甲。\n第一條之二 內文引用。\n第一條之一 真支號。\n第一條之二 丙，修正時亦同。\n"
    )
    la_res = chunk_text(lookahead_text, doc_id="fake-sub-la")
    assert [a.chunk_id for a in la_res.articles] == [
        "fake-sub-la#art1",
        "fake-sub-la#art1-1",
        "fake-sub-la#art1-2",
    ]
    assert "第一條之二 內文引用。" in la_res.articles[0].text
    assert any("略過跳號候選標題" in issue for issue in la_res.issues)


def test_deleted_variants_and_prefix_warning() -> None:
    text = (
        "第一條 甲。\n"
        "第二條 （刪除）\n"
        "第三條 (刪除)\n"
        "第四條 （刪除）。\n"
        "第五條 （刪除）並另行公告。\n"
        "第六條 本條第一項（刪除），第二項照舊，修正時亦同。\n"
    )
    result = chunk_text(text, doc_id="fake-del")

    assert result.deleted == [
        "fake-del#art2",
        "fake-del#art3",
        "fake-del#art4",
    ]
    assert [a.chunk_id for a in result.articles] == [
        "fake-del#art1",
        "fake-del#art5",
        "fake-del#art6",
    ]
    assert result.issues == ["fake-del#art5 以「（刪除）」開頭但含其他文字，仍保留為有效條文"]


def test_renumbering_before_body_end_and_without_body_end() -> None:
    # 重新編號出現在結束句之前，應歸入前一點內文且不產生重複 chunk_id
    before_end = (
        "一、甲。\n"
        "二、乙，詳見下表：\n"
        "一、附表第一項。\n"
        "二、附表第二項。\n"
        "三、本要點經核定後實施，修正時亦同。\n"
    )
    res_before = chunk_text(before_end, doc_id="fake-renum-in")
    ids_before = [a.chunk_id for a in res_before.articles]
    assert ids_before == ["fake-renum-in#art1", "fake-renum-in#art2", "fake-renum-in#art3"]
    assert res_before.articles[1].text == "乙，詳見下表：\n一、附表第一項。\n二、附表第二項。"
    assert any("略過非接續候選標題" in issue for issue in res_before.issues)

    # 無結束句的附件從一、重編，同樣不重切且不重複 chunk_id
    no_end = "一、甲。\n二、乙。\n附件\n一、附件甲。\n二、附件乙。\n"
    res_no_end = chunk_text(no_end, doc_id="fake-renum-no-end")
    ids_no_end = [a.chunk_id for a in res_no_end.articles]
    assert ids_no_end == ["fake-renum-no-end#art1", "fake-renum-no-end#art2"]
    assert "一、附件甲。\n二、附件乙。" in res_no_end.articles[1].text


def test_attachment_renumbering_no_duplicate_chunk_ids() -> None:
    # 附件點數比正文更多時，也不會多切或產生重複 chunk_id
    text = (
        "一、第一點內容。\n"
        "二、第二點內容，修正時亦同。\n"
        "附件\n"
        "一、附件第一點。\n"
        "二、附件第二點。\n"
        "三、附件第三點。\n"
    )
    result = chunk_text(text, doc_id="fake-attach")

    ids = [a.chunk_id for a in result.articles]
    assert ids == ["fake-attach#art1", "fake-attach#art2"]
    assert len(ids) == len(set(ids))
    assert "附件" not in result.articles[-1].text


def test_chapter_variants_and_multiline_verbatim_text() -> None:
    # 驗證多行空行、全形縮排、連續空白、行尾空白與內文 CRLF 皆逐字保留（換行正規化為 LF）
    expected_body = "本辦法之  符號、全形１２３與 (a) 皆須原樣保留。  \n\n　　第二段縮排保留。"
    text = (
        "第 １ 章 總則\n"
        f"第一條 {expected_body}\n"
        "第 四 章 附則\n"
        "第二條 本辦法經會議通過後實施，修正時亦同。\n"
    ).replace("\n", "\r\n")
    result = chunk_text(text, doc_id="fake-chap")

    assert result.issues == []
    assert [a.chapter for a in result.articles] == ["第 １ 章 總則", "第 四 章 附則"]
    assert result.articles[0].text == expected_body


def test_empty_article_body_recorded_in_issues() -> None:
    text = "第一條\n第二條 本辦法經核定後實施，修正時亦同。\n"
    result = chunk_text(text, doc_id="fake-empty")

    assert [a.chunk_id for a in result.articles] == ["fake-empty#art1", "fake-empty#art2"]
    assert result.articles[0].text == ""
    assert result.issues == ["fake-empty#art1 條文內容為空"]


def test_no_unit_and_missing_body_end_recorded_in_issues() -> None:
    empty_res = chunk_text("本文件僅為流程說明，沒有條號也沒有點號。", doc_id="fake-none")
    assert empty_res.unit == "無"
    assert empty_res.articles == []
    assert len(empty_res.issues) == 1

    no_end_res = chunk_text("第一條 只有一條，沒有結尾句。", doc_id="fake-no-end")
    assert len(no_end_res.articles) == 1
    assert any("正文結束" in issue for issue in no_end_res.issues)
