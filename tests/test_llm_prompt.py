"""build_prompt：條文依 rank 編號放進 prompt，原文一字不改。"""

from collections.abc import Callable

from regrag.llm.prompt import build_prompt
from regrag.schemas import Chunk, RetrievalResult


def test_prompt_contains_query(retrieval: RetrievalResult):
    prompt = build_prompt(retrieval.query, retrieval.hits)
    assert retrieval.query in prompt


def test_prompt_contains_each_article_verbatim(retrieval: RetrievalResult):
    prompt = build_prompt(retrieval.query, retrieval.hits)
    for hit in retrieval.hits:
        assert hit.chunk.text in prompt
        assert hit.chunk.doc_title in prompt
        assert hit.chunk.article_no in prompt


def test_prompt_numbers_follow_rank_order(retrieval: RetrievalResult):
    prompt = build_prompt(retrieval.query, retrieval.hits)
    first, second = retrieval.hits
    pos1 = prompt.index("[1]")
    pos2 = prompt.index("[2]")
    assert pos1 < prompt.index(first.chunk.text) < pos2 < prompt.index(second.chunk.text)


def test_prompt_does_not_expose_chunk_ids(retrieval: RetrievalResult):
    # LLM 只回編號，不需要看到 chunk_id；放進去反而會讓它照抄 id
    prompt = build_prompt(retrieval.query, retrieval.hits)
    for hit in retrieval.hits:
        assert hit.chunk_id not in prompt


def test_prompt_includes_applies_to_when_present(
    fake_chunks: list[Chunk],
    make_retrieval: Callable[[str, list[Chunk]], RetrievalResult],
):
    versioned = fake_chunks[0].model_copy(update={"applies_to": "113學年度起入學"})
    r = make_retrieval("問題", [versioned])
    prompt = build_prompt(r.query, r.hits)
    assert "113學年度起入學" in prompt


def test_prompt_asks_for_json_fields(retrieval: RetrievalResult):
    prompt = build_prompt(retrieval.query, retrieval.hits)
    for field in ('"answer"', '"citations"', '"refused"'):
        assert field in prompt


def test_prompt_tells_llm_not_to_write_numbers_in_answer(retrieval: RetrievalResult):
    prompt = build_prompt(retrieval.query, retrieval.hits)
    assert "不要寫 [1] 這類編號" in prompt


def test_prompt_says_marker_number_is_not_article_number(retrieval: RetrievalResult):
    # 8B 會把 [2]、[4] 寫成「學則第2條及第4條」；要明講編號只是順序，條號照標題抄
    prompt = build_prompt(retrieval.query, retrieval.hits)
    assert "編號只是資料順序，不是條號" in prompt
    assert "照抄" in prompt


def test_article_example_does_not_reuse_marker_number(retrieval: RetrievalResult):
    # 舊例子「依學則第1條」的 1 和編號 [1] 一樣，等於示範把編號當條號
    prompt = build_prompt(retrieval.query, retrieval.hits)
    assert "依學則第1條" not in prompt
    assert "[3] ○○辦法 第五條" in prompt
    assert "依○○辦法第五條" in prompt


def test_prompt_includes_chapter_when_present(retrieval: RetrievalResult):
    # 不同學制的篇有幾乎相同的條文，要靠篇章名讓 LLM 分辨適用哪個學制
    with_chapter, without_chapter = retrieval.hits
    assert with_chapter.chunk.chapter is not None
    assert without_chapter.chunk.chapter is None
    prompt = build_prompt(retrieval.query, retrieval.hits)
    assert f"[1] （測試）學則 第1條（篇章：{with_chapter.chunk.chapter}）\n" in prompt
    assert "[2] （測試）選課辦法 第3條\n" in prompt


def test_prompt_can_omit_chapter(retrieval: RetrievalResult):
    # 有無 chapter 的端到端比較：② 換索引時，③ 也要能關掉 prompt 裡的篇章名
    with_chapter = retrieval.hits[0].chunk
    prompt = build_prompt(retrieval.query, retrieval.hits, include_chapter=False)
    assert with_chapter.chapter not in prompt
    assert "篇章：" not in prompt
    assert f"[1] （測試）學則 第1條\n{with_chapter.text}" in prompt


def test_prompt_forbids_guessing_numbers_from_missing_appendix(retrieval: RetrievalResult):
    # 附表、附件沒收進 chunks（例如英檢分數對照表），模型不可自己補分數或金額
    prompt = build_prompt(retrieval.query, retrieval.hits)
    assert "附表" in prompt
    assert "不要自己推測" in prompt


def test_appendix_rule_has_no_real_threshold_example(retrieval: RetrievalResult):
    # 範例寫真實門檻（例如 CEFR B1），條文是 B2／C1 時 8B 可能照抄
    prompt = build_prompt(retrieval.query, retrieval.hits)
    assert "CEFR" not in prompt


def test_appendix_rule_without_standard_is_not_refusal(retrieval: RetrievalResult):
    # 條文只寫「詳如附表」時沒有標準可寫，要說明規定在附表並引用，不可和拒答規則衝突
    prompt = build_prompt(retrieval.query, retrieval.hits)
    assert "條文沒寫標準" in prompt
    assert "不算拒答" in prompt


def test_prompt_names_the_askers_programs(retrieval: RetrievalResult):
    # 一條條文常同時寫好幾個學制，篩條文分不開，要讓模型知道是誰在問
    prompt = build_prompt(retrieval.query, retrieval.hits, programs=["研究所", "碩士在職專班"])
    assert "## 提問者的學制\n研究所、碩士在職專班\n" in prompt
    assert "其他學制的部分不要寫進 answer" in prompt


def test_prompt_has_no_program_section_by_default(retrieval: RetrievalResult):
    # answer() 不篩學制，prompt 要和以前一樣，④ 的端到端比較才不受影響
    assert "提問者的學制" not in build_prompt(retrieval.query, retrieval.hits)
