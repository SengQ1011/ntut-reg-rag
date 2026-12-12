"""generate：假檢索結果 + 假 LLM → 通過合約驗證的 Answer。不連網、不呼叫真的 LLM。"""

import logging
import time

import pytest

from regrag.llm.generate import REFUSAL_MESSAGE, generate
from regrag.llm.parsing import LLMOutputError
from regrag.schemas import Answer, RetrievalResult


class FakeLLM:
    """回傳寫死的字串，並記下收到的 prompt。"""

    model = "fake-llm"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


def reply(answer: str = "應予輔導。", citations: str = "[1]", refused: str = "false") -> str:
    return f'{{"answer": "{answer}", "citations": {citations}, "refused": {refused}}}'


def run(retrieval: RetrievalResult, llm: FakeLLM) -> Answer:
    return generate(retrieval, llm, started_at=time.perf_counter())


def test_normal_answer_passes_contract(retrieval: RetrievalResult):
    ans = run(retrieval, FakeLLM(reply(citations="[1]")))

    assert ans.query == retrieval.query
    assert ans.answer == "應予輔導。"
    assert ans.refused is False
    assert ans.refusal_reason is None
    assert ans.model == "fake-llm"
    assert ans.retrieval == retrieval
    assert ans.latency_ms >= 0


def test_answer_survives_json_round_trip(retrieval: RetrievalResult):
    """Answer 是 request log 的一行：寫成 JSON 再讀回來要一模一樣。"""
    ans = run(retrieval, FakeLLM(reply()))
    assert Answer.model_validate_json(ans.model_dump_json()) == ans


def test_prompt_and_answer_use_retrieval_query(retrieval: RetrievalResult):
    llm = FakeLLM(reply())
    ans = run(retrieval, llm)
    (prompt,) = llm.prompts
    assert retrieval.query in prompt
    assert ans.query == ans.retrieval.query == retrieval.query


def test_all_hits_go_into_prompt(retrieval: RetrievalResult):
    llm = FakeLLM(reply())
    run(retrieval, llm)
    (prompt,) = llm.prompts
    for hit in retrieval.hits:
        assert hit.chunk.text in prompt


def test_citation_fields_copied_from_hit_chunk(retrieval: RetrievalResult):
    ans = run(retrieval, FakeLLM(reply(citations="[2]")))
    (cit,) = ans.citations
    chunk = retrieval.hits[1].chunk
    assert cit.chunk_id == chunk.chunk_id
    assert cit.doc_title == chunk.doc_title
    assert cit.article_no == chunk.article_no
    assert cit.source_url == chunk.source_url


def test_empty_hits_refuse_without_calling_llm(empty_retrieval: RetrievalResult):
    llm = FakeLLM(reply())
    ans = run(empty_retrieval, llm)
    assert ans.refused is True
    assert ans.citations == []
    assert ans.answer == REFUSAL_MESSAGE
    assert ans.refusal_reason == "no_hits"
    assert llm.prompts == []


def test_llm_refusal_ignores_citations(retrieval: RetrievalResult):
    ans = run(retrieval, FakeLLM(reply(answer="查無規定", citations="[1]", refused="true")))
    assert ans.refused is True
    assert ans.citations == []
    assert ans.answer == REFUSAL_MESSAGE
    assert ans.refusal_reason == "llm_refused"


def test_invalid_numbers_dropped_and_logged(
    retrieval: RetrievalResult, caplog: pytest.LogCaptureFixture
):
    llm = FakeLLM(reply(citations="[0, 1, 7, -1]"))
    with caplog.at_level(logging.WARNING, logger="regrag.llm.generate"):
        ans = run(retrieval, llm)
    assert [c.chunk_id for c in ans.citations] == [retrieval.hits[0].chunk_id]
    assert "7" in caplog.text


def test_duplicate_numbers_merged_in_order(retrieval: RetrievalResult):
    ans = run(retrieval, FakeLLM(reply(citations="[2, 1, 2]")))
    assert [c.chunk_id for c in ans.citations] == [
        retrieval.hits[1].chunk_id,
        retrieval.hits[0].chunk_id,
    ]


@pytest.mark.parametrize("citations", ["[7, 8]", "[]"])
def test_answer_without_valid_citation_raises(retrieval: RetrievalResult, citations: str):
    with pytest.raises(LLMOutputError):
        run(retrieval, FakeLLM(reply(citations=citations)))


def test_unparseable_output_raises(retrieval: RetrievalResult):
    with pytest.raises(LLMOutputError):
        run(retrieval, FakeLLM("依學則規定應予輔導。"))


def test_latency_counts_from_started_at(retrieval: RetrievalResult):
    started_at = time.perf_counter() - 0.5  # 假裝 answer() 在 0.5 秒前就開始了
    ans = generate(retrieval, FakeLLM(reply()), started_at=started_at)
    assert ans.latency_ms >= 500


def test_markers_in_answer_replaced_with_article(retrieval: RetrievalResult):
    # 使用者看不到 prompt 裡的編號，回答內的 [n] 要換成法規名稱與條號
    ans = run(retrieval, FakeLLM(reply(answer="依[1]規定應予輔導。", citations="[1]")))
    assert ans.answer == "依（測試）學則第1條規定應予輔導。"


def test_multi_number_marker_replaced(retrieval: RetrievalResult):
    ans = run(retrieval, FakeLLM(reply(answer="見[1, 2]。", citations="[1, 2]")))
    assert ans.answer == "見（測試）學則第1條、（測試）選課辦法第3條。"


@pytest.mark.parametrize("answer", ["依[7]規定應予輔導。", "依[0]規定應予輔導。"])
def test_out_of_range_marker_removed(retrieval: RetrievalResult, answer: str):
    ans = run(retrieval, FakeLLM(reply(answer=answer, citations="[1]")))
    assert ans.answer == "依規定應予輔導。"


def test_mixed_marker_keeps_only_valid(retrieval: RetrievalResult):
    ans = run(retrieval, FakeLLM(reply(answer="見[2, 9]。", citations="[2]")))
    assert ans.answer == "見（測試）選課辦法第3條。"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("見[1] （測試）學則 第1條。", "見（測試）學則第1條。"),
        ("見[1]（測試）學則第1條。", "見（測試）學則第1條。"),
        ("見「[2] （測試）選課辦法 第3條」。", "見「（測試）選課辦法第3條」。"),
        (
            "見[1] （測試）學則 第1條及[2] （測試）選課辦法 第3條。",
            "見（測試）學則第1條及（測試）選課辦法第3條。",
        ),
        # 「之」後面不是數字，仍是同一條
        ("依[1] （測試）學則 第1條之規定。", "依（測試）學則第1條之規定。"),
    ],
)
def test_marker_followed_by_copied_header_is_not_duplicated(
    retrieval: RetrievalResult, raw: str, expected: str
):
    # 模型常把 prompt 裡的條文標題整行抄成「[n] 法規名稱 條號」
    ans = run(retrieval, FakeLLM(reply(answer=raw)))
    assert ans.answer == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # 後面抄的是別條：兩個都要留
        (
            "依[1] （測試）選課辦法 第3條。",
            "依（測試）學則第1條 （測試）選課辦法 第3條。",
        ),
        # 「第1條之1」是另一條，不能當成第1條的複本
        (
            "依[1] （測試）學則 第1條之1。",
            "依（測試）學則第1條 （測試）學則 第1條之1。",
        ),
    ],
)
def test_marker_followed_by_a_different_article_is_kept(
    retrieval: RetrievalResult, raw: str, expected: str
):
    ans = run(retrieval, FakeLLM(reply(answer=raw)))
    assert ans.answer == expected


def test_include_chapter_passed_to_prompt(retrieval: RetrievalResult):
    chapter = retrieval.hits[0].chunk.chapter
    assert chapter is not None
    with_llm, without_llm = FakeLLM(reply()), FakeLLM(reply())
    generate(retrieval, with_llm, started_at=time.perf_counter())
    generate(retrieval, without_llm, started_at=time.perf_counter(), include_chapter=False)
    assert chapter in with_llm.prompts[0]
    assert chapter not in without_llm.prompts[0]
