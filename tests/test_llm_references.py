"""引用了沒收錄的法規時，回答要明講。"""

import time

from regrag.llm.generate import generate
from regrag.llm.references import uncollected_references, with_uncollected_notice
from regrag.schemas import RetrievalResult

COLLECTED = frozenset({"假抵免辦法"})
TEXT = "依本校「假獎懲\n辦法」及「假抵免辦法」辦理。"


def test_only_names_that_answer_mentions_and_are_not_collected():
    answer = "依假獎懲辦法及假抵免辦法處理。"

    assert uncollected_references(answer, [TEXT], COLLECTED) == ["假獎懲辦法"]


def test_nothing_when_answer_does_not_mention_it():
    assert uncollected_references("依假抵免辦法處理。", [TEXT], COLLECTED) == []


def test_quoted_non_regulation_is_ignored():
    assert uncollected_references("填假建議表。", ["填「假建議表」。"], COLLECTED) == []


def test_notice_appended_once_per_name():
    text = with_uncollected_notice("回答。", ["甲辦法", "乙法"])

    assert text.startswith("回答。")
    assert "本系統沒有收錄「甲辦法」、「乙法」" in text


def test_notice_unchanged_without_names():
    assert with_uncollected_notice("回答。", []) == "回答。"


class _FakeLLM:
    model = "fake-llm"

    def __init__(self, answer: str) -> None:
        self.answer = answer

    def complete(self, prompt: str) -> str:
        return f'{{"answer": "{self.answer}", "citations": [1], "refused": false}}'


def _with_first_text(retrieval: RetrievalResult, text: str) -> RetrievalResult:
    first = retrieval.hits[0]
    hit = first.model_copy(update={"chunk": first.chunk.model_copy(update={"text": text})})
    return retrieval.model_copy(update={"hits": [hit, *retrieval.hits[1:]]})


def test_generate_appends_notice_from_cited_chunk(retrieval: RetrievalResult):
    result = _with_first_text(retrieval, TEXT)
    llm = _FakeLLM("依假獎懲辦法處理。")

    answer = generate(result, llm, time.perf_counter(), collected_names=COLLECTED)

    assert "本系統沒有收錄「假獎懲辦法」" in answer.answer


def test_generate_without_names_leaves_answer_alone(retrieval: RetrievalResult):
    result = _with_first_text(retrieval, TEXT)
    llm = _FakeLLM("依假獎懲辦法處理。")

    answer = generate(result, llm, time.perf_counter())

    assert answer.answer == "依假獎懲辦法處理。"


def test_matches_when_answer_drops_the_type_suffix():
    # 模型常把「辦法」改寫成「相關規定」
    answer = "依假獎懲相關規定處置。"

    assert uncollected_references(answer, ["依「學生假獎懲辦法」處理。"], COLLECTED) == []
    assert uncollected_references(answer, ["依「假獎懲辦法」處理。"], COLLECTED) == []
    long_name = ["依「學生假獎懲辦法」處理。"]
    assert uncollected_references("依學生假獎懲相關規定。", long_name, COLLECTED) == [
        "學生假獎懲辦法"
    ]


def test_short_stem_still_needs_the_full_name():
    assert uncollected_references("大學部學生適用。", ["依「大學法」辦理。"], COLLECTED) == []
