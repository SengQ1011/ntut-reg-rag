"""regrag.llm.special_cases：有前提才適用的辦法，交給模型時排在最後。"""

import time

import pytest

from regrag.llm import special_cases
from regrag.llm.generate import generate
from regrag.schemas import Chunk


class FakeLLM:
    model = "fake-llm"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return '{"answer": "依 [1] 辦理", "citations": [1], "refused": false}'


@pytest.fixture
def special_first(fake_chunks: list[Chunk], make_retrieval, monkeypatch: pytest.MonkeyPatch):
    """檢索把特例排第一：[特例, 一般一, 一般二]。"""
    monkeypatch.setattr(special_cases, "CONDITIONAL_DOCS", frozenset({"fake-disaster"}))
    special = fake_chunks[0].model_copy(
        update={"chunk_id": "fake-disaster#art1", "doc_id": "fake-disaster", "text": "受災條文"}
    )
    return make_retrieval("怎麼申請休學", [special, *fake_chunks])


def test_special_cases_move_last_and_keep_order(special_first) -> None:
    ids = [hit.chunk_id for hit in special_cases.special_cases_last(special_first.hits)]
    assert ids == ["fake-xueze#art1", "fake-xuanke#art3", "fake-disaster#art1"]
    assert special_first.hits[0].chunk_id == "fake-disaster#art1"  # 原本的清單不動


def test_prompt_numbers_citations_and_markers_use_the_new_order(special_first) -> None:
    llm = FakeLLM()

    answer = generate(special_first, llm, started_at=time.perf_counter())

    (prompt,) = llm.prompts
    assert prompt.index("[1] ") < prompt.index("[3] ") < prompt.index("受災條文")
    assert [c.chunk_id for c in answer.citations] == ["fake-xueze#art1"]
    general = special_first.hits[1].chunk
    assert answer.answer == f"依 {general.doc_title}{general.article_no} 辦理"
    assert answer.retrieval == special_first  # 檢索結果照原樣回傳
