"""answer()、answer_steps()：search → 選 client → generate。

search 與 client 都換成假的，不連網。
"""

import time

import pytest

from regrag import llm
from regrag import retrieval as retrieval_module
from regrag.llm import backends
from regrag.llm.parsing import LLMOutputError
from regrag.schemas import Answer, RetrievalResult

REPLY = '{"answer": "應予輔導。", "citations": [1], "refused": false}'


class FakeLLM:
    model = "fake-llm"

    def complete(self, prompt: str) -> str:
        return REPLY


class Recorder:
    """記下 search 與 make_client 被怎麼呼叫。"""

    def __init__(self, result: RetrievalResult, search_delay_s: float = 0.0) -> None:
        self.result = result
        self.search_delay_s = search_delay_s
        self.search_calls: list[tuple[str, int]] = []
        self.backends: list[str] = []

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        self.search_calls.append((query, k))
        time.sleep(self.search_delay_s)
        return self.result

    def make_client(self, backend: str) -> FakeLLM:
        self.backends.append(backend)
        return FakeLLM()


@pytest.fixture
def patch(monkeypatch: pytest.MonkeyPatch):
    def _patch(result: RetrievalResult, search_delay_s: float = 0.0) -> Recorder:
        rec = Recorder(result, search_delay_s)
        monkeypatch.setattr(retrieval_module, "search", rec.search)
        monkeypatch.setattr(backends, "make_client", rec.make_client)
        return rec

    return _patch


def test_answer_returns_contract_answer(patch, retrieval: RetrievalResult):
    patch(retrieval)
    ans = llm.answer(retrieval.query, backend="gemini")
    assert ans.refused is False
    assert ans.model == "fake-llm"
    assert ans.retrieval == retrieval


def test_answer_passes_query_k_and_backend(patch, retrieval: RetrievalResult):
    rec = patch(retrieval)
    llm.answer("成績不及格會怎樣？", k=3, backend="gemini")
    assert rec.search_calls == [("成績不及格會怎樣？", 3)]
    assert rec.backends == ["gemini"]


def test_default_backend_is_ollama(patch, retrieval: RetrievalResult):
    rec = patch(retrieval)
    llm.answer(retrieval.query)
    assert rec.backends == ["ollama"]


def test_latency_includes_search_time(patch, retrieval: RetrievalResult):
    patch(retrieval, search_delay_s=0.05)
    ans = llm.answer(retrieval.query, backend="gemini")
    assert ans.latency_ms >= 50


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(patch, retrieval: RetrievalResult, k: int):
    rec = patch(retrieval)
    with pytest.raises(ValueError, match="k"):
        llm.answer("問題", k=k, backend="gemini")
    assert rec.backends == []
    assert rec.search_calls == []


def test_answer_steps_yields_retrieval_then_answer(patch, retrieval: RetrievalResult):
    """網頁要先顯示檢索結果，所以 RetrievalResult 必須在 LLM 回答前先交出來。"""
    patch(retrieval)
    steps = list(llm.answer_steps(retrieval.query, k=2, backend="gemini"))

    assert len(steps) == 2
    first, last = steps
    assert first == retrieval
    assert isinstance(last, Answer)
    assert last.retrieval == retrieval


def test_answer_steps_retrieval_arrives_before_llm_failure(
    patch, monkeypatch: pytest.MonkeyPatch, retrieval: RetrievalResult
):
    """LLM 失敗時，檢索結果已經交出去了；錯誤在下一步才丟。"""
    rec = patch(retrieval)

    class BrokenLLM(FakeLLM):
        def complete(self, prompt: str) -> str:
            return "這不是 JSON"

    monkeypatch.setattr(backends, "make_client", lambda backend: BrokenLLM())
    steps = llm.answer_steps(retrieval.query, backend="gemini")

    assert next(steps) == retrieval
    with pytest.raises(LLMOutputError):
        next(steps)
    assert rec.search_calls == [(retrieval.query, 5)]


def test_answer_steps_latency_includes_search_time(patch, retrieval: RetrievalResult):
    patch(retrieval, search_delay_s=0.05)
    *_, last = llm.answer_steps(retrieval.query, backend="gemini")
    assert isinstance(last, Answer)
    assert last.latency_ms >= 50


def test_answer_steps_checks_k_before_search(patch, retrieval: RetrievalResult):
    rec = patch(retrieval)
    with pytest.raises(ValueError, match="k"):
        next(llm.answer_steps("問題", k=0, backend="gemini"))
    assert rec.backends == []
    assert rec.search_calls == []


def test_client_error_raised_before_search(
    patch, monkeypatch: pytest.MonkeyPatch, retrieval: RetrievalResult
):
    """缺 key 等設定錯誤要在檢索前就丟出來，不浪費一次 search。"""
    rec = patch(retrieval)

    def broken_client(backend: str) -> FakeLLM:
        raise RuntimeError("未設定環境變數")

    monkeypatch.setattr(backends, "make_client", broken_client)
    with pytest.raises(RuntimeError):
        llm.answer("問題", backend="gemini")
    assert rec.search_calls == []
