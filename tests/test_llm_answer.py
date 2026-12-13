"""answer()、answer_steps()：search → 選 client → generate。

search 與 client 都換成假的，不連網。
"""

import time

import pytest

from regrag import llm
from regrag import retrieval as retrieval_module
from regrag.llm import backends
from regrag.llm.parsing import LLMOutputError
from regrag.llm.programs import Clarification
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


@pytest.fixture(autouse=True)
def fake_collected_names(monkeypatch: pytest.MonkeyPatch):
    """避免測試讀到真實 data/，一律用假法規清單。"""
    monkeypatch.setattr(llm, "_collected_names", lambda: frozenset({"假抵免辦法"}))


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


# ---- 學制：反問與篩選（網頁走 clarify=True） ----

GRAD = "第四篇 研究所 第三章 修業年限、學分、成績"
FIVE = "第八篇 五專部 第三章 修業年限、畢業學分、成績"
UNDERGRAD = "第二篇 大學部 第三章 修業年限、學分、成績"


class CountingLLM(FakeLLM):
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return REPLY


@pytest.fixture
def mixed(fake_chunks, make_retrieval) -> RetrievalResult:
    """研究所、選課辦法、五專部、大學部各一條（大學部排第 4）。"""
    base = fake_chunks[0]
    grad, five, undergrad = (
        base.model_copy(update={"chunk_id": f"fake-xueze#{name}", "chapter": chapter})
        for name, chapter in [("grad", GRAD), ("five", FIVE), ("undergrad", UNDERGRAD)]
    )
    return make_retrieval("每學期最多修幾學分？", [grad, fake_chunks[1], five, undergrad])


def test_mixed_programs_answer_without_asking(patch, mixed):
    """問題沒寫學制也沒有預設：不看檢索結果猜要不要問。"""
    rec = patch(mixed)

    first, last = llm.answer_steps(mixed.query, k=3, clarify=True)

    assert first == mixed
    assert isinstance(last, Answer)
    assert rec.search_calls == [(mixed.query, 3)]


def test_default_program_filters_without_prefix(patch, mixed):
    rec = patch(mixed)

    first, last = llm.answer_steps(mixed.query, k=2, default_program="大學部", clarify=True)

    assert rec.search_calls == [(mixed.query, llm.PROGRAM_POOL_K)]
    assert [h.chunk_id for h in first.hits] == ["fake-xuanke#art3", "fake-xueze#undergrad"]
    assert last.query == mixed.query


def test_ambiguous_keyword_asks_without_calling_llm(patch, mixed, monkeypatch: pytest.MonkeyPatch):
    patch(mixed)
    llm_spy = CountingLLM()
    monkeypatch.setattr(backends, "make_client", lambda backend: llm_spy)

    *_, last = llm.answer_steps("研究生最多修幾學分？", clarify=True)

    assert isinstance(last, Clarification)
    assert llm_spy.prompts == []


def test_ambiguous_keyword_asks_with_matching_options(patch, retrieval):
    patch(retrieval)
    *_, last = llm.answer_steps("研究生最多修幾學分？", clarify=True)
    assert last == Clarification(("研究所", "碩士在職專班"))


def test_chosen_program_filters_from_bigger_pool(patch, mixed):
    rec = patch(mixed)

    first, last = llm.answer_steps(mixed.query, k=2, program="大學部", clarify=True)

    assert rec.search_calls == [(mixed.query, llm.PROGRAM_POOL_K)]
    assert [h.chunk_id for h in first.hits] == ["fake-xuanke#art3", "fake-xueze#undergrad"]
    assert [h.rank for h in first.hits] == [1, 2]
    assert isinstance(last, Answer)
    assert last.retrieval == first


def test_program_in_query_filters_without_asking(patch, mixed):
    patch(mixed)
    first, last = llm.answer_steps("大學部" + mixed.query, k=5, clarify=True)
    assert "fake-xueze#grad" not in [h.chunk_id for h in first.hits]
    assert isinstance(last, Answer)


def test_all_programs_answers_without_filter(patch, mixed):
    rec = patch(mixed)
    first, last = llm.answer_steps(mixed.query, k=4, program="全部", clarify=True)
    assert rec.search_calls == [(mixed.query, 4)]
    assert first == mixed
    assert isinstance(last, Answer)


def test_filtered_answer_tells_llm_the_program(patch, mixed, monkeypatch: pytest.MonkeyPatch):
    patch(mixed)
    llm_spy = CountingLLM()
    monkeypatch.setattr(backends, "make_client", lambda backend: llm_spy)

    *_, last = llm.answer_steps(mixed.query, default_program="大學部", clarify=True)

    assert "## 提問者的學制\n大學部\n" in llm_spy.prompts[0]
    assert last.query == mixed.query  # 學制不混進問題本身


@pytest.mark.parametrize(("program", "referrer"), [("研究所", "art70"), ("碩士在職專班", "art84")])
@pytest.mark.parametrize("query", ["最多可以休學幾年？", "研究生最多可以休學幾年？"])
def test_graduate_gets_borrowed_article_with_the_one_referring_to_it(
    fake_chunks,
    make_retrieval,
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    program: str,
    referrer: str,
):
    """被比照的大學部條文要連同「比照」那條排在前面。

    「研究生」這種模糊說法會加學制名稱再檢索，被比照的條文可能排不進前 k，要用原問題找回來。
    """

    def chunk(name: str, chapter: str):
        chunk_id = f"ntut-academic-regulations#{name}"
        return fake_chunks[0].model_copy(update={"chunk_id": chunk_id, "chapter": chapter})

    part = GRAD if program == "研究所" else "第五篇 進修部研究所碩士在職專班"
    own = [chunk(name, part) for name in ("own1", "own2")]
    leave = chunk("art37", UNDERGRAD)
    refers = chunk(referrer, part)
    results = {
        f"{program} {query}": make_retrieval(query, [*own, refers, leave]),
        query: make_retrieval(query, [leave, *own, refers]),
    }
    monkeypatch.setattr(retrieval_module, "search", lambda q, k=10: results[q])
    monkeypatch.setattr(backends, "make_client", lambda backend: FakeLLM())

    first, _ = llm.answer_steps(query, k=3, program=program)

    expected = [refers.chunk_id, leave.chunk_id, own[0].chunk_id]
    assert [h.chunk.chunk_id for h in first.hits] == expected
    assert [h.rank for h in first.hits] == [1, 2, 3]


def test_answer_steps_appends_uncollected_reference_notice(
    patch, monkeypatch: pytest.MonkeyPatch, retrieval: RetrievalResult
):
    """answer_steps 要把 _collected_names 接進 generate，引用到未收錄法規時加上提醒。"""
    first = retrieval.hits[0]
    cited = first.model_copy(
        update={
            "chunk": first.chunk.model_copy(
                update={"text": "依「假獎懲辦法」及「假抵免辦法」辦理。"}
            )
        }
    )
    result = retrieval.model_copy(update={"hits": [cited, *retrieval.hits[1:]]})
    patch(result)

    class MentioningLLM(FakeLLM):
        def complete(self, prompt: str) -> str:
            return (
                '{"answer": "依假獎懲辦法及假抵免辦法辦理。", "citations": [1], "refused": false}'
            )

    monkeypatch.setattr(backends, "make_client", lambda backend: MentioningLLM())

    *_, last = llm.answer_steps(result.query, backend="gemini")

    assert isinstance(last, Answer)
    assert "本系統沒有收錄「假獎懲辦法」" in last.answer
    assert "「假抵免辦法」" not in last.answer.split("本系統沒有收錄", 1)[1]
