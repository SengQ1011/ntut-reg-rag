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
from regrag.retrieval import rerank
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


# ---- 重排：篩選學制之後、取前 k 條之前 ----


class SpyScorer:
    """記下送進來的條文；越後面的分數越高，重排有沒有生效看順序就知道。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def __call__(self, query: str, docs) -> list[float]:
        self.calls.append((query, list(docs)))
        return [float(i) for i in range(len(docs))]


@pytest.fixture
def scorer() -> SpyScorer:
    spy = SpyScorer()
    rerank.set_scorer(spy)
    return spy


def _variants(base, names, chapter):
    return [
        base.model_copy(
            update={"chunk_id": f"fake-xueze#{n}", "chapter": chapter, "text": f"內容{n}"}
        )
        for n in names
    ]


def test_rerank_only_scores_articles_left_after_filtering(
    patch, fake_chunks, make_retrieval, scorer
):
    """其他學制的條文不送進 scorer，篩完第 k 名之後的條文也要重排。"""
    under = _variants(fake_chunks[0], ["u1", "u2", "u3"], UNDERGRAD)
    grad = _variants(fake_chunks[0], ["g1", "g2"], GRAD)
    rec = patch(make_retrieval("學分？", [grad[0], under[0], grad[1], under[1], under[2]]))

    first, last = llm.answer_steps("學分？", k=2, program="大學部")

    assert rec.search_calls == [("學分？", llm.PROGRAM_POOL_K)]
    ((query, docs),) = scorer.calls
    assert query == "學分？"
    assert [d.split()[-1] for d in docs] == ["內容u1", "內容u2", "內容u3"]
    # RRF：u1、u3 同分時原名次在前，u2 兩邊都第 2 名，分數略低
    assert [h.chunk_id for h in first.hits] == ["fake-xueze#u1", "fake-xueze#u3"]
    assert [h.rank for h in first.hits] == [1, 2]
    assert last.retrieval == first


def test_rerank_without_program_uses_bigger_pool(patch, mixed, scorer):
    rec = patch(mixed)
    first, _ = llm.answer_steps(mixed.query, k=2)
    assert rec.search_calls == [(mixed.query, llm.PROGRAM_POOL_K)]
    assert len(scorer.calls[0][1]) == 4
    assert [h.chunk_id for h in first.hits] == ["fake-xueze#grad", "fake-xueze#undergrad"]


def test_rerank_without_hits_refuses_without_scoring(patch, empty_retrieval, scorer):
    patch(empty_retrieval)
    ans = llm.answer(empty_retrieval.query)
    assert ans.refusal_reason == "no_hits"
    assert scorer.calls == []


def test_rerank_skips_scoring_when_all_hits_filtered_out(
    patch, fake_chunks, make_retrieval, scorer
):
    patch(make_retrieval("學分？", _variants(fake_chunks[0], ["g1"], GRAD)))
    first, _ = llm.answer_steps("學分？", program="大學部")
    assert first.hits == []
    assert scorer.calls == []


def test_clarification_does_not_rerank(patch, mixed, scorer):
    rec = patch(mixed)
    *_, last = llm.answer_steps("研究生最多修幾學分？", clarify=True)
    assert isinstance(last, Clarification)
    assert scorer.calls == []
    assert rec.search_calls == [("研究生最多修幾學分？", 5)]


def test_rerank_switch_on_without_cuda_behaves_like_off(
    patch, mixed, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(rerank.RERANK_ENV, "1")
    monkeypatch.setattr(rerank, "cuda_available", lambda: False)
    rec = patch(mixed)
    first, _ = llm.answer_steps(mixed.query, k=3)
    assert first == mixed
    assert rec.search_calls == [(mixed.query, 3)]


@pytest.mark.parametrize(
    ("program", "referrer", "part"),
    [
        ("研究所", "art70", GRAD),
        ("碩士在職專班", "art84", "第五篇 進修部研究所碩士在職專班"),
    ],
)
@pytest.mark.parametrize("query", ["最多可以休學幾年？", "研究生最多可以休學幾年？"])
def test_borrowed_articles_stay_first_after_rerank(
    fake_chunks,
    make_retrieval,
    monkeypatch: pytest.MonkeyPatch,
    scorer,
    query: str,
    program: str,
    referrer: str,
    part: str,
):
    """先重排再補「比照」：兩條都在最前面，剩下的位置照重排後的順序；只打分一次。"""

    def chunk(name: str, chapter: str):
        chunk_id = f"ntut-academic-regulations#{name}"
        return fake_chunks[0].model_copy(update={"chunk_id": chunk_id, "chapter": chapter})

    own = [chunk(f"own{i}", part) for i in range(1, 5)]
    leave, refers = chunk("art37", UNDERGRAD), chunk(referrer, part)
    pool = make_retrieval(query, [own[0], leave, own[1], own[2], refers, own[3]])
    monkeypatch.setattr(retrieval_module, "search", lambda q, k=10: pool)
    monkeypatch.setattr(backends, "make_client", lambda backend: FakeLLM())

    first, _ = llm.answer_steps(query, k=4, program=program)

    # own1、own4 的 RRF 同分（名次 1+6），原名次在前
    expected = [refers, leave, own[0], own[3]]
    assert [h.chunk_id for h in first.hits] == [c.chunk_id for c in expected]
    assert [h.rank for h in first.hits] == [1, 2, 3, 4]
    assert len(scorer.calls) == 1
    # 補進來的條文原本帶 BM25 分數，其餘是 RRF 分數；整份分數仍要隨 rank 遞減
    scores = [h.score for h in first.hits]
    assert scores == sorted(scores, reverse=True)
    assert scores[1] > scores[2]


@pytest.mark.parametrize("reranking", [True, False])
def test_borrowed_article_lifted_by_rerank_brings_its_referrer(
    fake_chunks, make_retrieval, monkeypatch: pytest.MonkeyPatch, reranking: bool
):
    """被比照的條文靠重排才進前 k 條時，也要和「比照」那條一起排到最前面。"""

    def chunk(name: str, chapter: str):
        chunk_id = f"ntut-academic-regulations#{name}"
        return fake_chunks[0].model_copy(update={"chunk_id": chunk_id, "chapter": chapter})

    own = [chunk(f"own{i}", GRAD) for i in range(1, 5)]
    leave, refers = chunk("art37", UNDERGRAD), chunk("art70", GRAD)
    pool = make_retrieval("可以休學幾年？", [*own[:3], refers, own[3], leave])
    monkeypatch.setattr(retrieval_module, "search", lambda q, k=10: pool)
    monkeypatch.setattr(backends, "make_client", lambda backend: FakeLLM())
    if reranking:
        rerank.set_scorer(SpyScorer())

    first, _ = llm.answer_steps("可以休學幾年？", k=3, program="研究所")

    expected = [refers, leave, own[0]] if reranking else own[:3]
    assert [h.chunk_id for h in first.hits] == [c.chunk_id for c in expected]


def test_on_rerank_reports_once_per_scoring(patch, mixed, scorer):
    patch(mixed)
    reports: list[str] = []
    steps = llm.answer_steps(mixed.query, on_rerank=lambda: reports.append("reranked"))
    next(steps)
    assert reports == ["reranked"]
    assert len(scorer.calls) == 1


def test_on_rerank_stays_silent_for_clarification(patch, mixed, scorer):
    """反問前就斷線時 log 只看得到檢索結果，所以不能從結果推斷有沒有重排。"""
    patch(mixed)
    reports: list[str] = []
    steps = llm.answer_steps(
        "研究生最多修幾學分？", clarify=True, on_rerank=lambda: reports.append("reranked")
    )
    assert next(steps).hits
    assert reports == []


def test_on_rerank_stays_silent_when_only_borrowed_articles_remain(
    fake_chunks, make_retrieval, monkeypatch: pytest.MonkeyPatch, scorer
):
    """篩完沒有條文可重排，結果只有補回的「比照」條文。"""
    leave = fake_chunks[0].model_copy(
        update={"chunk_id": "ntut-academic-regulations#art37", "chapter": UNDERGRAD}
    )
    query = "研究生可以休學幾年？"
    results = {
        f"研究所 {query}": make_retrieval(query, _variants(fake_chunks[0], ["u1"], UNDERGRAD)),
        query: make_retrieval(query, [leave]),
    }
    monkeypatch.setattr(retrieval_module, "search", lambda q, k=10: results[q])
    monkeypatch.setattr(backends, "make_client", lambda backend: FakeLLM())
    reports: list[str] = []

    first, _ = llm.answer_steps(
        query, program="研究所", on_rerank=lambda: reports.append("reranked")
    )

    assert [h.chunk_id for h in first.hits] == [leave.chunk_id]
    assert scorer.calls == []
    assert reports == []


def test_rerank_failure_answers_in_original_order(patch, mixed):
    """打分失敗時照原順序回答，也不回報重排。"""

    def broken(query, docs):
        raise RuntimeError("CUDA out of memory")

    rerank.set_scorer(broken)
    patch(mixed)
    reports: list[str] = []

    first, _ = llm.answer_steps(mixed.query, k=3, on_rerank=lambda: reports.append("reranked"))

    assert first.hits == mixed.hits[:3]
    assert reports == []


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
