"""重排檢索器測試。只用 fake- 假資料與假打分函式，不載入模型、不連網。"""

import builtins
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from regrag import retrieval
from regrag.ingest import load_chunks
from regrag.retrieval import presets, rerank
from regrag.retrieval.rerank import (
    RerankRetriever,
    make_cross_encoder_scorer,
    rerank_doc_text,
)
from regrag.schemas import Chunk, Hit, RetrievalResult

FIX = Path(__file__).parent / "fixtures"


def _make_chunk(idx: int, *, chapter: str | None = None, applies_to: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"fake-doc#art{idx}",
        doc_id="fake-doc",
        doc_title=f"假法規{idx}",
        article_no=f"第{idx}條",
        text=f"條文內容{idx}",
        source_url="https://example.com/fake.pdf",
        office="教務處",
        amended_date=None,
        applies_to=applies_to,
        raw_sha256="0" * 64,
        chapter=chapter,
    )


class _StubBaseRetriever:
    """回傳固定順序的假底層檢索器，並記錄被呼叫的 k。"""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.requested_k: list[int] = []

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        self.requested_k.append(k)
        hits = [
            Hit(chunk_id=c.chunk_id, score=float(len(self.chunks) - i), rank=i + 1, chunk=c)
            for i, c in enumerate(self.chunks[:k])
        ]
        return RetrievalResult(query=query, retriever="bm25", hits=hits, latency_ms=1.0)


def test_rerank_doc_text_joins_fields_without_mutating_chunk():
    c = _make_chunk(1, chapter="第一章 總則", applies_to="113學年度起入學")
    original_text = c.text
    assert rerank_doc_text(c) == "假法規1 第一章 總則 條文內容1"
    assert c.text == original_text


def test_rerank_reorders_head_and_preserves_tail_order():
    chunks = [_make_chunk(i) for i in range(1, 6)]
    base = _StubBaseRetriever(chunks)

    # 給前 3 名反序分數：art3(10.0) > art2(5.0) > art1(1.0)
    def fake_scorer(query: str, docs: list[str]) -> list[float]:
        assert query == "測試問題"
        assert len(docs) == 3
        return [1.0, 5.0, 10.0]

    r = RerankRetriever(base, fake_scorer, top_n=3)
    res = r.search("測試問題", k=5)
    assert [h.chunk_id for h in res.hits] == [
        "fake-doc#art3",
        "fake-doc#art2",
        "fake-doc#art1",
        "fake-doc#art4",
        "fake-doc#art5",
    ]
    assert [h.rank for h in res.hits] == [1, 2, 3, 4, 5]
    assert res.hits[0].score == 10.0
    assert res.hits[2].score == 1.0
    assert res.retriever == "bm25"


@pytest.mark.parametrize("rrf_k", [None, 60])
def test_rerank_scores_decrease_past_top_n(rrf_k: int | None):
    base = _StubBaseRetriever([_make_chunk(i) for i in range(1, 8)])
    r = RerankRetriever(base, lambda q, docs: [-9.0, -5.0, -7.0], top_n=3, rrf_k=rrf_k)
    hits = r.search("問題", k=7).hits
    assert [h.chunk_id for h in hits[3:]] == [f"fake-doc#art{i}" for i in range(4, 8)]
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores[2:])) == len(scores[2:])


def test_rerank_k_less_than_top_n_still_fetches_top_n():
    chunks = [_make_chunk(i) for i in range(1, 6)]
    base = _StubBaseRetriever(chunks)

    # 第 4 名在重排後拿最高分，k=2 應該要排到第 1 名
    r = RerankRetriever(base, lambda q, docs: [0.1, 0.2, 0.3, 9.9], top_n=4)
    res = r.search("問題", k=2)
    assert base.requested_k == [4]
    assert [h.chunk_id for h in res.hits] == ["fake-doc#art4", "fake-doc#art3"]
    assert [h.rank for h in res.hits] == [1, 2]


def test_rerank_tie_breaks_by_original_rank():
    chunks = [_make_chunk(i) for i in range(1, 4)]
    base = _StubBaseRetriever(chunks)
    r = RerankRetriever(base, lambda q, docs: [1.0, 1.0, 1.0], top_n=3)
    res = r.search("問題", k=3)
    assert [h.chunk_id for h in res.hits] == [
        "fake-doc#art1",
        "fake-doc#art2",
        "fake-doc#art3",
    ]


def test_rerank_rrf_combines_base_and_rerank_ranks():
    chunks = [_make_chunk(i) for i in range(1, 4)]
    base = _StubBaseRetriever(chunks)
    # 原始名次：art1(1), art2(2), art3(3)
    # 重排名次：art2(1), art1(2), art3(3)
    # art1 與 art2 的 RRF 分數相同（1/61 + 1/62），同分應依原名次 art1 在前
    r = RerankRetriever(base, lambda q, docs: [2.0, 5.0, 1.0], top_n=3, rrf_k=60)
    res = r.search("問題", k=3)
    assert [h.chunk_id for h in res.hits] == [
        "fake-doc#art1",
        "fake-doc#art2",
        "fake-doc#art3",
    ]
    assert res.hits[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_rerank_empty_base_hits_skips_scorer():
    called = False

    def fail_scorer(q: str, docs: list[str]) -> list[float]:
        nonlocal called
        called = True
        return []

    r = RerankRetriever(_StubBaseRetriever([]), fail_scorer, top_n=5)
    res = r.search("查無此條", k=5)
    assert res.hits == []
    assert not called


def test_rerank_validation_errors():
    base = _StubBaseRetriever([_make_chunk(1), _make_chunk(2)])
    with pytest.raises(ValueError, match="top_n"):
        RerankRetriever(base, lambda q, d: [1.0], top_n=0)
    with pytest.raises(ValueError, match="rrf_k"):
        RerankRetriever(base, lambda q, d: [1.0], top_n=2, rrf_k=0)

    r_bad_len = RerankRetriever(base, lambda q, d: [1.0], top_n=2)
    with pytest.raises(ValueError, match="分數數量"):
        r_bad_len.search("問題", k=2)
    with pytest.raises(ValueError, match="k 必須"):
        r_bad_len.search("問題", k=0)


@pytest.mark.parametrize(("name", "kwargs"), [("top_n", {"top_n": 0}), ("rrf_k", {"rrf_k": 0})])
def test_rerank_hits_rejects_bad_params(name: str, kwargs: dict[str, int]):
    with pytest.raises(ValueError, match=name):
        rerank.rerank_hits("問題", _result(2).hits, lambda q, docs: [1.0] * len(docs), **kwargs)


def test_make_cross_encoder_scorer_missing_deps_raises_clear_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("torch", "transformers"):
            raise ImportError(f"no {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="uv sync --extra rerank"):
        make_cross_encoder_scorer()


def test_make_cross_encoder_scorer_rejects_invalid_args():
    with pytest.raises(ValueError, match="device"):
        make_cross_encoder_scorer(device="tpu")
    with pytest.raises(ValueError, match="max_length"):
        make_cross_encoder_scorer(max_length=0)
    with pytest.raises(ValueError, match="batch_size"):
        make_cross_encoder_scorer(batch_size=0)


def test_presets_rerank_variants_are_opt_in_and_buildable(tmp_path):
    for name in presets.RERANK_VARIANTS:
        assert name not in presets.PRESET_NAMES
        assert name not in presets.ABLATION_NAMES

    chunks = load_chunks(FIX / "chunks.jsonl")
    exp = FIX / "expansions.jsonl"
    for name in presets.RERANK_VARIANTS:
        r = presets.build(
            name,
            chunks,
            expansions=exp,
            scorer=lambda q, docs: [float(i) for i in range(len(docs))],
        )
        assert isinstance(r, RerankRetriever)
        res = r.search("被當一半", k=2)
        assert res.hits
        with pytest.raises(ValueError, match="不支援索引存檔"):
            presets.save_index(name, chunks, tmp_path)


def _block_torch(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


@pytest.mark.parametrize("available", [True, False])
def test_cuda_available_follows_torch(monkeypatch, available: bool):
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(rerank, "find_spec", lambda name: object())
    assert rerank.cuda_available() is available


def test_cuda_available_is_false_without_transformers(monkeypatch):
    """只裝了 CUDA 版 torch、沒裝 rerank extra 時不能開啟重排，否則第一題才報錯。"""
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(rerank, "find_spec", lambda name: None)
    assert rerank.cuda_available() is False


def test_cuda_available_is_false_without_torch(monkeypatch):
    _block_torch(monkeypatch)
    monkeypatch.setattr(rerank, "find_spec", lambda name: object())
    assert rerank.cuda_available() is False


@pytest.mark.parametrize("name", presets.RERANK_VARIANTS)
@pytest.mark.parametrize(
    ("device", "cuda", "reranks"),
    [
        ("auto", True, True),
        ("auto", False, False),
        ("cpu", False, True),
        ("cuda", False, True),
    ],
)
def test_resolve_rerank_falls_back_only_for_auto_without_cuda(
    monkeypatch, name: str, device: str, cuda: bool, reranks: bool
):
    monkeypatch.setattr(presets, "cuda_available", lambda: cuda)
    assert presets.resolve_rerank(name, device) == (name if reranks else "bm25-exp")


def test_resolve_rerank_keeps_other_presets(monkeypatch):
    monkeypatch.setattr(presets, "cuda_available", lambda: False)
    assert presets.resolve_rerank("baseline", "auto") == "baseline"


@pytest.mark.parametrize("name", presets.RERANK_VARIANTS)
def test_build_without_cuda_returns_bm25_exp_and_never_loads_model(monkeypatch, capsys, name: str):
    def fail(**kwargs):
        raise AssertionError("不應載入重排模型")

    monkeypatch.setattr(presets, "cuda_available", lambda: False)
    monkeypatch.setattr(presets, "make_cross_encoder_scorer", fail)
    chunks = load_chunks(FIX / "chunks.jsonl")
    expansions = FIX / "expansions.jsonl"

    got = presets.build(name, chunks, expansions=expansions)

    expected = presets.build("bm25-exp", chunks, expansions=expansions)
    assert not isinstance(got, RerankRetriever)
    assert got.search("加退選").hits == expected.search("加退選").hits
    err = capsys.readouterr().err
    assert name in err and "bm25-exp" in err and "CUDA" in err


@pytest.mark.parametrize(("device", "cuda"), [("auto", True), ("cpu", False)])
def test_build_loads_model_with_cuda_or_explicit_cpu(monkeypatch, device: str, cuda: bool):
    devices: list[str] = []

    def fake_scorer(*, device: str):
        devices.append(device)
        return lambda query, docs: [0.0] * len(docs)

    monkeypatch.setattr(presets, "cuda_available", lambda: cuda)
    monkeypatch.setattr(presets, "make_cross_encoder_scorer", fake_scorer)
    got = presets.build(
        "bm25-exp-rerank-rrf",
        load_chunks(FIX / "chunks.jsonl"),
        expansions=FIX / "expansions.jsonl",
        device=device,
    )
    assert isinstance(got, RerankRetriever)
    assert devices == [device]


def test_build_with_injected_scorer_ignores_cuda(monkeypatch):
    monkeypatch.setattr(presets, "cuda_available", lambda: False)
    got = presets.build(
        "bm25-exp-rerank-rrf",
        load_chunks(FIX / "chunks.jsonl"),
        expansions=FIX / "expansions.jsonl",
        scorer=lambda query, docs: [0.0] * len(docs),
    )
    assert isinstance(got, RerankRetriever)


# ---- 正式問答用的入口 rerank_enabled()、rerank_result() ----


def _result(n: int) -> RetrievalResult:
    return _StubBaseRetriever([_make_chunk(i) for i in range(1, n + 1)]).search("問題", k=n)


def _fail_loader(**kwargs):
    # pytest.fail 不是 Exception，rerank_result 的載入失敗處理攔不到
    pytest.fail("不應載入重排模型")


def test_rerank_entry_is_exported():
    assert retrieval.rerank_result is rerank.rerank_result
    assert retrieval.rerank_enabled is rerank.rerank_enabled


def test_rerank_result_matches_rrf_variant():
    """入口和消融變體用同一套排序，分數與名次都相同。"""

    def scorer(query, docs):
        return [float(i) for i in range(len(docs))]

    base = _StubBaseRetriever([_make_chunk(i) for i in range(1, 26)])
    expected = RerankRetriever(base, scorer, top_n=20, rrf_k=60).search("問題", k=25)
    rerank.set_scorer(scorer)
    pool = _result(25)

    got = rerank.rerank_result(pool, k=25)

    assert got.hits == expected.hits
    assert got.latency_ms == pool.latency_ms
    assert rerank.rerank_result(pool, k=5).hits == expected.hits[:5]


def test_rerank_result_uses_list_position_after_filtering():
    """篩選後 rank 可能不連續，BM25 名次以清單位置為準。"""
    full = _result(6)
    filtered = full.model_copy(update={"hits": full.hits[3:]})
    rerank.set_scorer(lambda query, docs: [1.0, 2.0, 3.0])
    hits = rerank.rerank_result(filtered, k=3).hits
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 63)
    assert [h.rank for h in hits] == [1, 2, 3]


def test_rerank_result_without_hits_skips_model(monkeypatch):
    monkeypatch.setenv(rerank.RERANK_ENV, "1")
    monkeypatch.setattr(rerank, "cuda_available", lambda: True)
    monkeypatch.setattr(rerank, "make_cross_encoder_scorer", _fail_loader)
    empty = _result(0)
    assert rerank.rerank_result(empty, k=5) == empty


def test_rerank_result_rejects_bad_k():
    with pytest.raises(ValueError, match="k 必須"):
        rerank.rerank_result(_result(2), k=0)


@pytest.mark.parametrize("value", [None, "", "0", " 0 "])
def test_rerank_disabled_never_checks_cuda(monkeypatch, value: str | None):
    def fail() -> bool:
        raise AssertionError("開關關閉時不應檢查 CUDA")

    if value is not None:
        monkeypatch.setenv(rerank.RERANK_ENV, value)
    monkeypatch.setattr(rerank, "cuda_available", fail)
    monkeypatch.setattr(rerank, "make_cross_encoder_scorer", _fail_loader)
    pool = _result(6)
    assert rerank.rerank_enabled() is False
    assert rerank.rerank_result(pool, k=5).hits == pool.hits[:5]


def test_rerank_without_cuda_warns_once_and_keeps_order(monkeypatch, caplog):
    monkeypatch.setenv(rerank.RERANK_ENV, "1")
    monkeypatch.setattr(rerank, "cuda_available", lambda: False)
    monkeypatch.setattr(rerank, "make_cross_encoder_scorer", _fail_loader)
    pool = _result(6)
    for _ in range(2):
        assert rerank.rerank_enabled() is False
        assert rerank.rerank_result(pool, k=5).hits == pool.hits[:5]
    assert caplog.text.count("CUDA") == 1


def test_rerank_env_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv(rerank.RERANK_ENV, "yes")
    with pytest.raises(ValueError, match="REGRAG_RERANK"):
        rerank.rerank_enabled()


def test_concurrent_requests_load_once_and_score_one_at_a_time(monkeypatch):
    loads: list[str] = []
    active = 0
    overlapped = False

    def scorer(query, docs):
        nonlocal active, overlapped
        active += 1
        overlapped |= active > 1
        time.sleep(0.005)
        active -= 1
        return [0.0] * len(docs)

    def loader(*, device: str):
        loads.append(device)
        time.sleep(0.02)
        return scorer

    monkeypatch.setenv(rerank.RERANK_ENV, "1")
    monkeypatch.setattr(rerank, "cuda_available", lambda: True)
    monkeypatch.setattr(rerank, "make_cross_encoder_scorer", loader)
    pool = _result(3)
    barrier = threading.Barrier(8)
    done: list[RetrievalResult] = []

    def worker() -> None:
        barrier.wait()
        done.append(rerank.rerank_result(pool, k=2))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert loads == ["cuda"]
    assert len(done) == 8
    assert not overlapped


def _enable(monkeypatch, loader) -> None:
    monkeypatch.setenv(rerank.RERANK_ENV, "1")
    monkeypatch.setattr(rerank, "cuda_available", lambda: True)
    monkeypatch.setattr(rerank, "make_cross_encoder_scorer", loader)


def test_load_failure_keeps_order_and_stops_retrying(monkeypatch, caplog):
    """模型下載或載入失敗：照原順序回答、不回報重排，之後的請求也不再重試載入。"""
    loads: list[str] = []

    def loader(*, device: str):
        loads.append(device)
        raise OSError("下載失敗")

    _enable(monkeypatch, loader)
    pool = _result(6)
    reports: list[str] = []
    for _ in range(2):
        got = rerank.rerank_result(pool, k=5, on_rerank=lambda: reports.append("reranked"))
        assert got.hits == pool.hits[:5]
    assert loads == ["cuda"]
    assert reports == []
    assert rerank.rerank_enabled() is False
    assert "載入失敗" in caplog.text


def test_scoring_failure_keeps_order_for_that_query_only(caplog):
    """打分失敗（例如 CUDA OOM）只影響這一題，下一題照樣重排。"""
    calls: list[str] = []

    def scorer(query, docs):
        calls.append(query)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return [float(i) for i in range(len(docs))]

    rerank.set_scorer(scorer)
    pool = _result(3)
    reports: list[str] = []

    first = rerank.rerank_result(pool, k=3, on_rerank=lambda: reports.append("reranked"))
    assert first.hits == pool.hits
    assert reports == []
    assert "重排失敗" in caplog.text

    second = rerank.rerank_result(pool, k=3, on_rerank=lambda: reports.append("reranked"))
    assert second.hits != pool.hits
    assert reports == ["reranked"]


def test_on_rerank_reports_after_scoring():
    rerank.set_scorer(lambda query, docs: [0.0] * len(docs))
    reports: list[str] = []
    rerank.rerank_result(_result(3), k=2, on_rerank=lambda: reports.append("reranked"))
    assert reports == ["reranked"]


def test_prepare_rerank_loads_model_before_first_query(monkeypatch):
    loads: list[str] = []

    def loader(*, device: str):
        loads.append(device)
        return lambda query, docs: [0.0] * len(docs)

    _enable(monkeypatch, loader)
    assert rerank.prepare_rerank() is True
    assert loads == ["cuda"]
    rerank.rerank_result(_result(3), k=2)
    assert loads == ["cuda"]


def test_prepare_rerank_when_off_skips_model(monkeypatch):
    monkeypatch.setattr(rerank, "make_cross_encoder_scorer", _fail_loader)
    assert rerank.prepare_rerank() is False


def test_prepare_rerank_load_failure_turns_rerank_off(monkeypatch, caplog):
    def loader(*, device: str):
        raise RuntimeError("CUDA out of memory")

    _enable(monkeypatch, loader)
    assert rerank.prepare_rerank() is False
    assert rerank.rerank_enabled() is False
    assert "載入失敗" in caplog.text


def test_rerank_enabled_answers_while_another_query_is_scoring():
    """打分時其他請求問開關不用等模型的鎖。"""
    started, release = threading.Event(), threading.Event()

    def scorer(query, docs):
        started.set()
        release.wait(5)
        return [0.0] * len(docs)

    rerank.set_scorer(scorer)
    worker = threading.Thread(target=rerank.rerank_result, args=(_result(3),))
    worker.start()
    try:
        assert started.wait(5)
        answered: list[bool] = []
        probe = threading.Thread(target=lambda: answered.append(rerank.rerank_enabled()))
        probe.start()
        probe.join(1)
        assert answered == [True]
    finally:
        release.set()
        worker.join()
