"""重排檢索器測試。只用 fake- 假資料與假打分函式，不載入模型、不連網。"""

import builtins
from pathlib import Path

import pytest

from regrag.ingest import load_chunks
from regrag.retrieval import presets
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
