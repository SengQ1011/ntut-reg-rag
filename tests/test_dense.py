"""向量檢索測試。只用 fake- 假資料與假編碼函式，不載入模型、不連網。"""

import builtins
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from regrag.ingest import load_chunks
from regrag.retrieval import presets
from regrag.retrieval.bm25 import BM25Retriever, RRFRetriever
from regrag.retrieval.dense import (
    DENSE_MODELS,
    RETRIEVAL_TASK,
    DenseRetriever,
    dense_doc_text,
    dense_model_key,
    encode_with_cache,
    last_token_index,
    make_dense_encoder,
)
from regrag.schemas import Chunk

FIX = Path(__file__).parent / "fixtures"

# 假編碼：每個維度數一個字出現幾次
VOCAB = "成績不及格加退選線上宿舍"


class FakeEncoder:
    """數字元的假編碼函式，記錄每次被叫時收到的文字。"""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.array([[t.count(ch) for ch in VOCAB] for t in texts], dtype=np.float32)


def _chunk(idx: int, text: str, *, chapter: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"fake-doc#art{idx}",
        doc_id="fake-doc",
        doc_title=f"假法規{idx}",
        article_no=f"第{idx}條",
        text=text,
        source_url="https://example.com/fake.pdf",
        office="教務處",
        amended_date=None,
        applies_to=None,
        raw_sha256="0" * 64,
        chapter=chapter,
    )


@pytest.fixture
def chunks() -> list[Chunk]:
    return load_chunks(FIX / "chunks.jsonl")


def test_dense_doc_text_joins_fields_without_mutating_chunk():
    c = _chunk(1, "條文內容", chapter="第一章 總則")
    assert dense_doc_text(c) == "假法規1 第一章 總則 條文內容"
    assert c.text == "條文內容"


def test_search_ranks_by_cosine_and_labels_dense(chunks):
    r = DenseRetriever(chunks, FakeEncoder())
    res = r.search("成績不及格會怎樣？", k=10)
    assert res.retriever == "dense"
    assert res.query == "成績不及格會怎樣？"
    assert [h.chunk_id for h in res.hits][0] == "fake-xueze#art1"
    assert [h.rank for h in res.hits] == list(range(1, len(res.hits) + 1))
    scores = [h.score for h in res.hits]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(1.0, abs=0.5)  # cosine 不會超過 1
    assert all(-1.0 - 1e-6 <= s <= 1.0 + 1e-6 for s in scores)
    assert res.latency_ms >= 0


def test_search_returns_at_most_k_and_rejects_bad_k(chunks):
    r = DenseRetriever(chunks, FakeEncoder())
    assert len(r.search("加退選", k=1).hits) == 1
    assert len(r.search("加退選", k=50).hits) == len(chunks)
    with pytest.raises(ValueError, match="k"):
        r.search("加退選", k=0)


def test_ties_keep_chunk_order():
    cs = [_chunk(i, "成績") for i in range(1, 4)]
    r = DenseRetriever(cs, FakeEncoder())
    assert [h.chunk_id for h in r.rank("成績", k=3)] == [c.chunk_id for c in cs]


def test_encodes_docs_once_and_each_query_once(chunks):
    enc = FakeEncoder()
    r = DenseRetriever(chunks, enc)
    assert enc.calls == [[dense_doc_text(c) for c in chunks]]
    r.search("成績", k=2)
    r.search("加退選", k=2)
    assert enc.calls[1:] == [["成績"], ["加退選"]]


def test_given_doc_vectors_skip_doc_encoding(chunks):
    enc = FakeEncoder()
    vectors = FakeEncoder()([dense_doc_text(c) for c in chunks])
    r = DenseRetriever(chunks, enc, doc_vectors=vectors)
    assert enc.calls == []
    assert r.search("加退選", k=1).hits[0].chunk_id == "fake-xuanke#art3"


def test_doc_vectors_shape_must_match_chunks(chunks):
    with pytest.raises(ValueError, match="向量"):
        DenseRetriever(chunks, FakeEncoder(), doc_vectors=np.zeros((len(chunks) + 1, 3)))
    with pytest.raises(ValueError, match="向量"):
        DenseRetriever(chunks, FakeEncoder(), doc_vectors=np.zeros(len(chunks)))


def test_query_dims_must_match_docs(chunks):
    r = DenseRetriever(chunks, FakeEncoder(), doc_vectors=np.ones((len(chunks), 3)))
    with pytest.raises(ValueError, match="維度"):
        r.search("成績", k=1)


def test_duplicate_chunk_ids_rejected():
    c = _chunk(1, "成績")
    with pytest.raises(ValueError, match="chunk_id"):
        DenseRetriever([c, c], FakeEncoder())


def test_zero_vectors_score_zero_without_nan(chunks):
    r = DenseRetriever(chunks, FakeEncoder())
    hits = r.search("完全無關的問題", k=5).hits  # 一個字都不在 VOCAB 裡
    assert [h.score for h in hits] == [0.0] * len(hits)


def test_encode_with_cache_reuses_file_until_text_or_model_changes(tmp_path, chunks):
    path = tmp_path / "dense.npz"
    enc = FakeEncoder()
    first = encode_with_cache(chunks, enc, path, model_key="m1")
    assert path.exists()
    assert len(enc.calls) == 1

    again = encode_with_cache(chunks, enc, path, model_key="m1")
    assert len(enc.calls) == 1  # 讀快取，不再編碼
    np.testing.assert_array_equal(first, again)

    encode_with_cache(chunks, enc, path, model_key="m2")
    assert len(enc.calls) == 2  # 換模型就重編

    edited = [chunks[0].model_copy(update={"text": "改過的條文"}), *chunks[1:]]
    encode_with_cache(edited, enc, path, model_key="m2")
    assert len(enc.calls) == 3  # 條文改了就重編


def _truncated_npz(tmp_path) -> bytes:
    good = tmp_path / "good.npz"
    np.savez(good, fingerprint=np.array("x"), vectors=np.zeros((2, 2), np.float32))
    raw = good.read_bytes()
    return raw[: len(raw) // 2]


@pytest.mark.parametrize(
    "broken",
    [
        lambda tmp_path: b"not a npz",  # ValueError
        lambda tmp_path: b"",  # 空檔：EOFError
        _truncated_npz,  # 寫到一半：zipfile.BadZipFile
    ],
    ids=["garbage", "empty", "truncated"],
)
def test_encode_with_cache_rebuilds_broken_file(tmp_path, chunks, broken):
    path = tmp_path / "dense.npz"
    path.write_bytes(broken(tmp_path))
    enc = FakeEncoder()
    vectors = encode_with_cache(chunks, enc, path, model_key="m1")
    assert vectors.shape == (len(chunks), len(VOCAB))
    assert len(enc.calls) == 1


def test_dense_model_key_changes_with_settings():
    bge, qwen = DENSE_MODELS["bge-m3"], DENSE_MODELS["qwen3"]
    assert dense_model_key(bge, 2048) != dense_model_key(bge, 512)
    assert dense_model_key(bge, 2048) != dense_model_key(qwen, 2048)


def test_dense_models_follow_model_cards():
    bge, qwen, harrier = (DENSE_MODELS[k] for k in ("bge-m3", "qwen3", "harrier"))
    assert bge.repo == "BAAI/bge-m3"
    assert bge.pooling == "cls"
    assert bge.format_query("被當一半會怎樣？") == "被當一半會怎樣？"
    assert qwen.repo == "Qwen/Qwen3-Embedding-0.6B"
    assert harrier.repo == "microsoft/harrier-oss-v1-0.6b"
    assert qwen.pooling == harrier.pooling == "last"
    # 兩張模型卡的格式差一個空白
    assert qwen.format_query("問") == f"Instruct: {RETRIEVAL_TASK}\nQuery:問"
    assert harrier.format_query("問") == f"Instruct: {RETRIEVAL_TASK}\nQuery: 問"
    assert RETRIEVAL_TASK == (
        "Given a web search query, retrieve relevant passages that answer the query"
    )


def test_format_query_keeps_braces_in_query():
    assert DENSE_MODELS["qwen3"].format_query("{a}").endswith("Query:{a}")


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        ([[1, 1, 1, 0], [1, 1, 1, 1]], [2, 3]),  # 右邊補 padding
        ([[0, 1, 1, 1], [1, 1, 1, 1]], [3, 3]),  # 左邊補 padding
        ([[1, 0, 0, 0]], [0]),
    ],
)
def test_last_token_index_handles_both_padding_sides(mask, expected):
    assert last_token_index(np.array(mask)).tolist() == expected


def test_retriever_formats_queries_but_not_docs(chunks):
    enc = FakeEncoder()
    r = DenseRetriever(chunks, enc, format_query=lambda q: "前綴" + q)
    r.search("成績", k=1)
    assert enc.calls[0] == [dense_doc_text(c) for c in chunks]
    assert enc.calls[1] == ["前綴成績"]


def test_make_dense_encoder_rejects_invalid_args():
    spec = DENSE_MODELS["bge-m3"]
    with pytest.raises(ValueError, match="device"):
        make_dense_encoder(spec, device="tpu")
    with pytest.raises(ValueError, match="max_length"):
        make_dense_encoder(spec, max_length=0)
    with pytest.raises(ValueError, match="batch_size"):
        make_dense_encoder(spec, batch_size=0)


def test_make_dense_encoder_missing_deps_raises_clear_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("torch", "transformers"):
            raise ImportError(f"no {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="uv sync --extra rerank"):
        make_dense_encoder(DENSE_MODELS["bge-m3"])


# ---- presets ----


def test_dense_variants_are_opt_in():
    assert set(presets.DENSE_VARIANTS) == {
        "dense",
        "dense-qwen3",
        "dense-harrier",
        "bm25-exp-dense-rrf",
        "bm25-exp-dense-qwen3-rrf",
        "bm25-exp-dense-harrier-rrf",
    }
    assert presets.dense_variant_model("dense") == "bge-m3"
    assert presets.dense_variant_model("bm25-exp-dense-qwen3-rrf") == "qwen3"
    assert not set(presets.DENSE_VARIANTS) & set(presets.ABLATION_NAMES)
    assert not set(presets.DENSE_VARIANTS) & set(presets.PRESET_NAMES)
    with pytest.raises(ValueError, match="不支援索引存檔"):
        presets.load_or_build("dense", [])


def test_build_dense_uses_injected_encoder(chunks):
    r = presets.build("dense", chunks, encoder=FakeEncoder())
    assert isinstance(r, DenseRetriever)
    assert r.search("加退選", k=1).hits[0].chunk_id == "fake-xuanke#art3"


def test_build_dense_reads_cache_per_model(tmp_path, chunks):
    enc = FakeEncoder()
    presets.build("dense", chunks, encoder=enc, dense_cache_dir=tmp_path)
    presets.build("dense", chunks, encoder=enc, dense_cache_dir=tmp_path)
    assert len(enc.calls) == 1  # 第二次讀快取，只剩查詢會編碼（這裡沒有查詢）
    presets.build("dense-qwen3", chunks, encoder=enc, dense_cache_dir=tmp_path)
    assert len(enc.calls) == 2  # 不同模型各自一個快取檔
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dense-bge-m3.npz", "dense-qwen3.npz"]


def test_build_dense_applies_model_query_prefix(chunks):
    enc = FakeEncoder()
    r = presets.build("dense-harrier", chunks, encoder=enc)
    r.search("成績", k=1)
    assert enc.calls[-1] == [DENSE_MODELS["harrier"].format_query("成績")]


def test_build_hybrid_fuses_bm25_exp_and_dense_with_rrf(chunks):
    exp = FIX / "expansions.jsonl"
    r = presets.build("bm25-exp-dense-rrf", chunks, expansions=exp, encoder=FakeEncoder())
    assert isinstance(r, RRFRetriever)
    assert r.k_rrf == 60
    assert isinstance(r.retrievers[0], BM25Retriever)
    assert isinstance(r.retrievers[1], DenseRetriever)
    res = r.search("被當一半會怎樣？", k=10)
    assert res.retriever == "hybrid"
    bm25 = presets.build("bm25-exp", chunks, expansions=exp).rank("被當一半會怎樣？", 50)
    dense = r.retrievers[1].rank("被當一半會怎樣？", 50)
    expected: dict[str, float] = {}
    for ranking in (bm25, dense):
        for h in ranking:
            expected[h.chunk_id] = expected.get(h.chunk_id, 0.0) + 1 / (60 + h.rank)
    assert {h.chunk_id: h.score for h in res.hits} == pytest.approx(expected)


def test_rrf_retriever_label_defaults_to_bm25(chunks):
    exp = FIX / "expansions.jsonl"
    r = presets.build("bm25-rrf", chunks, expansions=exp)
    assert r.search("加退選", k=1).retriever == "bm25"
