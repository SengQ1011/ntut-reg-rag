"""② 斷詞、倒排索引、BM25、檢索器與 search()。只用 tests/fixtures 的假資料。

tests/fixtures/chunks.jsonl 只有兩條：
- fake-xueze#art1「學生學期學業成績不及格學分達修習學分二分之一者，應予輔導。」
- fake-xuanke#art3「學生加退選應於規定期間內於線上辦理。」
"""

import json
import math
from pathlib import Path

import pytest

from regrag.ingest import load_chunks
from regrag.retrieval import bm25
from regrag.retrieval.bm25 import BM25Retriever, bigram_tokenize, build_index, char_tokenize
from regrag.schemas import Hit

FIX = Path(__file__).parent / "fixtures"
CHUNKS = FIX / "chunks.jsonl"


@pytest.fixture
def chunks():
    return load_chunks(CHUNKS)


@pytest.fixture
def retriever(chunks):
    return BM25Retriever(chunks)


# ---- 斷詞 ----


def test_normalize_fullwidth_and_case():
    assert bm25.normalize("ＴＯＥＩＣ５５０") == "toeic550"


def test_char_tokenize():
    assert char_tokenize("休學，ＴＯＥＩＣ550分！") == ["休", "學", "toeic", "550", "分"]


def test_bigram_tokenize():
    assert bigram_tokenize("休學期，ok") == ["休", "學", "期", "休學", "學期", "ok"]


def test_ling_is_cjk():
    """「〇」(U+3007) 不在 CJK 統一漢字區，要算漢字，「一〇三」不能被切斷。"""
    assert bigram_tokenize("一〇三學年") == [
        "一", "〇", "三", "學", "年", "一〇", "〇三", "三學", "學年",
    ]  # fmt: skip
    assert bm25.has_cjk("〇") and not bm25.has_cjk("toeic 550")


def test_tokenize_punctuation_only():
    assert char_tokenize("，。！？ ") == []
    assert bigram_tokenize("，。！？ ") == []


# ---- 倒排索引 ----


def test_build_index():
    idx = build_index([["a", "b", "a"], ["b"], []])
    assert idx.postings == {"a": [(0, 2)], "b": [(0, 1), (1, 1)]}
    assert idx.doc_lens == [3, 1, 0]
    assert idx.n_docs == 3
    assert idx.avgdl == pytest.approx(4 / 3)


def test_empty_index():
    idx = build_index([])
    assert idx.avgdl == 0.0
    assert bm25.score(idx, ["a"]) == {}


# ---- BM25 ----


def test_idf_always_positive():
    assert bm25.idf(10, 10) > 0  # df = N 時課本公式會是負數
    assert bm25.idf(10, 1) > bm25.idf(10, 5)


def test_bm25_hand_computed():
    idx = build_index([["a", "b", "a"], ["b"], []])
    k1, b, avgdl = 1.5, 0.75, 4 / 3
    idf_a = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1)
    idf_b = math.log((3 - 2 + 0.5) / (2 + 0.5) + 1)

    def term(w, tf, dl):
        return w * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))

    scores = bm25.score(idx, ["a", "b"], k1, b)
    assert scores[0] == pytest.approx(term(idf_a, 2, 3) + term(idf_b, 1, 3))
    assert scores[1] == pytest.approx(term(idf_b, 1, 1))
    assert 2 not in scores  # 沒命中的 doc 不出現


def _reference_bm25(docs: list[list[str]], query: list[str], k1: float, b: float) -> list[float]:
    """不經倒排索引、直接照公式逐篇算，用來對照。"""
    n = len(docs)
    avgdl = sum(map(len, docs)) / n
    out = []
    for d in docs:
        s = 0.0
        for t in query:
            tf = d.count(t)
            if tf:
                df = sum(t in x for x in docs)
                w = math.log((n - df + 0.5) / (df + 0.5) + 1)
                s += w * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
        out.append(s)
    return out


def _queries() -> list[str]:
    lines = CHUNKS.with_name("dev.jsonl").read_text(encoding="utf-8").splitlines()
    dev = [json.loads(line)["query"] for line in lines if line.strip()]
    return dev + ["學生加退選", "學分 學分", "輔導"]


@pytest.mark.parametrize("k1,b", [(1.5, 0.75), (1.2, 0.5), (2.0, 1.0)])
@pytest.mark.parametrize("tokenizer", [char_tokenize, bigram_tokenize])
@pytest.mark.parametrize("query", _queries())
def test_bm25_matches_reference(chunks, query, tokenizer, k1, b):
    docs = [tokenizer(c.text) for c in chunks]
    q = tokenizer(query)
    ref = _reference_bm25(docs, q, k1, b)
    ours = bm25.score(build_index(docs), q, k1, b)
    for i, expected in enumerate(ref):
        assert ours.get(i, 0.0) == pytest.approx(expected, abs=1e-6)
    ref_top = sorted((i for i, s in enumerate(ref) if s > 0), key=lambda i: (-ref[i], i))
    assert [i for i, _ in bm25.top_k(ours, 10)] == ref_top[:10]


def test_repeated_query_term_counts_twice():
    idx = build_index([["a"], ["b"]])
    assert bm25.score(idx, ["a", "a"])[0] == pytest.approx(2 * bm25.score(idx, ["a"])[0])


def test_top_k_tie_break_by_doc_order():
    assert bm25.top_k({2: 1.0, 0: 1.0, 1: 3.0}, 2) == [(1, 3.0), (0, 1.0)]


# ---- 檢索器 ----


def test_search_result_contract(retriever, chunks):
    result = retriever.search("學生加退選", k=2)
    assert result.query == "學生加退選"
    assert result.retriever == "bm25"
    assert len(result.hits) == 2  # 兩條都有「學生」
    assert result.latency_ms >= 0
    by_id = {c.chunk_id: c for c in chunks}
    for pos, hit in enumerate(result.hits):
        assert hit.rank == pos + 1
        assert hit.chunk == by_id[hit.chunk_id]  # 帶出的是建索引用的同一份 chunk
    assert result.hits[0].chunk_id == "fake-xuanke#art3"
    assert result.hits[0].score > result.hits[1].score


def test_k_limits_hits(retriever):
    assert len(retriever.search("學生", k=1).hits) == 1


def test_only_matching_chunks_returned(retriever):
    # 「輔導」只出現在一條，k 再大也只回一筆
    assert [h.chunk_id for h in retriever.search("輔導", k=10).hits] == ["fake-xueze#art1"]


def test_no_match_returns_empty(retriever):
    assert retriever.search("ＸＹＺ？", k=5).hits == []


def test_title_not_indexed(retriever):
    # 「測試」只出現在 doc_title，不在條文內容
    assert retriever.search("測試", k=5).hits == []


def test_index_does_not_change_chunk_text(chunks):
    before = [c.text for c in chunks]
    BM25Retriever(chunks)
    assert [c.text for c in chunks] == before


def test_bad_k_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("學生", k=0)


def test_duplicate_chunk_id_rejected(chunks):
    with pytest.raises(ValueError):
        BM25Retriever([chunks[0], chunks[0]])


# ---- 對外 search() ----


def test_module_search_uses_injected_retriever(chunks):
    bm25.set_retriever(BM25Retriever(chunks, char_tokenize))
    try:
        assert bm25.search("加退選", k=2).hits[0].chunk_id == "fake-xuanke#art3"
    finally:
        bm25.set_retriever(None)


def test_default_search_loads_chunks_from_env(monkeypatch):
    monkeypatch.setenv(bm25.CHUNKS_ENV, str(CHUNKS))
    bm25.set_retriever(None)
    try:
        result = bm25.search("加退選", k=3)
        assert result.hits[0].chunk_id == "fake-xuanke#art3"
        assert all(h.chunk.doc_id.startswith("fake-") for h in result.hits)
    finally:
        bm25.set_retriever(None)


# ---- 項級 MaxP 與 RRF 融合 ----


def test_split_paragraphs_drops_blank_lines():
    assert bm25.split_paragraphs("第一項\n\n  第二項  \n") == ["第一項", "第二項"]
    assert bm25.split_paragraphs("   ") == ["   "]


def test_paragraph_maxp_deduplicates_and_keeps_original_chunk(chunks):
    long_text = "第一項說明預選流程與時間\n第二項說明期中撤選\n第三項期中撤選截止於第十二週"
    multi = chunks[0].model_copy(update={"chunk_id": "fake-multi#art1", "text": long_text})
    other = chunks[1].model_copy(update={"chunk_id": "fake-multi#art2", "text": "一般修課規定"})
    ret = bm25.ParagraphMaxPRetriever([multi, other], doc_text=bm25.text_only)
    hits = ret.search("期中撤選", k=5).hits
    assert [h.chunk_id for h in hits] == ["fake-multi#art1"]
    assert hits[0].rank == 1
    assert hits[0].chunk.text == long_text


def test_rrf_fuse_orders_by_reciprocal_rank_sum(chunks):
    c1, c2 = chunks[0], chunks[1]
    r1 = [
        Hit(chunk_id=c1.chunk_id, score=10.0, rank=1, chunk=c1),
        Hit(chunk_id=c2.chunk_id, score=8.0, rank=2, chunk=c2),
    ]
    r2 = [Hit(chunk_id=c2.chunk_id, score=9.0, rank=1, chunk=c2)]
    fused = bm25.rrf_fuse([r1, r2], k_rrf=60, k=2)
    assert [h.chunk_id for h in fused] == [c2.chunk_id, c1.chunk_id]
    assert [h.rank for h in fused] == [1, 2]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)


def test_rrf_retriever_combines_article_and_maxp(chunks):
    art = BM25Retriever(chunks, doc_text=bm25.chapter_and_text)
    para = bm25.ParagraphMaxPRetriever(chunks, doc_text=bm25.chapter_and_text)
    fused = bm25.RRFRetriever([art, para])
    res = fused.search("加退選", k=2)
    assert res.retriever == "bm25"
    assert res.hits[0].chunk_id == "fake-xuanke#art3"


# ---- 分欄計分 BM25F ----


def test_bm25f_single_field_matches_bm25(chunks):
    plain = BM25Retriever(chunks, doc_text=bm25.text_only)
    fielded = bm25.BM25FRetriever(chunks, {"text": bm25.text_only})
    for query in ("學分", "加退選", "不及格"):
        p_hits = plain.search(query, k=5).hits
        f_hits = fielded.search(query, k=5).hits
        assert [h.chunk_id for h in f_hits] == [h.chunk_id for h in p_hits]
        for fh, ph in zip(f_hits, p_hits, strict=True):
            assert fh.score == pytest.approx(ph.score)


def test_bm25f_field_weights_affect_ranking(chunks):
    title_match = chunks[0].model_copy(
        update={
            "chunk_id": "fake-w#art1",
            "doc_title": "休學辦法",
            "chapter": None,
            "text": "一般規定",
        }
    )
    text_match = chunks[1].model_copy(
        update={
            "chunk_id": "fake-w#art2",
            "doc_title": "一般辦法",
            "chapter": None,
            "text": "休學規定",
        }
    )
    fields = bm25.default_field_extractors()
    hi_title = bm25.BM25FRetriever(
        [title_match, text_match], fields, weights={"title": 3.0, "chapter": 1.0, "text": 1.0}
    )
    hi_text = bm25.BM25FRetriever(
        [title_match, text_match], fields, weights={"title": 0.5, "chapter": 1.0, "text": 3.0}
    )
    assert hi_title.search("休學", k=2).hits[0].chunk_id == "fake-w#art1"
    assert hi_text.search("休學", k=2).hits[0].chunk_id == "fake-w#art2"


def test_rrf_invalid_params_rejected(chunks):
    art = BM25Retriever(chunks)
    with pytest.raises(ValueError):
        bm25.rrf_fuse([], k=0)
    with pytest.raises(ValueError):
        bm25.rrf_fuse([], k_rrf=-1)
    with pytest.raises(ValueError):
        bm25.RRFRetriever([])
    with pytest.raises(ValueError):
        bm25.RRFRetriever([art], k_rrf=-1)
    with pytest.raises(ValueError):
        bm25.RRFRetriever([art], pool_k=0)


def test_rrf_retriever_fetches_at_least_k_when_pool_k_smaller(chunks):
    art = BM25Retriever(chunks, doc_text=bm25.text_only)
    fused = bm25.RRFRetriever([art], pool_k=1)
    hits = fused.search("學生", k=2).hits
    assert len(hits) == 2


def test_bm25f_rejects_unknown_weight_and_b_map_keys(chunks):
    fields = bm25.default_field_extractors()
    with pytest.raises(ValueError, match="titel"):
        bm25.BM25FRetriever(chunks, fields, weights={"titel": 2.0})
    with pytest.raises(ValueError, match="exp"):
        bm25.BM25FRetriever(chunks, fields, b_map={"exp": 0.5})


def test_bm25f_with_exp_field_and_custom_b(chunks):
    expansions = {chunks[0].chunk_id: ["退學標準"]}
    fields = bm25.default_field_extractors(expansions)
    r_b0 = bm25.BM25FRetriever(chunks, fields, b=0.0)
    r_b1 = bm25.BM25FRetriever(chunks, fields, b=1.0)
    assert r_b0.search("退學", k=2).hits[0].chunk_id == chunks[0].chunk_id
    # b=0 與 b=1 對不同長度條文的正規化結果不同
    s0 = r_b0.search("學生", k=2).hits[0].score
    s1 = r_b1.search("學生", k=2).hits[0].score
    assert s0 != pytest.approx(s1)


# ---- PRF 與混合斷詞 ----


def test_prf_expands_from_top_docs_and_keeps_original_query_terms(chunks):
    base = BM25Retriever(chunks, doc_text=bm25.text_only)
    prf = bm25.PRFRetriever(base, top_docs=1, fb_terms=4, alpha=0.75)
    orig_terms = set(base.query_tokens("加退選"))
    expanded = prf.expand_terms("加退選")
    assert orig_terms <= set(expanded)
    # 回饋詞只應來自命中的 top-1
    art1_only = set(base.tokenizer(chunks[0].text)) - set(base.tokenizer(chunks[1].text))
    assert not (set(expanded) & art1_only)
    hits = prf.search("加退選", k=2).hits
    assert hits[0].chunk_id == "fake-xuanke#art3"


def test_prf_filters_out_docs_without_original_query_match(chunks):
    art1 = chunks[0].model_copy(update={"chunk_id": "fake-a#1", "text": "加退選線上辦理"})
    art2 = chunks[0].model_copy(update={"chunk_id": "fake-b#2", "text": "僅供線上查詢"})
    base = BM25Retriever([art1, art2], doc_text=bm25.text_only)
    prf = bm25.PRFRetriever(base, top_docs=1, fb_terms=20, alpha=0.5)
    assert "線上" in prf.expand_terms("加退選")
    assert [h.chunk_id for h in prf.search("加退選", k=10).hits] == ["fake-a#1"]


def test_prf_alpha_one_matches_base_ranking(chunks):
    base = BM25Retriever(chunks, doc_text=bm25.chapter_and_text)
    prf = bm25.PRFRetriever(base, top_docs=2, fb_terms=4, alpha=1.0)
    for query in ("學分", "加退選", "不及格"):
        assert [h.chunk_id for h in prf.search(query, k=5).hits] == [
            h.chunk_id for h in base.search(query, k=5).hits
        ]


def test_weighted_query_terms_and_score_weighted_zero(chunks):
    w = bm25.weighted_query_terms(["學", "學", "學分", "toeic", "550"], unigram_weight=0.25)
    assert w == {"學": 0.5, "學分": 1.0, "toeic": 1.0, "550": 1.0}
    idx = build_index([bigram_tokenize(c.text) for c in chunks])
    assert bm25.score_weighted(idx, {"學分": 0.0}) == {}


def test_prf_rejects_invalid_params(chunks):
    base = BM25Retriever(chunks)
    with pytest.raises(ValueError):
        bm25.PRFRetriever(base, top_docs=0)
    with pytest.raises(ValueError):
        bm25.PRFRetriever(base, fb_terms=0)
    with pytest.raises(ValueError):
        bm25.PRFRetriever(base, alpha=1.5)


def test_hybrid_unigram_weight_one_matches_standard_bm25(chunks):
    plain = BM25Retriever(chunks, doc_text=bm25.chapter_and_text)
    weighted_one = BM25Retriever(chunks, doc_text=bm25.chapter_and_text, unigram_weight=1.0)
    weighted_quarter = BM25Retriever(chunks, doc_text=bm25.chapter_and_text, unigram_weight=0.25)
    for query in ("學分", "加退選", "不及格"):
        p_hits = plain.search(query, k=5).hits
        w1_hits = weighted_one.search(query, k=5).hits
        assert [h.chunk_id for h in w1_hits] == [h.chunk_id for h in p_hits]
        for wh, ph in zip(w1_hits, p_hits, strict=True):
            assert wh.score == pytest.approx(ph.score)
    # unigram_weight=0.25 應降低單字查詢得分
    s1 = plain.search("學", k=2).hits[0].score
    s25 = weighted_quarter.search("學", k=2).hits[0].score
    assert s25 == pytest.approx(s1 * 0.25)
    with pytest.raises(ValueError):
        BM25Retriever(chunks, unigram_weight=-0.1)


# ---- 同文折疊 FoldRetriever ----


def _dup_chunks(chunks):
    base_art = chunks[0]
    c_u = base_art.model_copy(
        update={"chunk_id": "fake-dup#art1", "doc_id": "fake-dup", "chapter": "大學部"}
    )
    c_e = base_art.model_copy(
        update={"chunk_id": "fake-dup#art2", "doc_id": "fake-dup", "chapter": "進修部"}
    )
    c_g = base_art.model_copy(
        update={"chunk_id": "fake-dup#art3", "doc_id": "fake-dup", "chapter": "研究所"}
    )
    other = chunks[1].model_copy(
        update={
            "chunk_id": "fake-dup#art4",
            "doc_id": "fake-dup",
            "chapter": "通則",
            "text": "學生不及格科目得依規定重修。",
        }
    )
    return [c_u, c_e, c_g, other]


def test_fold_picks_highest_scoring_representative_and_demotes_others(chunks):
    pool = _dup_chunks(chunks)
    base = BM25Retriever(pool, doc_text=bm25.chapter_and_text)
    folded = bm25.FoldRetriever(base, pool_k=10)
    hits = folded.search("進修部 不及格", k=4).hits
    assert [h.chunk_id for h in hits[:2]] == ["fake-dup#art2", "fake-dup#art4"]
    assert {h.chunk_id for h in hits[2:]} == {"fake-dup#art1", "fake-dup#art3"}
    assert [h.rank for h in hits] == [1, 2, 3, 4]
    assert hits[0].chunk.text == pool[1].text
    assert hits[2].score >= hits[3].score


def test_fold_without_duplicates_matches_base_exactly(chunks):
    base = BM25Retriever(chunks, doc_text=bm25.chapter_and_text)
    base_hits = base.search("學生", k=5).hits
    hits = bm25.FoldRetriever(base).search("學生", k=5).hits
    assert [(h.chunk_id, h.rank, h.score) for h in hits] == [
        (h.chunk_id, h.rank, h.score) for h in base_hits
    ]


def test_fold_rejects_invalid_params(chunks):
    base = BM25Retriever(chunks)
    with pytest.raises(ValueError, match="pool_k"):
        bm25.FoldRetriever(base, pool_k=0)
    with pytest.raises(ValueError, match="k 必須"):
        bm25.FoldRetriever(base).search("學生", k=0)
