"""② RetrievalResult.query_terms：BM25 實際拿去算分的查詢詞（網頁除錯模式用）。

假條文 tests/fixtures/chunks.jsonl：
- fake-xueze#art1「學生學期學業成績不及格學分達修習學分二分之一者，應予輔導。」
- fake-xuanke#art3「學生加退選應於規定期間內於線上辦理。」
假詞庫 tests/fixtures/userdict.txt：校務詞「加退選」「二分之一」；被當 => 不及格、一半 => 二分之一
"""

from pathlib import Path

import pytest

from regrag.ingest import load_chunks
from regrag.retrieval import bm25
from regrag.retrieval import lexicon as lx
from regrag.retrieval.bm25 import BM25Retriever
from regrag.schemas import RetrievalResult

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def retriever() -> BM25Retriever:
    lex = lx.load_lexicon(FIX / "userdict.txt")
    return BM25Retriever(
        load_chunks(FIX / "chunks.jsonl"),
        tokenizer=lx.make_tokenizer(lex),
        query_expander=lx.make_expander(lex),
    )


def by_term(result: RetrievalResult) -> dict:
    return {t.term: t for t in result.query_terms}


def test_kinds(retriever: BM25Retriever):
    terms = by_term(retriever.search("被當了加退選ＴＯＥＩＣ"))
    assert terms["被"].kind == "char"
    assert terms["被當"].kind == "bigram"
    assert terms["加退選"].kind == "lexicon"
    assert terms["toeic"].kind == "ascii"  # normalize 後的詞：全形轉半形、轉小寫
    assert lx.MIN_TERM_LEN == 3  # term_kind 照長度分 lexicon；詞庫門檻改了要一起改


def test_expanded_terms_marked_synonym(retriever: BM25Retriever):
    terms = by_term(retriever.search("被當了"))
    assert {terms[t].source for t in ["被", "被當", "當了"]} == {"query"}
    assert {terms[t].source for t in ["不", "及格", "不及"]} == {"synonym"}


def test_synonym_lexicon_term(retriever: BM25Retriever):
    # 「一半」擴展成「二分之一」：補上的詞也會被詞庫認出來，標 lexicon＋synonym
    t = by_term(retriever.search("一半"))["二分之一"]
    assert (t.kind, t.source) == ("lexicon", "synonym")


def test_term_already_in_query_stays_query(retriever: BM25Retriever):
    # 問句本來就有「不及格」，擴展又補一次：只要原句斷詞有，就算 query
    terms = by_term(retriever.search("被當不及格"))
    assert terms["及格"].source == "query"
    assert terms["及格"].count == 2  # 原句一次＋擴展一次，BM25 兩次都算


def test_count_and_first_occurrence_order(retriever: BM25Retriever):
    result = retriever.search("學生學生")
    assert [(t.term, t.count) for t in result.query_terms] == [
        ("學", 2),
        ("生", 2),
        ("學生", 2),
        ("生學", 1),
    ]


def test_order_follows_tokenizer_output(retriever: BM25Retriever):
    query = "被當了加退選"
    tokens = retriever.query_tokens(query)
    terms = retriever.search(query).query_terms
    assert [t.term for t in terms] == list(dict.fromkeys(tokens))


def test_df_and_idf_match_scoring(retriever: BM25Retriever):
    terms = by_term(retriever.search("學生加退選"))
    n = retriever.index.n_docs
    for t in terms.values():
        assert t.df == len(retriever.index.postings.get(t.term, []))
        assert t.idf == bm25.idf(n, t.df)
    assert terms["學生"].df == 2 and terms["加退選"].df == 1
    # 單一查詢詞的分數就是 idf × tf 那一項：和 score() 用的是同一個 idf
    (doc, s), *_ = bm25.score(retriever.index, ["加退選"], retriever.k1, retriever.b).items()
    tf = dict(retriever.index.postings["加退選"])[doc]
    norm = retriever.k1 * (
        1 - retriever.b + retriever.b * retriever.index.doc_lens[doc] / retriever.index.avgdl
    )
    assert s == pytest.approx(terms["加退選"].idf * tf * (retriever.k1 + 1) / (tf + norm))


def test_term_not_in_index_has_zero_df(retriever: BM25Retriever):
    result = retriever.search("宿舍養貓")
    assert result.hits == []
    assert {t.df for t in result.query_terms} == {0}
    assert [t.term for t in result.query_terms][:2] == ["宿", "舍"]  # 沒命中照樣回傳


def test_no_terms_for_punctuation_only_query(retriever: BM25Retriever):
    assert retriever.search("？？").query_terms == []


def test_module_search_returns_query_terms(retriever: BM25Retriever):
    """模組層 search() 不經過 BM25Retriever.search()，也要帶 query_terms。"""
    bm25.set_retriever(retriever)
    try:
        result = bm25.search("被當")
    finally:
        bm25.set_retriever(None)
    assert result.query_terms == retriever.search("被當").query_terms


def test_old_result_without_query_terms_still_loads(retriever: BM25Retriever):
    """舊的 request log 沒有 query_terms，讀回來是空 list。"""
    data = retriever.search("學生").model_dump(mode="json")
    del data["query_terms"]
    assert RetrievalResult.model_validate(data).query_terms == []


def test_query_terms_method_matches_search(retriever: BM25Retriever):
    query = "被當了加退選"
    assert retriever.query_terms(query) == retriever.search(query).query_terms
