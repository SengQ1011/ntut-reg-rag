"""② 校務詞庫：詞典比對、口語擴展。只用 tests/fixtures 的假資料。"""

from pathlib import Path

import pytest

from regrag.ingest import load_chunks
from regrag.retrieval import lexicon as lx
from regrag.retrieval.bm25 import BM25Retriever, bigram_tokenize

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def lex():
    return lx.load_lexicon(FIX / "userdict.txt")


@pytest.fixture
def chunks():
    return load_chunks(FIX / "chunks.jsonl")


# ---- 讀檔 ----


def test_load_terms_and_synonyms(lex):
    # 兩字的「輔導」不收；校規用詞「二分之一」「不及格」(>=3 字) 也成為校務詞
    assert lex.terms == {"加退選", "二分之一", "不及格"}
    assert lex.synonyms == {"被當": ("不及格",), "一半": ("二分之一",)}
    assert lex.max_len == 4


def test_parse_normalizes_and_merges():
    lex = lx.parse_lexicon(["ＴＯＥＩＣ門檻", "當兵 => 兵役", "當兵 => 服役"])
    assert "toeic門檻" in lex.terms
    assert lex.synonyms["當兵"] == ("兵役", "服役")


@pytest.mark.parametrize("line", ["被當 =>", "=> 不及格", "加退選 停修"])
def test_bad_line_rejected(line):
    with pytest.raises(ValueError):
        lx.parse_lexicon([line])


def test_comments_and_blank_lines_ignored():
    assert lx.parse_lexicon(["# 註解", "", "   "]) == lx.Lexicon()


def test_default_userdict_is_valid():
    lex = lx.load_lexicon()
    assert lex.terms
    assert all(len(t) >= lx.MIN_TERM_LEN for t in lex.terms)
    assert lex.synonyms


# ---- 詞典比對 ----


def test_find_terms_counts_every_occurrence(lex):
    assert lx.find_terms("加退選與加退選", lex) == ["加退選", "加退選"]


def test_find_terms_overlapping(lex):
    assert lx.find_terms("不及格學分達二分之一", lex) == ["不及格", "二分之一"]


def test_find_terms_normalizes(lex):
    assert lx.find_terms("ＡＢ加退選", lex) == ["加退選"]


def test_find_terms_empty_lexicon():
    assert lx.find_terms("加退選", lx.Lexicon()) == []


def test_tokenizer_adds_terms_after_base(lex):
    tok = lx.make_tokenizer(lex)
    base = bigram_tokenize("線上加退選")
    assert tok("線上加退選") == base + ["加退選"]


# ---- 口語擴展 ----


def test_expander_appends_formal_terms(lex):
    expand = lx.make_expander(lex)
    assert expand("被當一半會怎樣") == "被當一半會怎樣 不及格 二分之一"


def test_expander_leaves_other_queries(lex):
    assert lx.make_expander(lex)("加退選期間") == "加退選期間"


def test_expansion_finds_chunk_bigram_misses(lex, chunks):
    """「被當」在條文裡不存在；擴展成「不及格」才命中正確條文。"""
    plain = BM25Retriever(chunks, lx.make_tokenizer(lex))
    expanded = BM25Retriever(chunks, lx.make_tokenizer(lex), query_expander=lx.make_expander(lex))
    assert plain.search("被當", k=5).hits == []
    assert [h.chunk_id for h in expanded.search("被當", k=5).hits] == ["fake-xueze#art1"]


def test_expansion_only_on_query_side(lex, chunks):
    before = [c.text for c in chunks]
    r = BM25Retriever(chunks, lx.make_tokenizer(lex), query_expander=lx.make_expander(lex))
    r.search("被當", k=5)
    assert [c.text for c in r.chunks] == before
    # 索引裡沒有被擴展出來的口語詞
    assert "被當" not in r.index.postings


# ---- review #10 修正 ----


def test_expander_dedupes_targets():
    """「被當掉」同時命中「被當」「當掉」，「不及格」只能接一次（否則權重變兩倍）。"""
    lex = lx.parse_lexicon(["被當 => 不及格", "當掉 => 不及格"])
    assert lx.make_expander(lex)("被當掉怎麼辦") == "被當掉怎麼辦 不及格"


def test_expander_keeps_order_of_distinct_targets():
    lex = lx.parse_lexicon(["被當 => 不及格", "一半 => 二分之一", "當掉 => 不及格"])
    assert lx.make_expander(lex)("被當掉一半") == "被當掉一半 不及格 二分之一"


def test_alnum_only_terms_not_added():
    """純英數的詞基本斷詞已整段切成一個詞，再收進校務詞會被算兩次。"""
    lex = lx.parse_lexicon(["toeic", "550", "ＴＯＥＩＣ門檻", "英檢 => toeic"])
    assert lex.terms == {"toeic門檻"}
    assert lex.synonyms["英檢"] == ("toeic",)  # 口語擴展的目標仍可是英數
    tok = lx.make_tokenizer(lex)
    assert tok("toeic 550").count("toeic") == 1


# ---- 查詢時拿掉問句用語 ----


def test_strip_question_words_longest_first():
    # 「可不可以」要整個拿掉，不能先被「可以」切掉而留下「可不」
    assert lx.strip_question_words("可不可以停修").split() == ["停修"]


def test_strip_question_words_leaves_space_between():
    """換成空白，前後兩個字不會被接成一個不存在的兩字詞（「轉系」「申請」中間不會出現「系申」）。"""
    tokens = bigram_tokenize(lx.strip_question_words("我想轉系可以申請嗎"))
    assert "系申" not in tokens and "轉系" in tokens and "申請" in tokens
    assert "可以" not in tokens and "我" not in tokens


def test_strip_question_words_keeps_content_words():
    # 不收「他」「了」這類單字，「其他」「了解」不能被拆壞
    assert lx.strip_question_words("有其他證明") == "有其他證明"
    assert lx.strip_question_words("想了解規定") == "想了解規定"


def test_query_rewriter_expands_on_original_query(lex):
    """口語擴展用原句比對，接上的校規用詞不會被當成問句用語拿掉。"""
    rewrite = lx.make_query_rewriter(lex)
    out = rewrite("被當一半可以怎麼辦")
    assert out.split() == ["被當一半", "不及格", "二分之一"]


def test_query_rewriter_without_synonyms_only_strips():
    rewrite = lx.make_query_rewriter(lx.Lexicon())
    assert rewrite("什麼時候可以加退選？").split() == ["加退選？"]


def test_only_question_words_gives_no_hits(chunks):
    """整句都是問句用語時沒有任何查詢詞，檢索結果為空（③ 會直接拒答）。"""
    r = BM25Retriever(chunks, query_expander=lx.make_query_rewriter(lx.Lexicon()))
    assert r.search("可以嗎？", k=5).hits == []
