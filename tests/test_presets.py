"""② preset 與索引存取。只用 tests/fixtures 的假資料，索引寫到 tmp_path。"""

import json
import logging
from pathlib import Path

import pytest

from regrag.ingest import load_chunks
from regrag.retrieval import bm25, presets
from regrag.retrieval.bm25 import char_tokenize

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def chunks():
    return load_chunks(FIX / "chunks.jsonl")


def _ids(retriever, query):
    return [(h.chunk_id, round(h.score, 9)) for h in retriever.search(query, k=10).hits]


def test_baseline_is_char_without_lexicon(chunks):
    r = presets.build("baseline", chunks)
    assert r.tokenizer is char_tokenize
    assert r.query_expander is None


def test_bm25_preset_uses_userdict(chunks):
    r = presets.build("bm25", chunks)
    assert "加退選" in r.tokenizer("加退選")  # 校務詞整個成為一個詞
    assert r.query_expander is not None
    assert "不及格" in r.query_expander("被當")


def test_unknown_preset_rejected(chunks):
    with pytest.raises(ValueError):
        presets.build("no-such-preset", chunks)


@pytest.mark.parametrize("name", presets.PRESET_NAMES)
def test_save_load_roundtrip(chunks, tmp_path, name):
    built = presets.build(name, chunks)
    presets.save_index(name, chunks, tmp_path)
    index = presets.load_index(name, chunks, tmp_path)
    assert index == built.index
    loaded = presets.load_or_build(name, chunks, tmp_path)
    for q in ["加退選", "被當一半", "學生"]:
        assert _ids(loaded, q) == _ids(built, q)


def test_stale_index_not_loaded(chunks, tmp_path):
    presets.save_index("bm25", chunks, tmp_path)
    changed = [chunks[0].model_copy(update={"text": "改過的條文"}), chunks[1]]
    assert presets.load_index("bm25", changed, tmp_path) is None
    assert presets.load_index("bm25", chunks, tmp_path, k1=2.0) is None


def test_missing_or_corrupt_index_not_loaded(chunks, tmp_path):
    assert presets.load_index("bm25", chunks, tmp_path) is None
    presets.index_path(tmp_path, "bm25").write_text("{壞掉", encoding="utf-8")
    assert presets.load_index("bm25", chunks, tmp_path) is None
    # 壞檔時 load_or_build 仍能現場重建
    assert presets.load_or_build("bm25", chunks, tmp_path).search("加退選").hits


def test_index_size_mismatch_rejected(chunks):
    other = presets.build("bm25", chunks[:1]).index
    with pytest.raises(ValueError):
        bm25.BM25Retriever(chunks, index=other)


def test_default_search_uses_bm25_preset(monkeypatch, tmp_path):
    monkeypatch.setenv(bm25.CHUNKS_ENV, str(FIX / "chunks.jsonl"))
    monkeypatch.setenv(bm25.INDEX_ENV, str(tmp_path))
    bm25.set_retriever(None)
    try:
        result = bm25.search("被當", k=3)  # 只有靠口語擴展才找得到
        assert [h.chunk_id for h in result.hits] == ["fake-xueze#art1"]
        assert result.retriever == "bm25"
    finally:
        bm25.set_retriever(None)


def test_default_search_reads_expansions_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv(bm25.CHUNKS_ENV, str(FIX / "chunks.jsonl"))
    monkeypatch.setenv(bm25.INDEX_ENV, str(tmp_path))
    monkeypatch.setenv(bm25.EXPANSIONS_ENV, str(EXPANSIONS))
    bm25.set_retriever(None)
    try:
        # 「退學」只出現在假問法裡；沒讀到 REGRAG_EXPANSIONS 指定的檔就不會排第一
        assert bm25.search("退學", k=1).hits[0].chunk_id == "fake-xueze#art1"
    finally:
        bm25.set_retriever(None)


def test_default_search_warns_when_expansions_are_stale(monkeypatch, tmp_path, caplog):
    # 條文修訂後忘了重產問法：search() 照常回答，但要留下 warning 讓人發現
    stale = tmp_path / "expansions.jsonl"
    stale.write_text(
        '{"chunk_id": "fake-xueze#art1", "queries": ["會不會被退學"], "text_hash": "oldhash"}\n',
        encoding="utf-8",
    )
    monkeypatch.setenv(bm25.CHUNKS_ENV, str(FIX / "chunks.jsonl"))
    monkeypatch.setenv(bm25.INDEX_ENV, str(tmp_path / "index"))
    monkeypatch.setenv(bm25.EXPANSIONS_ENV, str(stale))
    bm25.set_retriever(None)
    try:
        with caplog.at_level(logging.WARNING, logger="regrag.retrieval.bm25"):
            assert bm25.search("退學", k=1).hits
        messages = [r.getMessage() for r in caplog.records]
        assert any("缺少問法 1 條" in m for m in messages)
        assert any("條文內容已變更 1 條" in m for m in messages)
    finally:
        bm25.set_retriever(None)


def test_default_search_no_warning_when_expansions_match(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv(bm25.CHUNKS_ENV, str(FIX / "chunks.jsonl"))
    monkeypatch.setenv(bm25.INDEX_ENV, str(tmp_path))
    monkeypatch.setenv(bm25.EXPANSIONS_ENV, str(EXPANSIONS))
    bm25.set_retriever(None)
    try:
        with caplog.at_level(logging.WARNING, logger="regrag.retrieval.bm25"):
            bm25.search("退學", k=1)
        assert not caplog.records
    finally:
        bm25.set_retriever(None)


def test_default_search_missing_expansions_file_raises(monkeypatch, tmp_path):
    monkeypatch.setenv(bm25.CHUNKS_ENV, str(FIX / "chunks.jsonl"))
    monkeypatch.setenv(bm25.INDEX_ENV, str(tmp_path))
    monkeypatch.setenv(bm25.EXPANSIONS_ENV, str(tmp_path / "missing.jsonl"))
    bm25.set_retriever(None)
    try:
        with pytest.raises(FileNotFoundError):
            bm25.search("退學", k=1)
    finally:
        bm25.set_retriever(None)


# ---- 篇章名（chapter）進索引 ----


def test_chapter_and_text(chunks):
    with_chapter, without = chunks  # fixtures：第一條有 chapter、第二條沒有
    assert bm25.chapter_and_text(with_chapter) == f"{with_chapter.chapter} {with_chapter.text}"
    assert bm25.chapter_and_text(without) == without.text


def test_bm25_preset_indexes_chapter_baseline_does_not(chunks):
    # 「總則」只出現在 fake-xueze#art1 的 chapter，不在任何條文內容
    assert all("總則" not in c.text for c in chunks)
    hits = presets.build("bm25", chunks).search("總則", k=5).hits
    assert [h.chunk_id for h in hits] == ["fake-xueze#art1"]
    assert presets.build("baseline", chunks).search("總則", k=5).hits == []


def test_chapter_not_written_into_chunk(chunks):
    before = [c.model_dump() for c in chunks]
    hit = presets.build("bm25", chunks).search("總則", k=1).hits[0]
    assert hit.chunk.text == chunks[0].text  # Hit 帶出的仍是原本的條文，沒有篇章前綴
    assert [c.model_dump() for c in chunks] == before


def test_chapter_change_invalidates_index(chunks, tmp_path):
    presets.save_index("bm25", chunks, tmp_path)
    renamed = [chunks[0].model_copy(update={"chapter": "第二章 改名"}), chunks[1]]
    assert presets.load_index("bm25", renamed, tmp_path) is None
    # baseline 不看 chapter，篇章改名不影響它的索引
    presets.save_index("baseline", chunks, tmp_path)
    assert presets.load_index("baseline", renamed, tmp_path) is not None


# ---- review #10 修正 ----


def test_tokenizer_version_invalidates_index(chunks, tmp_path, monkeypatch):
    """改了斷詞（TOKENIZER_VERSION +1）後，舊索引要被判定過期，不能繼續讀。"""
    presets.save_index("bm25", chunks, tmp_path)
    assert presets.load_index("bm25", chunks, tmp_path) is not None
    monkeypatch.setattr(bm25, "TOKENIZER_VERSION", bm25.TOKENIZER_VERSION + 1)
    assert presets.load_index("bm25", chunks, tmp_path) is None


@pytest.mark.parametrize(
    "content",
    [
        "[]",  # 合法 JSON，但不是物件
        '{"fingerprint": "x"}',  # 指紋不對
    ],
)
def test_wrong_shape_index_not_loaded(chunks, tmp_path, content):
    presets.index_path(tmp_path, "bm25").write_text(content, encoding="utf-8")
    assert presets.load_index("bm25", chunks, tmp_path) is None


@pytest.mark.parametrize(
    "broken",
    [
        {"postings": None},  # postings 型別錯
        {"doc_lens": [1]},  # 文件數和 chunks 不一致
        {"postings": {"學": [["x", 1]]}},  # 內容無法轉成整數
    ],
)
def test_missing_or_bad_fields_not_loaded(chunks, tmp_path, broken):
    """指紋正確但欄位缺漏或型別不對：回傳 None 讓 search() 重建，而不是丟 KeyError／TypeError。"""
    path = presets.save_index("bm25", chunks, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(broken)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert presets.load_index("bm25", chunks, tmp_path) is None
    assert presets.load_or_build("bm25", chunks, tmp_path).search("加退選").hits


def test_missing_postings_field_not_loaded(chunks, tmp_path):
    path = presets.save_index("bm25", chunks, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["postings"]
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert presets.load_index("bm25", chunks, tmp_path) is None


def test_save_index_builds_with_its_own_preset(chunks, tmp_path):
    """save_index 只收 preset 名稱、自己建索引，存的內容一定和名稱相符。"""
    for name in presets.PRESET_NAMES:
        presets.save_index(name, chunks, tmp_path)
        assert presets.load_index(name, chunks, tmp_path) == presets.build(name, chunks).index
    # 兩種設定的索引確實不同（bm25 有 bigram，baseline 只有單字）
    bm25_terms = presets.load_index("bm25", chunks, tmp_path).postings
    base_terms = presets.load_index("baseline", chunks, tmp_path).postings
    assert "加退" in bm25_terms and "加退" not in base_terms


def test_bm25_preset_strips_question_words(chunks):
    r = presets.build("bm25", chunks)
    assert r.query_expander is not None
    rewritten = r.query_expander("什麼時候可以加退選")
    assert "什麼" not in rewritten and "可以" not in rewritten and "加退選" in rewritten
    # baseline 是對照組，不做任何查詢改寫
    assert presets.build("baseline", chunks).query_expander is None


# ---- 消融變體：doc_title 與 doc2query 問法 ----

EXPANSIONS = FIX / "expansions.jsonl"


def _hit_ids(retriever, query):
    return [h.chunk_id for h in retriever.search(query, k=5).hits]


def test_make_doc_text_defaults_to_chapter_and_text(chunks):
    doc_text = bm25.make_doc_text()
    assert [doc_text(c) for c in chunks] == [bm25.chapter_and_text(c) for c in chunks]


def test_make_doc_text_with_title(chunks):
    doc_text = bm25.make_doc_text(title=True)
    for c in chunks:
        assert doc_text(c) == f"{c.doc_title} {bm25.chapter_and_text(c)}"


def test_make_doc_text_with_expansions(chunks):
    first, second = chunks
    doc_text = bm25.make_doc_text(
        expansions={first.chunk_id: ["問法甲", "問法乙"], "fake-none#art9": ["不相干"]}
    )
    assert doc_text(first) == f"{bm25.chapter_and_text(first)} 問法甲 問法乙"
    assert doc_text(second) == bm25.chapter_and_text(second)  # 沒有問法就只有原本內容


def test_doc_text_parts_do_not_form_bigrams_across_boundary(chunks):
    first = chunks[0].model_copy(update={"doc_title": "甲乙", "chapter": None, "text": "丙丁"})
    doc_text = bm25.make_doc_text(title=True, expansions={first.chunk_id: ["戊己"]})
    tokens = bm25.bigram_tokenize(doc_text(first))
    assert {"甲乙", "丙丁", "戊己"} <= set(tokens)
    assert not {"乙丙", "丁戊"} & set(tokens)


def test_ablation_names_are_separate_from_default_presets():
    assert presets.PRESET_NAMES == ("bm25", "baseline")
    assert presets.ABLATION_NAMES == (
        "bm25-noexp",
        "bm25-exp",
        "bm25-title",
        "bm25-exp-title",
        "bm25-maxp",
        "bm25-rrf",
        "bm25f",
        "bm25f-exp",
        "bm25f-exp-rrf",
        "bm25-prf",
        "bm25-unigram",
        "bm25-fold",
    )


@pytest.mark.parametrize(
    ("name", "query"),
    [
        ("bm25-exp", "退學"),  # 只出現在假問法
        ("bm25-title", "選課辦法"),  # 只出現在 fake-xuanke 的 doc_title
        ("bm25-exp-title", "退學"),
        ("bm25-exp-title", "選課辦法"),
    ],
)
def test_variant_scores_added_content(chunks, name, query):
    assert all(query not in bm25.chapter_and_text(c) for c in chunks)
    base = presets.build("bm25-noexp", chunks)
    variant = presets.build(name, chunks, expansions=EXPANSIONS)
    token_hits = [h for h in _hit_ids(variant, query)]
    assert token_hits, "變體應該找得到"
    base_scores = {h.chunk_id: h.score for h in base.search(query, k=5).hits}
    variant_scores = {h.chunk_id: h.score for h in variant.search(query, k=5).hits}
    target = "fake-xueze#art1" if query == "退學" else "fake-xuanke#art3"
    assert variant_scores[target] > base_scores.get(target, 0.0)
    assert token_hits[0] == target


@pytest.mark.parametrize("name", ["bm25-exp", "bm25-title", "bm25-exp-title"])
def test_variant_does_not_modify_chunks(chunks, name):
    before = [c.model_dump() for c in chunks]
    hit = presets.build(name, chunks, expansions=EXPANSIONS).search("加退選", k=1).hits[0]
    assert hit.chunk.text == next(c.text for c in chunks if c.chunk_id == hit.chunk_id)
    assert [c.model_dump() for c in chunks] == before


def _fp(name, chunks, expansions=EXPANSIONS):
    preset = presets.make_preset(name, expansions=expansions)
    return presets.fingerprint(preset, chunks, bm25.K1, bm25.B)


def test_expansion_change_changes_fingerprint(chunks, tmp_path):
    changed = tmp_path / "expansions.jsonl"
    changed.write_text(
        EXPANSIONS.read_text(encoding="utf-8").replace("想換課要去哪裡弄", "換課"), encoding="utf-8"
    )
    for name in ("bm25", "bm25-exp", "bm25-exp-title"):
        assert _fp(name, chunks) != _fp(name, chunks, changed)
    # 不含問法的設定不受問法檔影響
    for name in ("bm25-noexp", "bm25-title"):
        assert _fp(name, chunks) == _fp(name, chunks, changed)


def test_doc_title_change_changes_fingerprint(chunks):
    renamed = [chunks[0].model_copy(update={"doc_title": "（測試）改名學則"}), chunks[1]]
    for name in ("bm25-title", "bm25-exp-title"):
        assert _fp(name, chunks) != _fp(name, renamed)
    for name in ("bm25", "bm25-exp"):
        assert _fp(name, chunks) == _fp(name, renamed)


def test_variants_have_distinct_fingerprints(chunks):
    assert len({_fp(name, chunks) for name in presets.ABLATION_NAMES}) == len(
        presets.ABLATION_NAMES
    )


def test_bm25f_fingerprint_changes_with_weights_and_expansions(chunks, tmp_path):
    p_default = presets.make_preset("bm25f-exp", expansions=EXPANSIONS)
    p_weighted = presets.make_preset(
        "bm25f-exp", expansions=EXPANSIONS, weights={"title": 2.0, "exp": 0.5}
    )
    assert presets.fingerprint(p_default, chunks, bm25.K1, bm25.B) != presets.fingerprint(
        p_weighted, chunks, bm25.K1, bm25.B
    )
    changed = tmp_path / "expansions.jsonl"
    changed.write_text(
        EXPANSIONS.read_text(encoding="utf-8").replace("想換課要去哪裡弄", "換課"), encoding="utf-8"
    )
    p_changed = presets.make_preset("bm25f-exp", expansions=changed)
    assert presets.fingerprint(p_default, chunks, bm25.K1, bm25.B) != presets.fingerprint(
        p_changed, chunks, bm25.K1, bm25.B
    )


def test_bm25f_build_respects_b_and_rejects_unknown_keys(chunks):
    ret = presets.build("bm25f", chunks, b=0.2)
    assert isinstance(ret, bm25.BM25FRetriever)
    assert ret.b_map == {"title": 0.2, "chapter": 0.2, "text": 0.2}
    with pytest.raises(ValueError, match="exp"):
        presets.make_preset("bm25f", weights={"exp": 0.5})
    with pytest.raises(ValueError, match="titel"):
        presets.build("bm25f-exp", chunks, expansions=EXPANSIONS, weights={"titel": 2.0})


def test_bm25f_exp_rrf_ranks_expansion_and_article_matches(chunks):
    ret = presets.build("bm25f-exp-rrf", chunks, expansions=EXPANSIONS)
    assert isinstance(ret, bm25.RRFRetriever)
    assert ret.search("好多科沒過", k=2).hits[0].chunk_id == "fake-xueze#art1"
    assert ret.search("加退選", k=2).hits[0].chunk_id == "fake-xuanke#art3"
    # 第二路（項級 MaxP）不重複帶入問法，只看條文與篇章
    para_leg = ret.retrievers[1]
    assert isinstance(para_leg, bm25.ParagraphMaxPRetriever)
    assert para_leg.doc_text is bm25.chapter_and_text


def test_save_index_and_load_or_build_reject_non_indexable_variants(chunks, tmp_path):
    for name in (
        "bm25-maxp",
        "bm25-rrf",
        "bm25f",
        "bm25f-exp",
        "bm25f-exp-rrf",
        "bm25-prf",
        "bm25-unigram",
        "bm25-fold",
    ):
        with pytest.raises(ValueError, match="不支援索引存檔"):
            presets.save_index(name, chunks, tmp_path)
        with pytest.raises(ValueError, match="不支援索引存檔"):
            presets.load_or_build(name, chunks, tmp_path)


@pytest.mark.parametrize("name", ["bm25-prf", "bm25-unigram", "bm25-fold"])
def test_prf_unigram_fold_variants_rank_expected_chunks(chunks, name):
    ret = presets.build(name, chunks)
    assert ret.search("加退選", k=2).hits[0].chunk_id == "fake-xuanke#art3"
    assert ret.search("不及格", k=2).hits[0].chunk_id == "fake-xueze#art1"


def test_expansion_variant_requires_expansions_file(chunks, tmp_path):
    with pytest.raises(FileNotFoundError):
        presets.build("bm25-exp", chunks, expansions=tmp_path / "missing.jsonl")
    # 不用問法的設定不會去讀檔
    presets.build("bm25-title", chunks, expansions=tmp_path / "missing.jsonl")


# ---- 正式版 bm25 含 doc2query 問法（ADR 0004）----


def test_bm25_indexes_expansions(chunks):
    # 「退學」只出現在 fake-xueze#art1 的假問法裡
    assert all("退學" not in bm25.chapter_and_text(c) for c in chunks)
    official = presets.build("bm25", chunks, expansions=EXPANSIONS).search("退學", k=5).hits
    noexp = presets.build("bm25-noexp", chunks).search("退學", k=5).hits
    assert official[0].chunk_id == "fake-xueze#art1"
    score = {h.chunk_id: h.score for h in noexp}.get("fake-xueze#art1", 0.0)
    assert official[0].score > score  # 「退學」這個詞只有問法裡有，不加問法只剩單字分數


def test_bm25_ranks_same_as_bm25_exp_variant(chunks):
    official = presets.build("bm25", chunks, expansions=EXPANSIONS)
    variant = presets.build("bm25-exp", chunks, expansions=EXPANSIONS)
    for query in ("退學", "加退選", "想換課"):
        assert _ids(official, query) == _ids(variant, query)


def test_bm25_without_expansions_falls_back_to_chapter_and_text(chunks, tmp_path):
    # 問法檔裡沒有的條文（例如新增條文還沒產生問法）只索引篇章名＋條文
    empty = tmp_path / "expansions.jsonl"
    empty.write_text("", encoding="utf-8")
    official = presets.build("bm25", chunks, expansions=empty)
    noexp = presets.build("bm25-noexp", chunks)
    assert _ids(official, "加退選") == _ids(noexp, "加退選")


def test_bm25_missing_expansions_file_raises(chunks, tmp_path):
    with pytest.raises(FileNotFoundError):
        presets.build("bm25", chunks, expansions=tmp_path / "missing.jsonl")


def test_saved_bm25_index_goes_stale_when_expansions_change(chunks, tmp_path):
    changed = tmp_path / "expansions.jsonl"
    changed.write_text(
        EXPANSIONS.read_text(encoding="utf-8").replace("想換課要去哪裡弄", "換課"), encoding="utf-8"
    )
    presets.save_index("bm25", chunks, tmp_path, expansions=EXPANSIONS)
    assert presets.load_index("bm25", chunks, tmp_path, expansions=EXPANSIONS) is not None
    assert presets.load_index("bm25", chunks, tmp_path, expansions=changed) is None
    loaded = presets.load_or_build("bm25", chunks, tmp_path, expansions=EXPANSIONS)
    assert loaded.search("退學", k=1).hits[0].chunk_id == "fake-xueze#art1"


def test_bm25_skips_expansions_of_amended_chunks(chunks, tmp_path):
    # 條文修訂後 text_hash 對不上：正式版 bm25 不加舊問法，消融變體照舊全加
    stale = tmp_path / "expansions.jsonl"
    stale.write_text(
        '{"chunk_id": "fake-xueze#art1", "queries": ["會不會被退學"], "text_hash": "oldhash"}\n',
        encoding="utf-8",
    )
    target = next(c for c in chunks if c.chunk_id == "fake-xueze#art1")
    official = presets.make_preset("bm25", expansions=stale)
    assert "退學" not in official.doc_text(target)
    assert official.doc_text(target) == bm25.chapter_and_text(target)
