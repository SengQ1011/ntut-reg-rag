"""確認假資料符合合約，合約改壞時 CI 會紅燈。"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from regrag.ingest import load_chunks
from regrag.schemas import Answer, Chunk, Citation, DevQuery, Hit, RetrievalResult

FIX = Path(__file__).parent / "fixtures"


def test_fixture_chunks_validate():
    chunks = load_chunks(FIX / "chunks.jsonl")
    assert len(chunks) == 2
    assert all(c.doc_id.startswith("fake-") for c in chunks)


def test_chunk_new_fields_default():
    """省略 chapter、refs 的資料仍可通過驗證。"""
    data = json.loads((FIX / "chunks.jsonl").read_text(encoding="utf-8").splitlines()[0])
    data.pop("chapter", None)
    data.pop("refs", None)
    chunk = Chunk.model_validate(data)
    assert chunk.chapter is None
    assert chunk.refs == []


def test_fixture_chapter_and_refs():
    chunks = load_chunks(FIX / "chunks.jsonl")
    chunk_ids = {c.chunk_id for c in chunks}
    # 至少一筆有值，避免測試空過
    assert any(c.chapter for c in chunks)
    assert any(c.refs for c in chunks)
    assert all(ref in chunk_ids for c in chunks for ref in c.refs)


def test_chunk_id_format():
    for c in load_chunks(FIX / "chunks.jsonl"):
        assert c.chunk_id.startswith(f"{c.doc_id}#art")


def test_fixture_dev_queries_validate():
    lines = (FIX / "dev.jsonl").read_text(encoding="utf-8").splitlines()
    qs = [DevQuery.model_validate(json.loads(line)) for line in lines if line.strip()]
    assert {q.qid for q in qs} == {"dev-001", "dev-002"}


def test_qrels_point_to_existing_chunks():
    chunk_ids = {c.chunk_id for c in load_chunks(FIX / "chunks.jsonl")}
    for line in (FIX / "dev.qrels").read_text(encoding="utf-8").splitlines():
        qid, _, chunk_id, grade = line.split()
        assert chunk_id in chunk_ids
        assert int(grade) >= 0


def test_bad_chunk_rejected():
    with pytest.raises(ValidationError):
        Chunk.model_validate({"chunk_id": "x"})


def test_dev_unanswerable_has_no_qrels():
    lines = (FIX / "dev.jsonl").read_text(encoding="utf-8").splitlines()
    qs = [DevQuery.model_validate(json.loads(line)) for line in lines if line.strip()]
    unanswerable = {q.qid for q in qs if not q.answerable}
    qrel_qids = {
        line.split()[0] for line in (FIX / "dev.qrels").read_text(encoding="utf-8").splitlines()
    }
    assert unanswerable.isdisjoint(qrel_qids)


def test_dev_qtype_must_match_answerable():
    with pytest.raises(ValidationError):
        DevQuery(qid="x", query="q", author="a", source="self", qtype="direct", answerable=False)
    with pytest.raises(ValidationError):
        DevQuery(
            qid="x", query="q", author="a", source="self", qtype="unanswerable", answerable=True
        )


def test_unknown_field_rejected():
    """拼錯的欄位要報錯，不可默默丟掉。"""
    with pytest.raises(ValidationError):
        DevQuery(
            qid="x",
            query="q",
            author="a",
            source="self",
            qtype="direct",
            answerable=True,
            notes="拼錯",
        )


def _retrieval() -> RetrievalResult:
    chunk = load_chunks(FIX / "chunks.jsonl")[0]
    hit = Hit(chunk_id=chunk.chunk_id, score=1.0, rank=1, chunk=chunk)
    return RetrievalResult(query="q", retriever="bm25", hits=[hit], latency_ms=1.0)


def _citation() -> Citation:
    c = _retrieval().hits[0].chunk
    return Citation(
        chunk_id=c.chunk_id, doc_title=c.doc_title, article_no=c.article_no, source_url=c.source_url
    )


_UNSET = object()  # 「沒指定 refusal_reason」的記號；None 是合法值，不能拿來當記號


def _answer(refused: bool, citations: list[Citation], refusal_reason: object = _UNSET) -> Answer:
    # refusal_reason 沒指定時給和 refused 一致的值，只測引用規則的案例不用管它
    if refusal_reason is _UNSET:
        refusal_reason = "no_hits" if refused else None
    return Answer(
        query="q",
        answer="a",
        citations=citations,
        refused=refused,
        refusal_reason=refusal_reason,
        model="fake",
        retrieval=_retrieval(),
        latency_ms=2.0,
    )


def test_answer_valid_cases():
    assert _answer(refused=False, citations=[_citation()]).citations
    assert _answer(refused=True, citations=[]).refused


def test_refused_answer_must_have_no_citations():
    with pytest.raises(ValidationError):
        _answer(refused=True, citations=[_citation()])


def test_non_refused_answer_must_cite():
    with pytest.raises(ValidationError):
        _answer(refused=False, citations=[])


@pytest.mark.parametrize("reason", ["no_hits", "llm_refused"])
def test_refused_answer_carries_reason(reason: str):
    assert _answer(refused=True, citations=[], refusal_reason=reason).refusal_reason == reason


def test_refused_answer_without_reason_rejected():
    with pytest.raises(ValidationError):
        _answer(refused=True, citations=[], refusal_reason=None)


def test_non_refused_answer_must_not_have_reason():
    with pytest.raises(ValidationError):
        _answer(refused=False, citations=[_citation()], refusal_reason="llm_refused")


def test_unknown_refusal_reason_rejected():
    # 系統沒有分數門檻，不接受 below_threshold
    with pytest.raises(ValidationError):
        _answer(refused=True, citations=[], refusal_reason="below_threshold")
