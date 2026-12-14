"""④ 讀 request log（regrag.evaluation.request_log）。

fixtures/requests-old.jsonl：
- fake-req-1、2 是 #31 之前的拒答（沒有 refusal_reason，也沒有 query_terms）
  - 1：檢索 0 筆 → 應補 no_hits
  - 2：有命中、LLM 拒答 → 應補 llm_refused
- 一筆 feedback、一行空白、一筆逾時失敗（沒有 answer）→ 都略過
- fake-req-4、5 是新格式（有引用的回答、帶 llm_refused 的拒答）→ 照原樣讀
"""

import json
from pathlib import Path

import pytest

from regrag.evaluation.request_log import (
    infer_refusal_reason,
    load_logged_answers,
    parse_answer,
)

FIX = Path(__file__).parent / "fixtures"
LOG = FIX / "requests-old.jsonl"


def test_reads_only_ask_records_with_answer():
    logged = load_logged_answers([LOG])
    assert [x.request_id for x in logged] == [
        "fake-req-1",
        "fake-req-2",
        "fake-req-4",
        "fake-req-5",
    ]
    assert logged[0].endpoint == "/ask"
    assert logged[0].ts.startswith("2026-12-02T10:00")


def test_old_refusals_get_reason_from_hits():
    by_id = {x.request_id: x for x in load_logged_answers([LOG])}
    no_hits, llm = by_id["fake-req-1"], by_id["fake-req-2"]
    assert no_hits.answer.refusal_reason == "no_hits"
    assert no_hits.reason_inferred is True
    assert llm.answer.refusal_reason == "llm_refused"
    assert llm.reason_inferred is True
    # 舊 RetrievalResult 沒有 query_terms，合約預設空 list
    assert llm.answer.retrieval.query_terms == []


def test_new_records_are_not_marked_inferred():
    by_id = {x.request_id: x for x in load_logged_answers([LOG])}
    answered, refused = by_id["fake-req-4"], by_id["fake-req-5"]
    assert answered.answer.refused is False
    assert answered.answer.refusal_reason is None
    assert answered.reason_inferred is False
    assert refused.answer.refusal_reason == "llm_refused"
    assert refused.reason_inferred is False


def test_does_not_modify_log_file():
    before = LOG.read_bytes()
    load_logged_answers([LOG])
    assert LOG.read_bytes() == before


def test_reads_multiple_files_in_order(tmp_path: Path):
    second = tmp_path / "requests-2026-12-06.jsonl"
    second.write_text(LOG.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    logged = load_logged_answers([LOG, second])
    assert len(logged) == 5
    assert logged[-1].request_id == "fake-req-1"


def test_infer_refusal_reason():
    assert infer_refusal_reason({"retrieval": {"hits": []}}) == "no_hits"
    assert infer_refusal_reason({"retrieval": {"hits": [{"chunk_id": "fake-a#art1"}]}}) == (
        "llm_refused"
    )


def test_parse_answer_keeps_other_contract_checks():
    old = json.loads(LOG.read_text(encoding="utf-8").splitlines()[0])["answer"]
    # 拒答卻帶引用，補了原因也一樣不合合約
    broken = {**old, "citations": [{"chunk_id": "fake-xueze#art1"}]}
    with pytest.raises(ValueError):
        parse_answer(broken)


def test_bad_line_reports_file_and_line(tmp_path: Path):
    path = tmp_path / "requests-bad.jsonl"
    good = LOG.read_text(encoding="utf-8").splitlines()[0]
    path.write_text(good + "\n{壞掉\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"requests-bad\.jsonl:2"):
        load_logged_answers([path])


def test_invalid_answer_reports_file_and_line(tmp_path: Path):
    record = json.loads(LOG.read_text(encoding="utf-8").splitlines()[0])
    record["answer"]["refusal_reason"] = "below_threshold"  # 合約沒有這種原因
    path = tmp_path / "requests-invalid.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"requests-invalid\.jsonl:1 的 answer 不合合約"):
        load_logged_answers([path])


@pytest.mark.parametrize(
    "answer",
    [
        None,
        "not an object",
        {"refused": True, "retrieval": None},
        {"refused": True, "retrieval": {"hits": None}},
    ],
)
def test_odd_answer_shape_reports_file_and_line(tmp_path: Path, answer):
    record = {"type": "ask", "request_id": "fake-req-x", "answer": answer}
    path = tmp_path / "requests-odd.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"requests-odd\.jsonl:1 的 answer 不合合約"):
        load_logged_answers([path])
