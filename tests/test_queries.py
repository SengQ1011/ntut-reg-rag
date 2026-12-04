"""④ 的題目入口 regrag.evaluation.load_queries。用 tests/fixtures/dev.jsonl（2 題）。"""

from pathlib import Path

import pytest
from pydantic import ValidationError

import regrag.evaluation
from regrag.evaluation import load_queries

DEV = Path(__file__).parent / "fixtures" / "dev.jsonl"


def test_loads_fixture():
    queries = load_queries(DEV)
    assert [(q.qid, q.answerable) for q in queries] == [("dev-001", True), ("dev-002", False)]


def test_is_the_package_entry_point():
    # AGENTS.md 的入口表：DevQuery 由 ④ 提供 regrag.evaluation.load_queries
    assert "load_queries" in regrag.evaluation.__all__


def test_ignores_bom_and_blank_lines(tmp_path):
    text = DEV.read_text(encoding="utf-8")
    path = tmp_path / "dev.jsonl"
    path.write_text("\n" + text.replace("\n", "\n\n"), encoding="utf-8-sig")
    assert load_queries(path) == load_queries(DEV)


def test_rejects_invalid_query(tmp_path):
    path = tmp_path / "dev.jsonl"
    # answerable 與 qtype 不一致，DevQuery 的 validator 會擋
    path.write_text(
        '{"qid":"x","query":"q","author":"fake","source":"self",'
        '"qtype":"unanswerable","answerable":true}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_queries(path)
