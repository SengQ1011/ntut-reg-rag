"""TREC run 檔往返：② 寫出的檔案（runfile.write_run），④ 讀得回來（run_eval.load_run）。

AGENTS.md 的入口表規定：run 檔格式由 ④ 定，② 寫、④ 讀，兩邊要有往返測試。
用 tests/fixtures 的假條文與假題目，輸出寫到 tmp_path。
"""

from pathlib import Path

import pytest

from regrag.evaluation import load_queries
from regrag.evaluation.run_eval import load_run
from regrag.ingest import load_chunks
from regrag.retrieval import presets, runfile

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def retriever():
    return presets.build("bm25", load_chunks(FIX / "chunks.jsonl"))


@pytest.mark.parametrize("include_unanswerable", [False, True])
def test_run_written_by_retrieval_reads_back_in_rank_order(
    tmp_path, retriever, include_unanswerable
):
    queries = load_queries(FIX / "dev.jsonl")
    lines = runfile.run_queries(retriever, queries, "bm25", 5, include_unanswerable)
    path = runfile.write_run(lines, tmp_path / "runs" / "bm25.trec")

    expected = {
        q.qid: [h.chunk_id for h in retriever.search(q.query, 5).hits]
        for q in queries
        if q.answerable or include_unanswerable
    }
    expected = {qid: ids for qid, ids in expected.items() if ids}  # 沒有命中的題目不會有行
    assert expected  # 確定至少有一題有結果，不是兩邊都空
    assert load_run(path) == expected


def test_every_written_line_has_six_fields(tmp_path, retriever):
    queries = load_queries(FIX / "dev.jsonl")
    path = runfile.write_run(runfile.run_queries(retriever, queries, "bm25"), tmp_path / "r.trec")
    for line in path.read_text(encoding="utf-8").splitlines():
        qid, q0, _, rank, score, tag = line.split()
        assert (q0, tag) == ("Q0", "bm25")
        int(rank), float(score)  # 數字欄位讀得回來
