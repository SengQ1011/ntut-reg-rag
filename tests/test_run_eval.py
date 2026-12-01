"""評估腳本：用 tests/fixtures/eval 的手造 run 與 qrels，和手算結果對照。

手算（log 底數 2）：
- fake-q1：相關 a#art1(2)、a#art2(1)；run 依 rank 為 x#art9, a#art2, a#art1
  Recall@5 = 2/2 = 1；RR = 1/2
  DCG = 1/log(3) + 2/log(4) = 1.630930；IDCG = 2/log(2) + 1/log(3) = 2.630930
  nDCG@10 = 0.619906
- fake-q2：相關 b#art1(2)，在第 6 名
  Recall@5 = 0；RR = 1/6；nDCG@10 = (2/log(7)) / 2 = 0.356207
- fake-q3：相關 c#art1(1)（c#art2 標 0 不算），run 沒有這題 → 全部 0
- fake-q9：只在 run 裡（像無解題），不評
平均：Recall@5 = 1/3；MRR = (1/2 + 1/6)/3 = 2/9；nDCG@10 = (0.619906 + 0.356207)/3 = 0.325371
"""

from pathlib import Path

import pytest

from regrag.evaluation.run_eval import (
    evaluate,
    load_qrels,
    load_run,
    main,
    mean_scores,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

FIX = Path(__file__).parent / "fixtures" / "eval"
QRELS = FIX / "small.qrels"
RUN = FIX / "small.trec"
_A1 = "fake-q1 Q0 fake-a#art1"  # run 檔一行的前三欄


def test_load_qrels_drops_zero_grade():
    assert load_qrels(QRELS) == {
        "fake-q1": {"fake-a#art1": 2, "fake-a#art2": 1},
        "fake-q2": {"fake-b#art1": 2},
        "fake-q3": {"fake-c#art1": 1},
    }


def test_load_run_sorts_by_rank_not_file_order():
    run = load_run(RUN)
    assert run["fake-q1"] == ["fake-x#art9", "fake-a#art2", "fake-a#art1"]
    assert run["fake-q2"][-1] == "fake-b#art1"


def test_per_query_matches_hand_calculation():
    s = evaluate(load_run(RUN), load_qrels(QRELS))
    assert set(s) == {"fake-q1", "fake-q2", "fake-q3"}
    q1 = {"recall@5": 1.0, "mrr": 0.5, "ndcg@10": 0.619906}
    q2 = {"recall@5": 0.0, "mrr": 1 / 6, "ndcg@10": 0.356207}
    assert s["fake-q1"] == pytest.approx(q1, abs=1e-6)
    assert s["fake-q2"] == pytest.approx(q2, abs=1e-6)
    assert s["fake-q3"] == {"recall@5": 0.0, "mrr": 0.0, "ndcg@10": 0.0}


def test_mean_matches_hand_calculation():
    means = mean_scores(evaluate(load_run(RUN), load_qrels(QRELS)))
    assert means == pytest.approx({"recall@5": 1 / 3, "mrr": 2 / 9, "ndcg@10": 0.325371}, abs=1e-6)


def test_recall_only_counts_top_k():
    relevant = {"fake-a#art1": 1}
    ranking = [f"fake-z#art{i}" for i in range(5)] + ["fake-a#art1"]
    assert recall_at_k(ranking, relevant, 5) == 0.0
    assert recall_at_k(ranking, relevant, 6) == 1.0


def test_grade_one_counts_as_relevant_for_rr():
    assert reciprocal_rank(["fake-z#art1", "fake-a#art1"], {"fake-a#art1": 1}) == 0.5


def test_perfect_ranking_has_ndcg_one():
    relevant = {"fake-a#art1": 2, "fake-a#art2": 1}
    assert ndcg_at_k(["fake-a#art1", "fake-a#art2"], relevant) == pytest.approx(1.0)


def test_mean_scores_rejects_empty():
    with pytest.raises(ValueError):
        mean_scores({})


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("bad_fields.trec", "fake-q1 Q0 fake-a#art1 1 1.0\n"),
        ("bad_rank.trec", "fake-q1 Q0 fake-a#art1 one 1.0 fake\n"),
        ("dup_rank.trec", f"{_A1} 1 2.0 fake\nfake-q1 Q0 fake-a#art2 1 1.0 fake\n"),
        ("dup_chunk.trec", f"{_A1} 1 2.0 fake\n{_A1} 2 1.0 fake\n"),
    ],
)
def test_load_run_rejects_malformed(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    # 錯誤訊息都要指出出錯的行號（最後一行）
    last = len(content.splitlines())
    with pytest.raises(ValueError, match=rf"{name}:{last} "):
        load_run(path)


def test_bom_does_not_break_first_qid(tmp_path):
    """記事本或 Excel 存的 UTF-8 檔案開頭常有 BOM，第一題不可因此對不上。"""
    qrels = tmp_path / "bom.qrels"
    run = tmp_path / "bom.trec"
    qrels.write_text("fake-q1 0 fake-a#art1 2\n", encoding="utf-8-sig")
    run.write_text(f"{_A1} 1 1.0 fake\n", encoding="utf-8-sig")
    assert load_qrels(qrels) == {"fake-q1": {"fake-a#art1": 2}}
    assert load_run(run) == {"fake-q1": ["fake-a#art1"]}


@pytest.mark.parametrize(
    "content",
    [
        "fake-q1 0 fake-a#art1\n",
        "fake-q1 0 fake-a#art1 -1\n",
        "fake-q1 0 fake-a#art1 2\nfake-q1 0 fake-a#art1 1\n",
        "fake-q1 0 fake-a#art1 0\nfake-q1 0 fake-a#art1 2\n",  # 先標 0 分也算重複
    ],
)
def test_load_qrels_rejects_malformed(tmp_path, content):
    path = tmp_path / "bad.qrels"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_qrels(path)


def test_cli_prints_means_and_missing_queries(capsys):
    assert main(["--run", str(RUN), "--qrels", str(QRELS), "--per-query"]) == 0
    out = capsys.readouterr().out
    assert "run 缺少 1 題，以 0 分計：fake-q3" in out
    assert "recall@5  0.3333" in out
    assert "mrr       0.2222" in out
    assert "ndcg@10   0.3254" in out
    assert "fake-q1 recall@5=1.0000 mrr=0.5000 ndcg@10=0.6199" in out
