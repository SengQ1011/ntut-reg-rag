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

from regrag.evaluation import load_queries
from regrag.evaluation.run_eval import (
    check_inputs,
    evaluate,
    judged_at_k,
    load_judged,
    load_qrels,
    load_run,
    main,
    mean_scores,
    ndcg_at_k,
    recall2_at_k,
    recall_at_k,
    reciprocal_rank,
)
from regrag.ingest import load_chunks

FIX = Path(__file__).parent / "fixtures" / "eval"
QRELS = FIX / "small.qrels"
RUN = FIX / "small.trec"
_A1 = "fake-q1 Q0 fake-a#art1"  # run 檔一行的前三欄
DEV = FIX / "small_dev.jsonl"
CHUNKS = FIX / "small_chunks.jsonl"
CLI_INPUTS = [
    "--run",
    str(RUN),
    "--qrels",
    str(QRELS),
    "--queries",
    str(DEV),
    "--chunks",
    str(CHUNKS),
]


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


def test_mean_scores_rejects_missing_metric():
    # 只有 recall2@k 可以缺值；其他指標缺值代表上游有 bug，要報錯
    with pytest.raises(KeyError):
        mean_scores({"fake-q1": {"recall@5": 1.0}, "fake-q2": {}}, metrics=("recall@5",))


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
        "fake-q1 0 fake-a#art1 22\n",  # 打錯成 22，不可多出一個等級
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
    assert main([*CLI_INPUTS, "--per-query"]) == 0
    out = capsys.readouterr().out
    assert "run 缺少 1 題，以 0 分計：fake-q3" in out
    assert "recall@5  0.3333" in out
    assert "mrr       0.2222" in out
    assert "ndcg@10   0.3254" in out
    assert "fake-q1 recall@5=1.0000 mrr=0.5000 ndcg@10=0.6199" in out


def _chunk_ids() -> set[str]:
    return {c.chunk_id for c in load_chunks(CHUNKS)}


def test_check_inputs_passes_on_consistent_fixtures():
    assert check_inputs(load_qrels(QRELS), load_queries(DEV), _chunk_ids()) == []


def test_check_inputs_reports_every_kind_of_mismatch():
    qrels = {
        "fake-q1": {"fake-a#art1": 2, "fake-a#art12之1": 1},  # chunk_id 打錯
        "fake-q8": {"fake-a#art1": 2},  # 不在 dev set
        "fake-q9": {"fake-a#art2": 1},  # 無解題不該有 qrels
    }  # fake-q2、fake-q3 可回答卻沒標
    problems = check_inputs(qrels, load_queries(DEV), _chunk_ids())
    assert problems == [
        "qrels 的 fake-q8 不在 dev set 裡",
        "qrels 的 fake-q9 是無解題（answerable=false），不該有 qrels",
        "可回答題 fake-q2 沒有 qrels",
        "可回答題 fake-q3 沒有 qrels",
        "qrels 的 fake-q1 標了不存在的 chunk：fake-a#art12之1",
    ]


def test_check_inputs_skips_what_is_not_given():
    assert check_inputs({"fake-q8": {"fake-x#art1": 1}}) == []


def test_cli_refuses_to_score_mismatched_qrels(tmp_path, capsys):
    bad = tmp_path / "bad.qrels"
    bad.write_text("fake-q1 0 fake-a#art01 2\n", encoding="utf-8")
    argv = ["--run", str(RUN), "--qrels", str(bad), "--queries", str(DEV), "--chunks", str(CHUNKS)]
    assert main(argv) == 1
    out = capsys.readouterr().out
    assert "未計算指標" in out
    assert "fake-a#art01" in out
    assert "recall@5" not in out


def test_cli_says_when_check_files_are_missing(tmp_path, capsys):
    missing = str(tmp_path / "nope.jsonl")
    argv = ["--run", str(RUN), "--qrels", str(QRELS), "--queries", missing, "--chunks", missing]
    assert main(argv) == 0
    assert f"未檢查：找不到 {missing}" in capsys.readouterr().out


def test_evaluate_supports_extended_recall_and_mrr_cutoffs():
    ranking = [f"fake-a#art{i}" for i in range(1, 26)]
    qrels = {"fake-q1": {"fake-a#art6": 1, "fake-a#art15": 2}}
    metrics = ("recall@5", "recall@10", "recall@20", "recall@50", "mrr@5", "mrr@10")
    s = evaluate({"fake-q1": ranking}, qrels, metrics=metrics)["fake-q1"]
    assert s["recall@5"] == 0.0
    assert s["recall@10"] == 0.5
    assert s["recall@20"] == 1.0
    assert s["recall@50"] == 1.0
    assert s["mrr@5"] == 0.0
    assert s["mrr@10"] == pytest.approx(1 / 6)
    means = mean_scores({"fake-q1": s}, metrics=metrics)
    assert means["recall@20"] == 1.0
    with pytest.raises(ValueError, match="不支援的指標"):
        evaluate({"fake-q1": ranking}, qrels, metrics=("bad_metric",))
    with pytest.raises(ValueError, match="不支援的指標"):
        evaluate({"fake-q1": ranking}, qrels, metrics=("mrr@0",))


def test_evaluate_supports_arbitrary_ndcg_cutoff():
    ranking = ["fake-a#art1", "fake-a#art2", "fake-a#art3"]
    qrels = {"fake-q1": {"fake-a#art2": 2}}
    s = evaluate({"fake-q1": ranking}, qrels, metrics=("ndcg@1", "ndcg@2"))["fake-q1"]
    assert s["ndcg@1"] == 0.0
    assert s["ndcg@2"] == pytest.approx(0.630930, abs=1e-6)
    with pytest.raises(ValueError, match="不支援的指標"):
        evaluate({"fake-q1": ranking}, qrels, metrics=("ndcg@0",))


def test_load_judged_keeps_zero_grade_entries():
    judged = load_judged(QRELS)
    assert judged["fake-q3"] == {"fake-c#art1", "fake-c#art2"}
    assert judged["fake-q1"] == {"fake-a#art1", "fake-a#art2"}


def test_recall2_skips_queries_without_grade_two():
    assert recall2_at_k(["fake-a#art1"], {"fake-a#art1": 1}, 5) is None
    assert (
        recall2_at_k(["fake-a#art2", "fake-a#art1"], {"fake-a#art1": 2, "fake-a#art2": 1}, 1) == 0.0
    )
    assert (
        recall2_at_k(["fake-a#art2", "fake-a#art1"], {"fake-a#art1": 2, "fake-a#art2": 1}, 2) == 1.0
    )

    # fixtures：fake-q1（1/1）、fake-q2（0/1）、fake-q3（無 2 分條文，不計入平均）
    s = evaluate(load_run(RUN), load_qrels(QRELS), metrics=("recall2@5",))
    assert s["fake-q1"] == {"recall2@5": 1.0}
    assert s["fake-q2"] == {"recall2@5": 0.0}
    assert s["fake-q3"] == {}
    assert mean_scores(s, metrics=("recall2@5",)) == {"recall2@5": 0.5}


def test_judged_at_k_counts_zero_grade_items():
    assert judged_at_k([], {"fake-a#art1"}, 5) == 0.0
    assert judged_at_k(["fake-c#art2", "fake-z#art9"], {"fake-c#art1", "fake-c#art2"}, 2) == 0.5

    run = {"fake-q3": ["fake-c#art2", "fake-z#art9"]}
    qrels = load_qrels(QRELS)
    judged = load_judged(QRELS)
    # 傳入 judged 時，0 分的 fake-c#art2 也算已標註
    s = evaluate(run, {"fake-q3": qrels["fake-q3"]}, metrics=("judged@2",), judged=judged)
    assert s["fake-q3"]["judged@2"] == 0.5
    # 沒傳 judged 時直接報錯，避免默默退化成 Precision@k
    with pytest.raises(ValueError, match="必須傳入 judged"):
        evaluate(run, {"fake-q3": qrels["fake-q3"]}, metrics=("judged@2",))


def test_judged_at_k_counts_missing_hits_as_unjudged():
    """run 不足 k 筆時分母仍是 k，結果少的 run 不會看起來全部標過。"""
    judged = {"fake-c#art1", "fake-c#art2"}
    assert judged_at_k(["fake-c#art1", "fake-c#art2"], judged, 5) == 0.4


def test_cli_metrics_option_supports_recall2_and_judged(capsys):
    assert main([*CLI_INPUTS, "--metrics", "recall2@5,judged@5"]) == 0
    out = capsys.readouterr().out
    assert "recall2@5 0.5000" in out
    assert "judged@5" in out


def test_cli_reports_metric_no_query_can_score(tmp_path, capsys):
    """qrels 沒有 2 分條文時 recall2@k 算不出來，印出原因而不是 traceback。"""
    qrels = tmp_path / "no_grade2.qrels"
    qrels.write_text("fake-q3 0 fake-c#art1 1\nfake-q3 0 fake-c#art2 0\n", encoding="utf-8")
    missing = str(tmp_path / "none.jsonl")  # 不檢查 dev set 與 chunks
    argv = ["--run", str(RUN), "--qrels", str(qrels), "--queries", missing, "--chunks", missing]
    assert main([*argv, "--metrics", "recall@5,recall2@5"]) == 1
    assert "無法計算指標" in capsys.readouterr().out


def test_cli_reports_unknown_metric(capsys):
    assert main([*CLI_INPUTS, "--metrics", "recall@5,foo@5"]) == 1
    assert "無法計算指標" in capsys.readouterr().out


def test_cli_rejects_empty_metrics():
    with pytest.raises(SystemExit):
        main([*CLI_INPUTS, "--metrics", ","])
