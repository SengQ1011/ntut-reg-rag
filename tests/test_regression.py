"""回歸檢查：用 tests/fixtures/eval 的假 run 與 qrels。

這組假資料的平均 Recall@5 = 1/3（手算見 test_run_eval.py）。
"""

import json
from pathlib import Path

import pytest

from regrag.evaluation.regression import (
    file_sha256,
    find_regression,
    load_baseline,
    main,
    save_baseline,
)

FIX = Path(__file__).parent / "fixtures" / "eval"
RUN = FIX / "small.trec"
QRELS = FIX / "small.qrels"
INPUTS = [
    "--run",
    str(RUN),
    "--qrels",
    str(QRELS),
    "--queries",
    str(FIX / "small_dev.jsonl"),
    "--chunks",
    str(FIX / "small_chunks.jsonl"),
]
SCORES = {"recall@5": 0.5, "mrr": 0.4, "ndcg@10": 0.3}


def _baseline(tmp_path: Path, recall: float, sha: str | None = None) -> list[str]:
    path = tmp_path / "baseline.json"
    save_baseline(path, {**SCORES, "recall@5": recall}, sha or file_sha256(QRELS))
    return [*INPUTS, "--baseline", str(path)]


@pytest.mark.parametrize(
    ("current", "regressed"),
    [(0.48, False), (0.479, True), (0.6, False)],  # 剛好掉 0.02 不算回歸
)
def test_find_regression_threshold(current, regressed):
    result = find_regression({**SCORES, "recall@5": current}, SCORES)
    assert (result is not None) == regressed


def test_find_regression_message_names_both_values():
    assert find_regression({**SCORES, "recall@5": 0.4}, SCORES) == (
        "recall@5 從 0.5000 掉到 0.4000（-0.1000），超過容許的 0.02"
    )


def test_baseline_round_trip(tmp_path):
    path = tmp_path / "baseline.json"
    save_baseline(path, SCORES, "abc")
    assert load_baseline(path) == (SCORES, "abc")


def test_load_baseline_rejects_missing_fields(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"recall@5": 0.5}), encoding="utf-8")
    with pytest.raises(ValueError, match="qrels_sha256"):
        load_baseline(path)


def test_cli_passes_within_tolerance(tmp_path, capsys):
    assert main(_baseline(tmp_path, 0.35)) == 0  # 本次 1/3，掉 0.0167
    assert "recall@5    0.3500   0.3333" in capsys.readouterr().out


def test_cli_fails_on_regression(tmp_path, capsys):
    assert main(_baseline(tmp_path, 0.36)) == 1  # 掉 0.0267
    assert "回歸：recall@5 從 0.3600 掉到 0.3333" in capsys.readouterr().out


def test_cli_suggests_update_when_much_better(tmp_path, capsys):
    assert main(_baseline(tmp_path, 0.2)) == 0
    assert "可以考慮用 --update" in capsys.readouterr().out


def test_cli_rejects_baseline_from_other_qrels(tmp_path, capsys):
    assert main(_baseline(tmp_path, 0.3333, sha="0" * 64)) == 1
    out = capsys.readouterr().out
    assert "舊基準不能比" in out
    assert "recall@5" not in out


def test_cli_fails_without_baseline(tmp_path, capsys):
    assert main([*INPUTS, "--baseline", str(tmp_path / "none.json")]) == 1
    assert "請先用 --update 建立" in capsys.readouterr().out


def test_cli_update_writes_current_scores(tmp_path):
    path = tmp_path / "baseline.json"
    assert main([*INPUTS, "--baseline", str(path), "--update"]) == 0
    scores, sha = load_baseline(path)
    assert scores == pytest.approx({"recall@5": 1 / 3, "mrr": 2 / 9, "ndcg@10": 0.325371}, abs=1e-6)
    assert sha == file_sha256(QRELS)


def test_cli_refuses_mismatched_qrels(tmp_path, capsys):
    bad = tmp_path / "bad.qrels"
    bad.write_text("fake-q1 0 fake-a#art01 2\n", encoding="utf-8")
    argv = [*_baseline(tmp_path, 0.3), "--qrels", str(bad)]
    assert main(argv) == 1
    assert "fake-a#art01" in capsys.readouterr().out
