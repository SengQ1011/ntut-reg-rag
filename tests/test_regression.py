"""回歸檢查：用 tests/fixtures/eval 的假 run 與 qrels。

這組假資料的平均 Recall@5 = 1/3（手算見 test_run_eval.py）；run 缺 fake-q3。
"""

import json
from pathlib import Path

import pytest

from regrag.evaluation import load_queries
from regrag.evaluation.regression import (
    dev_fingerprint,
    find_regression,
    load_baseline,
    main,
    save_baseline,
)
from regrag.evaluation.run_eval import load_qrels

FIX = Path(__file__).parent / "fixtures" / "eval"
RUN = FIX / "small.trec"
QRELS = FIX / "small.qrels"
DEV = FIX / "small_dev.jsonl"
INPUTS = [
    "--run",
    str(RUN),
    "--qrels",
    str(QRELS),
    "--queries",
    str(DEV),
    "--chunks",
    str(FIX / "small_chunks.jsonl"),
]
SCORES = {"recall@5": 0.5, "mrr": 0.4, "ndcg@10": 0.3}
QRELS_TEXT = "fake-q1 0 fake-a#art1 2\nfake-q1 0 fake-a#art2 1\nfake-q2 0 fake-b#art1 2\n"


def _fixture_fingerprint() -> str:
    return dev_fingerprint(load_qrels(QRELS), load_queries(DEV))


def _baseline(tmp_path: Path, recall: float, fp: str | None = None) -> list[str]:
    path = tmp_path / "baseline.json"
    save_baseline(path, {**SCORES, "recall@5": recall}, fp or _fixture_fingerprint())
    return [*INPUTS, "--baseline", str(path)]


def _qrels_fp(tmp_path: Path, text: str, encoding: str = "utf-8") -> str:
    path = tmp_path / "x.qrels"
    path.write_bytes(text.encode(encoding))
    return dev_fingerprint(load_qrels(path), load_queries(DEV))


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


@pytest.mark.parametrize(
    ("text", "encoding"),
    [
        (QRELS_TEXT.replace("\n", "\r\n"), "utf-8"),  # Windows checkout 出來的 CRLF
        (QRELS_TEXT, "utf-8-sig"),  # BOM
        ("".join(reversed(QRELS_TEXT.splitlines(keepends=True))), "utf-8"),  # 行序
        (QRELS_TEXT.rstrip("\n") + "\n\n  \n", "utf-8"),  # 空行、空白
        (QRELS_TEXT.rstrip("\n"), "utf-8"),  # 少檔尾換行
    ],
)
def test_fingerprint_ignores_file_formatting(tmp_path, text, encoding):
    assert _qrels_fp(tmp_path, text, encoding) == _qrels_fp(tmp_path, QRELS_TEXT)


@pytest.mark.parametrize(
    "text",
    [
        QRELS_TEXT.replace("fake-b#art1 2", "fake-b#art1 1"),  # 改分數
        QRELS_TEXT.replace("fake-q1 0 fake-a#art2 1\n", ""),  # 刪一行
    ],
)
def test_fingerprint_changes_when_labels_change(tmp_path, text):
    assert _qrels_fp(tmp_path, text) != _qrels_fp(tmp_path, QRELS_TEXT)


def test_fingerprint_changes_when_query_text_changes():
    qrels, queries = load_qrels(QRELS), load_queries(DEV)
    edited = [queries[0].model_copy(update={"query": queries[0].query + "？"}), *queries[1:]]
    assert dev_fingerprint(qrels, edited) != dev_fingerprint(qrels, queries)


def test_baseline_round_trip(tmp_path):
    path = tmp_path / "baseline.json"
    save_baseline(path, SCORES, "abc")
    assert load_baseline(path) == (SCORES, "abc")


def test_load_baseline_rejects_missing_fields(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"recall@5": 0.5}), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        load_baseline(path)


def test_cli_passes_within_tolerance(tmp_path, capsys):
    assert main(_baseline(tmp_path, 0.35)) == 0  # 本次 1/3，掉 0.0167
    out = capsys.readouterr().out
    assert "recall@5    0.3500   0.3333" in out
    assert "注意：run 缺少 1 題，以 0 分計：fake-q3" in out


def test_cli_fails_on_regression(tmp_path, capsys):
    assert main(_baseline(tmp_path, 0.36)) == 1  # 掉 0.0267
    assert "回歸：recall@5 從 0.3600 掉到 0.3333" in capsys.readouterr().out


@pytest.mark.parametrize(("baseline", "hint"), [(0.2, True), (1 / 3 - 0.02, False)])
def test_cli_suggests_update_only_when_clearly_better(tmp_path, capsys, baseline, hint):
    # 剛好高 0.02 不提示（和回歸判斷一樣四捨五入）
    assert main(_baseline(tmp_path, baseline)) == 0
    assert ("可以考慮用 --update" in capsys.readouterr().out) == hint


def test_cli_rejects_baseline_from_other_dev_set(tmp_path, capsys):
    assert main(_baseline(tmp_path, 0.3333, fp="0" * 64)) == 1
    out = capsys.readouterr().out
    assert "舊基準不能比" in out
    assert "recall@5" not in out


def test_cli_fails_without_baseline(tmp_path, capsys):
    assert main([*INPUTS, "--baseline", str(tmp_path / "none.json")]) == 1
    assert "請先用 --update 建立" in capsys.readouterr().out


def test_cli_fails_without_queries(tmp_path, capsys):
    argv = [*_baseline(tmp_path, 0.3), "--queries", str(tmp_path / "none.jsonl")]
    assert main(argv) == 1
    assert "不能省略" in capsys.readouterr().out


def test_cli_update_writes_current_scores(tmp_path, capsys):
    path = tmp_path / "baseline.json"
    assert main([*INPUTS, "--baseline", str(path), "--update"]) == 0
    scores, fp = load_baseline(path)
    assert scores == pytest.approx({"recall@5": 1 / 3, "mrr": 2 / 9, "ndcg@10": 0.325371}, abs=1e-6)
    assert fp == _fixture_fingerprint()
    out = capsys.readouterr().out
    assert "recall@5         -   0.3333" in out  # 沒有舊基準
    assert "run 缺少 1 題" in out


def test_cli_update_shows_old_and_new(tmp_path, capsys):
    argv = [*_baseline(tmp_path, 0.5), "--update"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "metric         old      new" in out
    assert "recall@5    0.5000   0.3333" in out


def test_cli_refuses_mismatched_qrels(tmp_path, capsys):
    bad = tmp_path / "bad.qrels"
    bad.write_text("fake-q1 0 fake-a#art01 2\n", encoding="utf-8")
    argv = [*_baseline(tmp_path, 0.3), "--qrels", str(bad)]
    assert main(argv) == 1
    assert "fake-a#art01" in capsys.readouterr().out
