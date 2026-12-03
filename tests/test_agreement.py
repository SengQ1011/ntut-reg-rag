"""兩位標註者一致性：用 tests/fixtures/eval 的 small.qrels（A）、small_b.qrels（B）、
small_pool.txt（兩人都看過的 8 筆候選）。

候選 8 筆的（A, B）分數：
    q1 a#art1 (2,2)  a#art2 (1,0)  a#art3 (0,0)
    q2 b#art1 (2,1)  b#art2 (0,1)  b#art3 (0,0)
    q3 c#art1 (1,1)  c#art2 (0,0)   ← small.qrels 的 c#art2 是 0 分，等於沒標
重疊率：兩人都相關 {a1, b1, c1} = 3，任一人相關 {a1, a2, b1, b2, c1} = 5 → 0.6
三級 kappa：一致 5/8 = .625；A 的 2/1/0 = .25/.25/.5，B = .125/.375/.5
            期望 .03125 + .09375 + .25 = .375 → (.625 − .375) / .625 = 0.4
二元 kappa：一致 6/8 = .75；兩人相關都是 .5，期望 .5 → (.75 − .5) / .5 = 0.5
"""

from pathlib import Path

import pytest

from regrag.evaluation.agreement import (
    binarize,
    cohen_kappa,
    label_pairs,
    load_pool,
    main,
    one_sided_qids,
    overlap,
)
from regrag.evaluation.run_eval import load_qrels

FIX = Path(__file__).parent / "fixtures" / "eval"
A, B, POOL = FIX / "small.qrels", FIX / "small_b.qrels", FIX / "small_pool.txt"


def _pairs() -> list[tuple[int, int]]:
    return list(label_pairs(load_qrels(A), load_qrels(B), load_pool(POOL)).values())


def test_label_pairs_without_pool_only_has_labeled_items():
    assert label_pairs(load_qrels(A), load_qrels(B)) == {
        ("fake-q1", "fake-a#art1"): (2, 2),
        ("fake-q1", "fake-a#art2"): (1, 0),
        ("fake-q2", "fake-b#art1"): (2, 1),
        ("fake-q2", "fake-b#art2"): (0, 1),
        ("fake-q3", "fake-c#art1"): (1, 1),
    }


def test_label_pairs_adds_pool_items_as_zero():
    pairs = label_pairs(load_qrels(A), load_qrels(B), load_pool(POOL))
    assert len(pairs) == 8
    assert pairs[("fake-q2", "fake-b#art3")] == (0, 0)


def test_overlap():
    assert overlap(load_qrels(A), load_qrels(B)) == pytest.approx(0.6)


def test_overlap_rejects_empty():
    with pytest.raises(ValueError, match="都沒有標註"):
        overlap({}, {})


def test_cohen_kappa_three_level():
    assert cohen_kappa(_pairs()) == pytest.approx(0.4)


def test_cohen_kappa_binary():
    assert cohen_kappa(binarize(_pairs())) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        ([(2, 2), (1, 1), (0, 0)], 1.0),  # 完全一致
        ([(1, 1), (1, 1)], 1.0),  # 全部同一個分數，期望一致度為 1
        ([(1, 0), (0, 1)], -1.0),  # 完全相反
    ],
)
def test_cohen_kappa_edge_cases(pairs, expected):
    assert cohen_kappa(pairs) == pytest.approx(expected)


def test_cohen_kappa_rejects_empty():
    with pytest.raises(ValueError, match="沒有可以比較"):
        cohen_kappa([])


def test_one_sided_qids():
    a = {"q1": {"x": 1}, "q2": {"y": 2}}
    b = {"q2": {"y": 2}, "q3": {"z": 1}}
    assert one_sided_qids(a, b) == (["q1"], ["q3"])


def test_cli_with_pool(capsys):
    assert main([str(A), str(B), "--pool", str(POOL)]) == 0
    out = capsys.readouterr().out
    assert "重疊率（兩人都判相關 ÷ 任一人判相關）：0.600" in out
    assert "比較 8 筆（候選 8 筆加上清單外的標註），分數相同 5 筆" in out
    assert "kappa（三級 0/1/2）：0.400  ← 低於 0.6" in out
    assert "kappa（二元）：0.500  ← 低於 0.6" in out
    assert "分數不同 3 筆" in out
    assert "fake-q2 fake-b#art2 0 → 1" in out


def test_cli_without_pool_skips_kappa(capsys):
    assert main([str(A), str(B)]) == 0
    out = capsys.readouterr().out
    assert "重疊率" in out
    assert "未計算 kappa" in out
    assert "kappa（" not in out


def test_cli_same_file_has_no_disagreement(capsys):
    assert main([str(A), str(A), "--pool", str(POOL)]) == 0
    out = capsys.readouterr().out
    assert "kappa（三級 0/1/2）：1.000\n" in out
    assert "分數不同" not in out


def test_cli_reports_one_sided_questions(tmp_path, capsys):
    b = tmp_path / "b.qrels"
    b.write_text("fake-q1 0 fake-a#art1 2\nfake-q9 0 fake-z#art1 1\n", encoding="utf-8")
    assert main([str(A), str(b)]) == 0
    out = capsys.readouterr().out
    assert f"只有 {A} 標的題目：fake-q2 fake-q3" in out
    assert f"只有 {b} 標的題目：fake-q9" in out


def test_cli_fails_when_both_empty(tmp_path, capsys):
    empty = tmp_path / "empty.qrels"
    empty.write_text("", encoding="utf-8")
    assert main([str(empty), str(empty)]) == 1
    assert "都沒有標註" in capsys.readouterr().out
