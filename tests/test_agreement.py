"""兩位標註者一致性：用 tests/fixtures/eval 的 small.qrels（A）、small_b.qrels（B）、
small_pool.txt（兩人都看過的 8 筆候選）與 small_chunks.jsonl。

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
    all_zero_qids,
    binarize,
    cohen_kappa,
    label_pairs,
    load_pool,
    load_qids,
    main,
    one_sided_qids,
    outside_pool,
    overlap,
    restrict,
)
from regrag.evaluation.run_eval import load_qrels

FIX = Path(__file__).parent / "fixtures" / "eval"
A, B, POOL = FIX / "small.qrels", FIX / "small_b.qrels", FIX / "small_pool.txt"
CHUNKS = ["--chunks", str(FIX / "small_chunks.jsonl")]


def _pairs() -> list[tuple[int, int]]:
    return list(label_pairs(load_qrels(A), load_qrels(B), load_pool(POOL)).values())


def _write(tmp_path: Path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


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


def test_outside_pool_lists_labels_missing_from_pool():
    pool = load_pool(POOL) - {("fake-q2", "fake-b#art2")}
    assert outside_pool(load_qrels(A), load_qrels(B), pool) == [("fake-q2", "fake-b#art2")]


def test_restrict_keeps_only_given_questions():
    assert restrict(load_qrels(A), {"fake-q2"}) == {"fake-q2": {"fake-b#art1": 2}}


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
    assert main([str(A), str(B), "--pool", str(POOL), *CHUNKS]) == 0
    out = capsys.readouterr().out
    assert "比較兩人都標過的 3 題" in out
    assert "重疊率（兩人都判相關 ÷ 任一人判相關）：0.600" in out
    assert "候選清單 8 筆，分數相同 5 筆" in out
    assert "kappa（三級 0/1/2）：0.400  ← 低於 0.6" in out
    assert "kappa（二元）：0.500  ← 低於 0.6" in out
    assert "分數不同 3 筆" in out
    assert "fake-q2 fake-b#art2 0 → 1" in out


def test_cli_without_pool_skips_kappa(capsys):
    assert main([str(A), str(B), *CHUNKS]) == 0
    out = capsys.readouterr().out
    assert "重疊率" in out
    assert "未計算 kappa：需要 --pool" in out
    assert "kappa（" not in out


def test_cli_skips_kappa_when_labels_outside_pool(tmp_path, capsys):
    # 清單的 qid 打錯：標註全落在清單外，不可默默算出 kappa
    wrong = "".join(f"x-{line}\n" for line in POOL.read_text(encoding="utf-8").splitlines())
    assert main([str(A), str(B), "--pool", _write(tmp_path, "p.txt", wrong), *CHUNKS]) == 0
    out = capsys.readouterr().out
    assert "未計算 kappa：5 筆標註不在候選清單裡" in out
    assert "  fake-q2 fake-b#art2" in out
    assert "kappa（" not in out
    assert "重疊率（兩人都判相關 ÷ 任一人判相關）：0.600" in out  # 重疊率與分歧照印
    assert "分數不同 3 筆" in out


def test_cli_excludes_one_sided_questions(tmp_path, capsys):
    # B 只標了 q1（還沒標完）：q2、q3 不算進分數，q1 兩人完全一致
    b = _write(tmp_path, "b.qrels", "fake-q1 0 fake-a#art1 2\nfake-q1 0 fake-a#art2 1\n")
    assert main([str(A), b, "--pool", str(POOL), *CHUNKS]) == 0
    out = capsys.readouterr().out
    assert f"只有 {A} 標的題目（不算進以下分數）：fake-q2 fake-q3" in out
    assert "比較兩人都標過的 1 題" in out
    assert "重疊率（兩人都判相關 ÷ 任一人判相關）：1.000" in out
    assert "候選清單 3 筆" in out
    assert "kappa（三級 0/1/2）：1.000\n" in out
    assert "分數不同" not in out


def test_cli_fails_without_common_questions(tmp_path, capsys):
    b = _write(tmp_path, "b.qrels", "fake-q9 0 fake-a#art1 1\n")
    assert main([str(A), b, *CHUNKS]) == 1
    assert "沒有共同標過的題目" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("qrels_b", "pool", "message"),
    [
        (
            "fake-q1 0 fake-a#art01 2\n",
            None,
            "b.qrels：qrels 的 fake-q1 標了不存在的 chunk：fake-a#art01",
        ),
        (None, "fake-q1 fake-z#art1\n", "候選清單的 fake-q1 有不存在的 chunk：fake-z#art1"),
    ],
)
def test_cli_rejects_unknown_chunk_ids(tmp_path, capsys, qrels_b, pool, message):
    b = _write(tmp_path, "b.qrels", qrels_b) if qrels_b else str(B)
    argv = [str(A), b, *CHUNKS] + (["--pool", _write(tmp_path, "p.txt", pool)] if pool else [])
    assert main(argv) == 1
    assert message in capsys.readouterr().out


def test_cli_same_file_has_no_disagreement(capsys):
    assert main([str(A), str(A), "--pool", str(POOL), *CHUNKS]) == 0
    out = capsys.readouterr().out
    assert "kappa（三級 0/1/2）：1.000\n" in out
    assert "分數不同" not in out


def test_load_qids_and_all_zero_qids(tmp_path):
    qrels_path = _write(
        tmp_path,
        "b.qrels",
        "fake-q1 0 fake-a#art1 2\nfake-q3 0 fake-c#art1 0\nfake-q3 0 fake-c#art2 0\n",
    )
    qids = load_qids(qrels_path)
    assert qids == {"fake-q1", "fake-q3"}
    assert all_zero_qids(load_qrels(qrels_path), qids) == ["fake-q3"]


def test_cli_separates_unlabeled_and_all_zero_questions(tmp_path, capsys):
    # B 還沒標 q2，但在 q3 寫了兩條 0 分：q2 排除、q3 算進分數且另行列出
    b = _write(
        tmp_path,
        "b.qrels",
        "fake-q1 0 fake-a#art1 2\n"
        "fake-q1 0 fake-a#art2 1\n"
        "fake-q3 0 fake-c#art1 0\n"
        "fake-q3 0 fake-c#art2 0\n",
    )
    assert main([str(A), b, "--pool", str(POOL), *CHUNKS]) == 0
    out = capsys.readouterr().out
    assert f"只有 {A} 標的題目（不算進以下分數）：fake-q2" in out
    assert f"{b} 整題判 0 的題目（算進以下分數，請討論是否可回答）：fake-q3" in out
    assert "比較兩人都標過的 2 題" in out
    assert "候選清單 5 筆" in out
    assert "fake-q3 fake-c#art1 1 → 0" in out


def test_cli_both_all_zero_handles_overlap_and_kappa(tmp_path, capsys):
    a = _write(tmp_path, "a.qrels", "fake-q3 0 fake-c#art1 0\n")
    b = _write(tmp_path, "b.qrels", "fake-q3 0 fake-c#art1 0\n")
    assert main([a, b, "--pool", str(POOL), *CHUNKS]) == 0
    out = capsys.readouterr().out
    assert f"{a} 整題判 0 的題目" in out
    assert f"{b} 整題判 0 的題目" in out
    assert "重疊率：無" in out
    assert "kappa（三級 0/1/2）：1.000\n" in out
