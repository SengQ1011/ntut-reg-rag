"""兩位標註者的 qrels 一致性：重疊率、Cohen's kappa 與分歧清單。

用法：
    uv run python -m regrag.evaluation.agreement eval/dev.qrels 第二位標註者.qrels \
        [--pool 候選清單.txt]

qrels 只記相關的條文，看不出「兩人都判不相關」的條文。只比任一人標過的條文時，
二元 kappa 一定 <= 0，沒有意義。所以分兩種：
- 重疊率（不需要候選清單）：兩人都判相關的條文 ÷ 任一人判相關的條文。
- kappa（需要 --pool）：候選清單是兩人都看過的條文，每行 `qid chunk_id`；
  清單裡沒標的當 0 分，補上「兩人都判不相關」的部分。印出三級（0／1／2，對應 nDCG@10）
  與二元（分數 >= 1 算相關，對應 Recall@5 與 MRR）兩種，guidelines 以 0.6 為參考線。
"""

import argparse
from collections import Counter
from collections.abc import Set
from pathlib import Path

from regrag.evaluation.run_eval import Qrels, _rows, load_qrels

KAPPA_REFERENCE = 0.6
Key = tuple[str, str]  # (qid, chunk_id)
Pair = tuple[int, int]  # (標註者 A 的分數, 標註者 B 的分數)


def load_pool(path: str | Path) -> set[Key]:
    """讀候選清單：每行 `qid chunk_id`。"""
    return {(qid, chunk_id) for _, (qid, chunk_id) in _rows(path, 2)}


def label_pairs(a: Qrels, b: Qrels, pool: Set[Key] = frozenset()) -> dict[Key, Pair]:
    """任一人標過或在候選清單裡的 (qid, chunk_id) → (A 分數, B 分數)，沒標的當 0。"""
    keys = {(q, c) for qrels in (a, b) for q, docs in qrels.items() for c in docs} | pool
    return {(q, c): (a.get(q, {}).get(c, 0), b.get(q, {}).get(c, 0)) for q, c in sorted(keys)}


def overlap(a: Qrels, b: Qrels) -> float:
    """兩人都判相關 ÷ 任一人判相關（Jaccard）。兩人都沒標任何條文時丟 ValueError。"""
    rel_a = {(q, c) for q, docs in a.items() for c in docs}
    rel_b = {(q, c) for q, docs in b.items() for c in docs}
    if not rel_a | rel_b:
        raise ValueError("兩份 qrels 都沒有標註")
    return len(rel_a & rel_b) / len(rel_a | rel_b)


def cohen_kappa(pairs: list[Pair]) -> float:
    """Cohen's kappa。兩人全部標同一個分數時（期望一致度為 1）回傳 1.0。"""
    if not pairs:
        raise ValueError("沒有可以比較的標註")
    n = len(pairs)
    observed = sum(x == y for x, y in pairs) / n
    count_a, count_b = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    expected = sum(count_a[k] * count_b[k] for k in count_a) / n**2
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def binarize(pairs: list[Pair]) -> list[Pair]:
    """分數 >= 1 算相關。"""
    return [(int(x >= 1), int(y >= 1)) for x, y in pairs]


def one_sided_qids(a: Qrels, b: Qrels) -> tuple[list[str], list[str]]:
    """只有 A 標過、只有 B 標過的題目（常是漏標或題號打錯）。"""
    return sorted(set(a) - set(b)), sorted(set(b) - set(a))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="兩位標註者的 qrels 一致性")
    ap.add_argument("qrels_a", help="標註者 A 的 qrels")
    ap.add_argument("qrels_b", help="標註者 B 的 qrels")
    ap.add_argument("--pool", help="候選清單（每行 `qid chunk_id`），算 kappa 用")
    args = ap.parse_args(argv)

    a, b = load_qrels(args.qrels_a), load_qrels(args.qrels_b)
    if not a and not b:
        print("兩份 qrels 都沒有標註")
        return 1
    print(f"重疊率（兩人都判相關 ÷ 任一人判相關）：{overlap(a, b):.3f}")
    pool = load_pool(args.pool) if args.pool else set()
    pairs = label_pairs(a, b, pool)
    if args.pool:
        _print_kappa(list(pairs.values()), len(pool))
    else:
        print("未計算 kappa：需要 --pool 候選清單，才知道哪些條文兩人都判不相關")
    _print_one_sided(a, b, args.qrels_a, args.qrels_b)
    _print_disagreements(pairs)
    return 0


def _print_kappa(pairs: list[Pair], n_pool: int) -> None:
    agree = sum(x == y for x, y in pairs)
    print(f"比較 {len(pairs)} 筆（候選 {n_pool} 筆加上清單外的標註），分數相同 {agree} 筆")
    for name, kappa in (("三級 0/1/2", cohen_kappa(pairs)), ("二元", cohen_kappa(binarize(pairs)))):
        note = "" if kappa >= KAPPA_REFERENCE else f"  ← 低於 {KAPPA_REFERENCE}，準則可能不夠清楚"
        print(f"kappa（{name}）：{kappa:.3f}{note}")


def _print_one_sided(a: Qrels, b: Qrels, name_a: str, name_b: str) -> None:
    only_a, only_b = one_sided_qids(a, b)
    if only_a:
        print(f"只有 {name_a} 標的題目：{' '.join(only_a)}")
    if only_b:
        print(f"只有 {name_b} 標的題目：{' '.join(only_b)}")


def _print_disagreements(pairs: dict[Key, Pair]) -> None:
    diffs = [(q, c, x, y) for (q, c), (x, y) in pairs.items() if x != y]
    if not diffs:
        return
    print(f"\n分數不同 {len(diffs)} 筆（A → B），請討論後定案：")
    for q, c, x, y in diffs:
        print(f"  {q} {c} {x} → {y}")


if __name__ == "__main__":
    raise SystemExit(main())
