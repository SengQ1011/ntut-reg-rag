"""兩位標註者的 qrels 一致性：重疊率、Cohen's kappa 與分歧清單。

用法：
    uv run python -m regrag.evaluation.agreement eval/dev.qrels 第二位標註者.qrels \
        [--pool 候選清單.txt] [--chunks data/chunks.jsonl]

比較範圍與限制：
- 只比兩人都標過的題目（以檔案裡出現過的 qid 為準，包含整題判 0 的題目）。
  只有一人出現過的題目多半是還沒標完，列出來但不算分；
  兩人都標過但其中一方整題判 0，代表對能不能回答有歧見，會另行列出並算進分數。
- qrels 只記相關的條文，看不出「兩人都判不相關」的條文。只比任一人標過的條文時，
  二元 kappa 一定 <= 0，沒有意義。所以分兩種：
  - 重疊率（不需要候選清單）：兩人都判相關的條文 ÷ 任一人判相關的條文。
  - kappa（需要 --pool）：候選清單是兩人都看過的條文，每行 `qid chunk_id`；
    清單裡沒標的當 0 分，補上「兩人都判不相關」的部分。有標註不在清單裡時，
    代表清單和實際看過的條文對不上（另一人可能根本沒看過），列出來且不算 kappa。
  - kappa 會隨清單大小改變（多放明顯不相關的條文就會變高），報告時要附上筆數與重疊率。
- 印出三級（0／1／2，對應 nDCG@10）與二元（分數 >= 1 算相關，對應 Recall@5、MRR）兩種 kappa，
  guidelines 以 0.6 為參考線。
"""

import argparse
from collections import Counter
from collections.abc import Iterable, Set
from pathlib import Path

from regrag.evaluation.run_eval import Qrels, _chunk_ids, _rows, check_inputs, load_qrels

KAPPA_REFERENCE = 0.6
Key = tuple[str, str]  # (qid, chunk_id)
Pair = tuple[int, int]  # (標註者 A 的分數, 標註者 B 的分數)


def load_pool(path: str | Path) -> set[Key]:
    """讀候選清單：每行 `qid chunk_id`。"""
    return {(qid, chunk_id) for _, (qid, chunk_id) in _rows(path, 2)}


def load_qids(path: str | Path) -> set[str]:
    """讀 qrels 檔案裡出現過的所有 qid（包含整題判 0 的題目）。"""
    return {qid for _, (qid, _, _, _) in _rows(path, 4)}


def labeled_keys(*qrels_list: Qrels) -> set[Key]:
    """所有標過（分數 >= 1）的 (qid, chunk_id)。"""
    return {(q, c) for qrels in qrels_list for q, docs in qrels.items() for c in docs}


def restrict(qrels: Qrels, qids: Set[str]) -> Qrels:
    """只留指定題目。"""
    return {q: docs for q, docs in qrels.items() if q in qids}


def label_pairs(a: Qrels, b: Qrels, pool: Set[Key] = frozenset()) -> dict[Key, Pair]:
    """任一人標過或在候選清單裡的 (qid, chunk_id) → (A 分數, B 分數)，沒標的當 0。"""
    keys = labeled_keys(a, b) | pool
    return {(q, c): (a.get(q, {}).get(c, 0), b.get(q, {}).get(c, 0)) for q, c in sorted(keys)}


def outside_pool(a: Qrels, b: Qrels, pool: Set[Key]) -> list[Key]:
    """標了但不在候選清單裡的條文。"""
    return sorted(labeled_keys(a, b) - pool)


def overlap(a: Qrels, b: Qrels) -> float:
    """兩人都判相關 ÷ 任一人判相關（Jaccard）。兩人都沒標任何條文時丟 ValueError。"""
    rel_a, rel_b = labeled_keys(a), labeled_keys(b)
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


def one_sided_qids(a: Iterable[str], b: Iterable[str]) -> tuple[list[str], list[str]]:
    """只有 A 標過、只有 B 標過的題目（常是漏標或題號打錯）。"""
    set_a, set_b = set(a), set(b)
    return sorted(set_a - set_b), sorted(set_b - set_a)


def all_zero_qids(qrels: Qrels, qids: Set[str]) -> list[str]:
    """在 qids 裡出現過、但 qrels 中沒有任何相關條文的題目（整題判 0）。"""
    return sorted(set(qids) - set(qrels))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="兩位標註者的 qrels 一致性")
    ap.add_argument("qrels_a", help="標註者 A 的 qrels")
    ap.add_argument("qrels_b", help="標註者 B 的 qrels")
    ap.add_argument("--pool", help="候選清單（每行 `qid chunk_id`），算 kappa 用")
    ap.add_argument("--chunks", default="data/chunks.jsonl", help="檢查 chunk_id 用")
    args = ap.parse_args(argv)

    a, b = load_qrels(args.qrels_a), load_qrels(args.qrels_b)
    qids_a, qids_b = load_qids(args.qrels_a), load_qids(args.qrels_b)
    pool = load_pool(args.pool) if args.pool else set()
    problems = _check_chunk_ids(args, a, b, pool)
    if problems:
        print(f"chunk_id 對不上，共 {len(problems)} 個問題，未比較：")
        for p in problems:
            print(f"  {p}")
        return 1
    common = qids_a & qids_b
    _print_one_sided(qids_a, qids_b, args.qrels_a, args.qrels_b)
    if not common:
        print("兩份 qrels 沒有共同標過的題目，無法比較")
        return 1
    a, b = restrict(a, common), restrict(b, common)
    pool = {(q, c) for q, c in pool if q in common}
    print(f"比較兩人都標過的 {len(common)} 題")
    _print_all_zero(a, b, common, args.qrels_a, args.qrels_b)
    if a or b:
        print(f"重疊率（兩人都判相關 ÷ 任一人判相關）：{overlap(a, b):.3f}")
    else:
        print("重疊率：無（兩人都沒有判相關的條文）")
    _print_kappa(a, b, pool, args.pool)
    _print_disagreements(label_pairs(a, b, pool))
    return 0


def _check_chunk_ids(args: argparse.Namespace, a: Qrels, b: Qrels, pool: set[Key]) -> list[str]:
    ids = _chunk_ids(args.chunks)
    if ids is None:
        return []
    problems = [f"{args.qrels_a}：{p}" for p in check_inputs(a, chunk_ids=ids)]
    problems += [f"{args.qrels_b}：{p}" for p in check_inputs(b, chunk_ids=ids)]
    problems += [f"候選清單的 {q} 有不存在的 chunk：{c}" for q, c in sorted(pool) if c not in ids]
    return problems


def _print_one_sided(a: Iterable[str], b: Iterable[str], name_a: str, name_b: str) -> None:
    for name, qids in zip((name_a, name_b), one_sided_qids(a, b), strict=True):
        if qids:
            print(f"只有 {name} 標的題目（不算進以下分數）：{' '.join(qids)}")


def _print_all_zero(a: Qrels, b: Qrels, common: Set[str], name_a: str, name_b: str) -> None:
    for name, qrels in ((name_a, a), (name_b, b)):
        zeros = all_zero_qids(qrels, common)
        if zeros:
            print(f"{name} 整題判 0 的題目（算進以下分數，請討論是否可回答）：{' '.join(zeros)}")


def _print_kappa(a: Qrels, b: Qrels, pool: set[Key], pool_path: str | None) -> None:
    if not pool_path:
        print("未計算 kappa：需要 --pool 候選清單，才知道哪些條文兩人都判不相關")
        return
    outside = outside_pool(a, b, pool)
    if outside:
        print(f"未計算 kappa：{len(outside)} 筆標註不在候選清單裡（清單可能給錯或不完整）：")
        for q, c in outside:
            print(f"  {q} {c}")
        return
    pairs = list(label_pairs(a, b, pool).values())
    agree = sum(x == y for x, y in pairs)
    print(f"候選清單 {len(pool)} 筆，分數相同 {agree} 筆（kappa 會隨清單大小改變，報告時附上筆數）")
    for name, kappa in (("三級 0/1/2", cohen_kappa(pairs)), ("二元", cohen_kappa(binarize(pairs)))):
        note = "" if kappa >= KAPPA_REFERENCE else f"  ← 低於 {KAPPA_REFERENCE}，準則可能不夠清楚"
        print(f"kappa（{name}）：{kappa:.3f}{note}")


def _print_disagreements(pairs: dict[Key, Pair]) -> None:
    diffs = [(q, c, x, y) for (q, c), (x, y) in pairs.items() if x != y]
    if not diffs:
        return
    print(f"\n分數不同 {len(diffs)} 筆（A → B），請討論後定案：")
    for q, c, x, y in diffs:
        print(f"  {q} {c} {x} → {y}")


if __name__ == "__main__":
    raise SystemExit(main())
