"""讀 TREC run 檔與 qrels，算 Recall@5、MRR、nDCG@10。

用法：uv run python -m regrag.evaluation.run_eval --run eval/runs/bm25.trec [--qrels eval/dev.qrels]

約定（見 eval/guidelines.md）：
- 只評 qrels 裡有相關條文的題目；run 裡多出來的 qid（例如無解題）忽略。
- qrels 有、run 沒有的題目，三個指標都算 0，不會被跳過。
- Recall@5 與 MRR：分數 >= 1 都算相關；nDCG@10 用 0／1／2 分級分數當 gain。
- run 依每行的 rank 欄排序（不是 score），和 ② 輸出的 rank 一致。
"""

import argparse
import math
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

Qrels = dict[str, dict[str, int]]  # qid → {chunk_id: 分數}
Run = dict[str, list[str]]  # qid → 依 rank 排好的 chunk_id

METRICS = ("recall@5", "mrr", "ndcg@10")


def load_qrels(path: str | Path) -> Qrels:
    """讀 TREC qrels：`qid 0 chunk_id 分數`。分數 0 的行不算相關，直接略過。"""
    qrels: Qrels = defaultdict(dict)
    seen: set[tuple[str, str]] = set()  # 含 0 分的行，用來抓重複標註
    for no, fields in _rows(path, 4):
        qid, _, chunk_id, grade_text = fields
        grade = _to_int(grade_text, path, no)
        if grade < 0:
            raise ValueError(f"{path}:{no} 分數不可為負：{grade}")
        if (qid, chunk_id) in seen:
            raise ValueError(f"{path}:{no} {qid} 重複標註 {chunk_id}")
        seen.add((qid, chunk_id))
        if grade > 0:
            qrels[qid][chunk_id] = grade
    return {qid: docs for qid, docs in qrels.items() if docs}


def load_run(path: str | Path) -> Run:
    """讀 TREC run：`qid Q0 chunk_id rank score tag`，每題依 rank 由小到大排序。"""
    ranked: dict[str, dict[int, str]] = defaultdict(dict)  # qid → {rank: chunk_id}
    first_line: dict[tuple[str, str], int] = {}  # (qid, chunk_id) → 第一次出現的行號
    for no, fields in _rows(path, 6):
        qid, _, chunk_id, rank_text, _, _ = fields
        rank = _to_int(rank_text, path, no)
        if rank in ranked[qid]:
            raise ValueError(f"{path}:{no} {qid} 有重複的 rank {rank}")
        if (qid, chunk_id) in first_line:
            prev = first_line[(qid, chunk_id)]
            raise ValueError(f"{path}:{no} {qid} 的 {chunk_id} 已在第 {prev} 行出現")
        ranked[qid][rank] = chunk_id
        first_line[(qid, chunk_id)] = no
    return {qid: [by_rank[r] for r in sorted(by_rank)] for qid, by_rank in ranked.items()}


def recall_at_k(ranking: list[str], relevant: dict[str, int], k: int = 5) -> float:
    """前 k 筆找回的相關條文數 ÷ 相關條文總數。"""
    found = sum(1 for c in ranking[:k] if c in relevant)
    return found / len(relevant)


def reciprocal_rank(ranking: list[str], relevant: dict[str, int]) -> float:
    """第一筆相關條文名次的倒數；整份 run 都沒有就是 0。"""
    for i, chunk_id in enumerate(ranking, start=1):
        if chunk_id in relevant:
            return 1 / i
    return 0.0


def ndcg_at_k(ranking: list[str], relevant: dict[str, int], k: int = 10) -> float:
    """gain = qrels 分數，折扣 log2(名次 + 1)；除以理想排序的 DCG。"""
    gains = [relevant.get(c, 0) for c in ranking[:k]]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    return _dcg(gains) / _dcg(ideal)


def evaluate(run: Run, qrels: Qrels) -> dict[str, dict[str, float]]:
    """回傳 qid → {指標: 值}，涵蓋 qrels 的每一題。"""
    scores: dict[str, dict[str, float]] = {}
    for qid, relevant in qrels.items():
        ranking = run.get(qid, [])
        scores[qid] = {
            "recall@5": recall_at_k(ranking, relevant, 5),
            "mrr": reciprocal_rank(ranking, relevant),
            "ndcg@10": ndcg_at_k(ranking, relevant, 10),
        }
    return scores


def mean_scores(per_query: dict[str, dict[str, float]]) -> dict[str, float]:
    """各指標對題目取平均。沒有題目時丟 ValueError，不回傳 0 以免誤導。"""
    if not per_query:
        raise ValueError("qrels 沒有任何可評估的題目")
    n = len(per_query)
    return {m: sum(s[m] for s in per_query.values()) / n for m in METRICS}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="算 Recall@5、MRR、nDCG@10")
    ap.add_argument("--run", required=True, help="TREC run 檔，例如 eval/runs/bm25.trec")
    ap.add_argument("--qrels", default="eval/dev.qrels")
    ap.add_argument("--per-query", action="store_true", help="另外列出每題的分數")
    args = ap.parse_args(argv)

    run = load_run(args.run)
    qrels = load_qrels(args.qrels)
    per_query = evaluate(run, qrels)
    missing = sorted(set(qrels) - set(run))

    print(f"run: {args.run}")
    print(f"qrels: {args.qrels}（{len(qrels)} 題）")
    if missing:
        print(f"run 缺少 {len(missing)} 題，以 0 分計：{' '.join(missing)}")
    if args.per_query:
        for qid, s in sorted(per_query.items()):
            print(qid, " ".join(f"{m}={s[m]:.4f}" for m in METRICS))
    for metric, value in mean_scores(per_query).items():
        print(f"{metric:<9} {value:.4f}")
    return 0


def _rows(path: str | Path, n_fields: int) -> Iterator[tuple[int, list[str]]]:
    """逐行產生 (行號, 欄位)，跳過空行；欄數不對丟 ValueError。

    用 utf-8-sig 開檔：記事本或 Excel 存的檔案開頭常有 BOM，
    不去掉的話第一題的 qid 會對不上，被默默算成 0 分。
    """
    with open(path, encoding="utf-8-sig") as f:
        for no, line in enumerate(f, start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != n_fields:
                raise ValueError(f"{path}:{no} 應有 {n_fields} 欄，實際 {len(fields)} 欄")
            yield no, fields


def _to_int(text: str, path: str | Path, no: int) -> int:
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"{path}:{no} 不是整數：{text}") from None


def _dcg(gains: list[int]) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))


if __name__ == "__main__":
    raise SystemExit(main())
