"""讀 TREC run 檔與 qrels，算 Recall@5、MRR、nDCG@10（亦支援 recall2@k、judged@k）。

用法：uv run python -m regrag.evaluation.run_eval --run eval/runs/bm25.trec [--qrels eval/dev.qrels]

算指標前會先用 --queries（預設 eval/dev.jsonl）與 --chunks（預設 data/chunks.jsonl）
檢查 qrels：qid 不在 dev set、標到無解題、可回答題沒標、chunk_id 不存在，任一項就不算指標。

約定（見 eval/guidelines.md）：
- 只評 qrels 裡有相關條文的題目；run 裡多出來的 qid（例如無解題）忽略。
- qrels 有、run 沒有的題目，三個指標都算 0，不會被跳過。
- Recall@5 與 MRR：分數 >= 1 都算相關；nDCG@10 用 0／1／2 分級分數當 gain。
- recall2@k 只算 2 分條文，沒有 2 分條文的題目會跳過（不計入平均）。
- judged@k 算前 k 筆在 qrels 出現過（含 0 分）的比例，呼叫 evaluate() 時須傳入 judged。
- run 依每行的 rank 欄排序（不是 score），和 ② 輸出的 rank 一致。
"""

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TypeVar

from regrag.ingest import load_chunks
from regrag.schemas import DevQuery

T = TypeVar("T")
Qrels = dict[str, dict[str, int]]  # qid → {chunk_id: 分數}
Judged = dict[str, set[str]]  # qid → qrels 出現過的 chunk_id（含 0 分）
Run = dict[str, list[str]]  # qid → 依 rank 排好的 chunk_id

METRICS = ("recall@5", "mrr", "ndcg@10")
MAX_GRADE = 2  # guidelines 的分級：0 不相關／1 相關但不夠／2 直接能答


def _read_qrels(path: str | Path) -> tuple[Qrels, Judged]:
    """讀 TREC qrels 並驗證格式；同時回傳相關條文（>0 分）與所有已標註條文（含 0 分）。"""
    qrels: Qrels = defaultdict(dict)
    judged: Judged = defaultdict(set)
    seen: set[tuple[str, str]] = set()  # 含 0 分的行，用來抓重複標註
    for no, fields in _rows(path, 4):
        qid, _, chunk_id, grade_text = fields
        grade = _to_int(grade_text, path, no)
        if not 0 <= grade <= MAX_GRADE:
            raise ValueError(f"{path}:{no} 分數只能是 0～{MAX_GRADE}：{grade}")
        if (qid, chunk_id) in seen:
            raise ValueError(f"{path}:{no} {qid} 重複標註 {chunk_id}")
        seen.add((qid, chunk_id))
        judged[qid].add(chunk_id)
        if grade > 0:
            qrels[qid][chunk_id] = grade
    return {qid: docs for qid, docs in qrels.items() if docs}, dict(judged)


def load_qrels(path: str | Path) -> Qrels:
    """讀 TREC qrels：`qid 0 chunk_id 分數`（0～2）。分數 0 的行不算相關，直接略過。"""
    qrels, _ = _read_qrels(path)
    return qrels


def load_judged(path: str | Path) -> Judged:
    """讀 TREC qrels 內所有出現過的 chunk_id（含 0 分），供 judged@k 使用。"""
    _, judged = _read_qrels(path)
    return judged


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


def load_queries(path: str | Path) -> list[DevQuery]:
    """讀 dev.jsonl，每行驗證成 DevQuery。"""
    with open(path, encoding="utf-8-sig") as f:
        return [DevQuery.model_validate(json.loads(line)) for line in f if line.strip()]


def check_inputs(
    qrels: Qrels,
    queries: list[DevQuery] | None = None,
    chunk_ids: set[str] | None = None,
) -> list[str]:
    """找出會讓題目被默默算成 0 分或漏評的問題；回傳問題描述，沒問題就是空 list。

    - qrels 的 qid 必須在 dev set 裡，而且 answerable=true（無解題不進 qrels）
    - 每題可回答的題目都要有 qrels
    - qrels 的 chunk_id 必須存在於 chunks（打錯字、① 重切後改 id 都會在這裡抓到）
    沒給 queries 或 chunk_ids 的項目就不檢查。
    """
    problems: list[str] = []
    if queries is not None:
        answerable = {q.qid for q in queries if q.answerable}
        known = {q.qid for q in queries}
        for qid in sorted(set(qrels) - known):
            problems.append(f"qrels 的 {qid} 不在 dev set 裡")
        for qid in sorted((set(qrels) & known) - answerable):
            problems.append(f"qrels 的 {qid} 是無解題（answerable=false），不該有 qrels")
        for qid in sorted(answerable - set(qrels)):
            problems.append(f"可回答題 {qid} 沒有 qrels")
    if chunk_ids is not None:
        for qid, docs in sorted(qrels.items()):
            for chunk_id in sorted(set(docs) - chunk_ids):
                problems.append(f"qrels 的 {qid} 標了不存在的 chunk：{chunk_id}")
    return problems


def recall_at_k(ranking: list[str], relevant: dict[str, int], k: int = 5) -> float:
    """前 k 筆找回的相關條文數 ÷ 相關條文總數。"""
    found = sum(1 for c in ranking[:k] if c in relevant)
    return found / len(relevant)


def recall2_at_k(ranking: list[str], relevant: Mapping[str, int], k: int = 5) -> float | None:
    """前 k 筆找回的 2 分條文數 ÷ 2 分條文總數；沒有 2 分條文時回傳 None。"""
    grade2 = {c for c, g in relevant.items() if g == MAX_GRADE}
    if not grade2:
        return None
    found = sum(1 for c in ranking[:k] if c in grade2)
    return found / len(grade2)


def judged_at_k(ranking: list[str], judged: Collection[str], k: int = 5) -> float:
    """前 k 筆中在 qrels 出現過（含 0 分）的條數 ÷ k。

    分母固定是 k：run 不足 k 筆時缺的部分算未標註，結果少的 run 才不會看起來全部標過。
    """
    return sum(1 for c in ranking[:k] if c in judged) / k


def reciprocal_rank(ranking: list[str], relevant: dict[str, int], k: int | None = None) -> float:
    """第一筆相關條文名次的倒數；整份 run（或前 k 筆）都沒有就是 0。"""
    items = ranking if k is None else ranking[:k]
    for i, chunk_id in enumerate(items, start=1):
        if chunk_id in relevant:
            return 1 / i
    return 0.0


def ndcg_at_k(ranking: list[str], relevant: dict[str, int], k: int = 10) -> float:
    """gain = qrels 分數，折扣 log2(名次 + 1)；除以理想排序的 DCG。"""
    gains = [relevant.get(c, 0) for c in ranking[:k]]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    return _dcg(gains) / _dcg(ideal)


def _score_metric(
    ranking: list[str],
    relevant: dict[str, int],
    metric: str,
    judged: Collection[str] | None = None,
) -> float | None:
    if metric == "mrr":
        return reciprocal_rank(ranking, relevant)
    if "@" in metric:
        kind, k_text = metric.split("@", 1)
        if k_text.isdigit() and int(k_text) >= 1:
            k = int(k_text)
            if kind == "recall":
                return recall_at_k(ranking, relevant, k)
            if kind == "recall2":
                return recall2_at_k(ranking, relevant, k)
            if kind == "judged":
                if judged is None:
                    raise ValueError("計算 judged@k 必須傳入 judged（請用 load_judged() 讀取）")
                return judged_at_k(ranking, judged, k)
            if kind == "mrr":
                return reciprocal_rank(ranking, relevant, k)
            if kind == "ndcg":
                return ndcg_at_k(ranking, relevant, k)
    raise ValueError(f"不支援的指標名稱：{metric!r}")


def evaluate(
    run: Run,
    qrels: Qrels,
    *,
    metrics: Sequence[str] = METRICS,
    judged: Mapping[str, Collection[str]] | None = None,
) -> dict[str, dict[str, float]]:
    """回傳 qid → {指標: 值}，涵蓋 qrels 的每一題。

    recall2@k 遇到沒有 2 分條文的題目時，該題不寫入該鍵（不計入平均）。
    """
    scores: dict[str, dict[str, float]] = {}
    for qid, relevant in qrels.items():
        ranking = run.get(qid, [])
        q_judged = None if judged is None else judged.get(qid, ())
        row: dict[str, float] = {}
        for m in metrics:
            val = _score_metric(ranking, relevant, m, q_judged)
            if val is not None:
                row[m] = val
        scores[qid] = row
    return scores


def mean_scores(
    per_query: Mapping[str, Mapping[str, float]],
    *,
    metrics: Sequence[str] = METRICS,
) -> dict[str, float]:
    """各指標對每題取平均；recall2@k 只算有 2 分條文的題目。

    沒有題目時丟 ValueError，不回傳 0 以免誤導；recall2@k 以外的指標缺值時丟 KeyError。
    """
    if not per_query:
        raise ValueError("qrels 沒有任何可評估的題目")
    means: dict[str, float] = {}
    for m in metrics:
        if m.startswith("recall2@"):  # 沒有 2 分條文的題目不計入
            vals = [s[m] for s in per_query.values() if m in s]
        else:  # 其他指標每題都要有，缺了代表上游有 bug
            vals = [s[m] for s in per_query.values()]
        if not vals:
            raise ValueError(f"沒有任何題目包含指標 {m!r}")
        means[m] = sum(vals) / len(vals)
    return means


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="算 Recall@5、MRR、nDCG@10（可選 recall2@k、judged@k）"
    )
    ap.add_argument("--run", required=True, help="TREC run 檔，例如 eval/runs/bm25.trec")
    ap.add_argument("--qrels", default="eval/dev.qrels")
    ap.add_argument("--queries", default="eval/dev.jsonl", help="檢查 qrels 的 qid 用")
    ap.add_argument("--chunks", default="data/chunks.jsonl", help="檢查 qrels 的 chunk_id 用")
    ap.add_argument(
        "--metrics",
        default=",".join(METRICS),
        help="逗號分隔指標，例如 recall@5,recall2@5,recall2@10,judged@5",
    )
    ap.add_argument("--per-query", action="store_true", help="另外列出每題的分數")
    args = ap.parse_args(argv)

    metrics = tuple(m.strip() for m in args.metrics.split(",") if m.strip())
    if not metrics:
        ap.error("--metrics 至少要有一個指標")
    run = load_run(args.run)
    qrels, judged = _read_qrels(args.qrels)
    problems = check_inputs(
        qrels, _load_if_exists(args.queries, load_queries), _chunk_ids(args.chunks)
    )
    if problems:
        print(f"qrels 與 dev set／chunks 對不上，共 {len(problems)} 個問題，未計算指標：")
        for p in problems:
            print(f"  {p}")
        return 1
    try:
        per_query = evaluate(run, qrels, metrics=metrics, judged=judged)
        means = mean_scores(per_query, metrics=metrics)
    except ValueError as exc:
        # 指標名稱打錯，或沒有任何題目算得出該指標（例如 qrels 沒有 2 分條文時的 recall2@k）
        print(f"無法計算指標：{exc}")
        return 1
    missing = sorted(set(qrels) - set(run))

    print(f"run: {args.run}")
    print(f"qrels: {args.qrels}（{len(qrels)} 題）")
    if missing:
        print(f"run 缺少 {len(missing)} 題，以 0 分計：{' '.join(missing)}")
    if args.per_query:
        for qid, s in sorted(per_query.items()):
            print(qid, " ".join(f"{m}={s[m]:.4f}" for m in metrics if m in s))
    for metric, value in means.items():
        print(f"{metric:<9} {value:.4f}")
    return 0


def _load_if_exists(path: str, loader: Callable[[str], T]) -> T | None:
    """檔案不存在時印出提醒並回傳 None（該項不檢查），不要默默跳過。"""
    if not Path(path).exists():
        print(f"未檢查：找不到 {path}")
        return None
    return loader(path)


def _chunk_ids(path: str) -> set[str] | None:
    chunks = _load_if_exists(path, load_chunks)
    return None if chunks is None else {c.chunk_id for c in chunks}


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
