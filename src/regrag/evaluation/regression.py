"""檢索回歸檢查：run 檔的 Recall@5 比 eval/baseline.json 掉超過 0.02 就失敗（CI 用）。

用法：
    uv run python scripts/run_retrieval.py --preset bm25
    uv run python -m regrag.evaluation.regression --run eval/runs/bm25.trec
    # 確定要換基準時加 --update（時機見 eval/guidelines.md），PR 說明列出印出的新舊數字
    uv run python -m regrag.evaluation.regression --run eval/runs/bm25.trec --update

基準檔記錄 dev set 的指紋（解析後的 qrels 與題目文字）：任一項改過，舊基準就不能拿來比，
會要求先 --update。指紋不受換行（CRLF／LF）、BOM、行的順序影響。
"""

import argparse
import hashlib
import json
from pathlib import Path

from regrag.evaluation.queries import load_queries
from regrag.evaluation.run_eval import (
    METRICS,
    Qrels,
    _chunk_ids,
    check_inputs,
    evaluate,
    load_qrels,
    load_run,
    mean_scores,
)
from regrag.schemas import DevQuery

TOLERANCE = 0.02


def dev_fingerprint(qrels: Qrels, queries: list[DevQuery]) -> str:
    """對解析後的標註與題目文字算 sha256。改分數、增刪標註、改題目都會變。"""
    data = {"qrels": qrels, "queries": {q.qid: q.query for q in queries}}
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def save_baseline(path: str | Path, scores: dict[str, float], fingerprint: str) -> None:
    data = {"fingerprint": fingerprint, **{m: round(scores[m], 6) for m in METRICS}}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_baseline(path: str | Path) -> tuple[dict[str, float], str]:
    """回傳（各指標分數, dev set 指紋）。缺欄位丟 ValueError。"""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    missing = [k for k in ("fingerprint", *METRICS) if k not in data]
    if missing:
        raise ValueError(f"{path} 缺少欄位：{', '.join(missing)}")
    return {m: float(data[m]) for m in METRICS}, data["fingerprint"]


def find_regression(
    current: dict[str, float],
    baseline: dict[str, float],
    metric: str = "recall@5",
    tolerance: float = TOLERANCE,
) -> str | None:
    """掉幅超過 tolerance 回傳說明，否則 None。

    剛好掉 tolerance 不算；差值四捨五入到 6 位，避免浮點誤差誤判。
    """
    drop = _diff(baseline, current, metric)
    if drop > tolerance:
        return (
            f"{metric} 從 {baseline[metric]:.4f} 掉到 {current[metric]:.4f}"
            f"（-{drop:.4f}），超過容許的 {tolerance}"
        )
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="檢索回歸檢查")
    ap.add_argument("--run", required=True, help="TREC run 檔，例如 eval/runs/bm25.trec")
    ap.add_argument("--baseline", default="eval/baseline.json")
    ap.add_argument("--qrels", default="eval/dev.qrels")
    ap.add_argument("--queries", default="eval/dev.jsonl", help="必要：題目文字算進指紋")
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--metric", default="recall@5", choices=METRICS)
    ap.add_argument("--tolerance", type=float, default=TOLERANCE)
    ap.add_argument("--update", action="store_true", help="用這次的分數覆寫基準")
    args = ap.parse_args(argv)

    if not Path(args.queries).exists():
        print(f"找不到 {args.queries}：題目文字要算進指紋，不能省略")
        return 1
    qrels, queries = load_qrels(args.qrels), load_queries(args.queries)
    problems = check_inputs(qrels, queries, _chunk_ids(args.chunks))
    if problems:
        print(f"qrels 與 dev set／chunks 對不上，共 {len(problems)} 個問題：")
        for p in problems:
            print(f"  {p}")
        return 1
    run = load_run(args.run)
    missing = sorted(set(qrels) - set(run))
    if missing:
        # 題目可能真的檢索不到任何結果，所以只提醒不擋；但截斷的 run 會讓基準被默默調低
        print(f"注意：run 缺少 {len(missing)} 題，以 0 分計：{' '.join(missing)}")
    current = mean_scores(evaluate(run, qrels))
    fingerprint = dev_fingerprint(qrels, queries)
    old = _load_old_baseline(args.baseline)

    if args.update:
        save_baseline(args.baseline, current, fingerprint)
        print(f"已更新 {args.baseline}（PR 說明請列出這張表）：")
        _print_table(None if old is None else old[0], current, "old", "new")
        return 0
    if old is None:
        print(f"找不到基準 {args.baseline}，請先用 --update 建立")
        return 1
    baseline, baseline_fp = old
    if baseline_fp != fingerprint:
        print(
            f"{args.qrels} 或 {args.queries} 的內容和建立基準時不同，舊基準不能比；"
            "請重跑並加 --update，PR 說明新舊數字"
        )
        return 1

    _print_table(baseline, current)
    problem = find_regression(current, baseline, args.metric, args.tolerance)
    if problem:
        print(f"回歸：{problem}")
        return 1
    if _diff(current, baseline, args.metric) > args.tolerance:
        print(f"{args.metric} 比基準高出 {args.tolerance} 以上，可以考慮用 --update 更新基準")
    return 0


def _diff(a: dict[str, float], b: dict[str, float], metric: str) -> float:
    """a − b，四捨五入到 6 位。"""
    return round(a[metric] - b[metric], 6)


def _load_old_baseline(path: str) -> tuple[dict[str, float], str] | None:
    return load_baseline(path) if Path(path).exists() else None


def _print_table(
    left: dict[str, float] | None,
    right: dict[str, float],
    left_name: str = "baseline",
    right_name: str = "current",
) -> None:
    print(f"{'metric':<9} {left_name:>8} {right_name:>8}")
    for m in METRICS:
        old = "-" if left is None else f"{left[m]:.4f}"
        print(f"{m:<9} {old:>8} {right[m]:>8.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
