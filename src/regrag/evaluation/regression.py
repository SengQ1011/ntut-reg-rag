"""檢索回歸檢查：run 檔的 Recall@5 比 eval/baseline.json 掉超過 0.02 就失敗（CI 用）。

用法：
    uv run python scripts/run_retrieval.py --preset bm25
    uv run python -m regrag.evaluation.regression --run eval/runs/bm25.trec
    # 確定要換基準（例如檢索改進、qrels 修正）時加 --update，並在 PR 說明新舊數字
    uv run python -m regrag.evaluation.regression --run eval/runs/bm25.trec --update

基準檔記錄 qrels 的 sha256：qrels 改過之後，舊基準就不能拿來比，會要求先 --update。
"""

import argparse
import hashlib
import json
from pathlib import Path

from regrag.evaluation.run_eval import (
    METRICS,
    _chunk_ids,
    _load_if_exists,
    check_inputs,
    evaluate,
    load_qrels,
    load_queries,
    load_run,
    mean_scores,
)

TOLERANCE = 0.02


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_baseline(path: str | Path, scores: dict[str, float], qrels_sha256: str) -> None:
    data = {"qrels_sha256": qrels_sha256, **{m: round(scores[m], 6) for m in METRICS}}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_baseline(path: str | Path) -> tuple[dict[str, float], str]:
    """回傳（各指標分數, qrels 的 sha256）。缺欄位丟 ValueError。"""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    missing = [k for k in ("qrels_sha256", *METRICS) if k not in data]
    if missing:
        raise ValueError(f"{path} 缺少欄位：{', '.join(missing)}")
    return {m: float(data[m]) for m in METRICS}, data["qrels_sha256"]


def find_regression(
    current: dict[str, float],
    baseline: dict[str, float],
    metric: str = "recall@5",
    tolerance: float = TOLERANCE,
) -> str | None:
    """掉幅超過 tolerance 回傳說明，否則 None。

    剛好掉 tolerance 不算；差值四捨五入到 6 位，避免浮點誤差誤判。
    """
    drop = round(baseline[metric] - current[metric], 6)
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
    ap.add_argument("--queries", default="eval/dev.jsonl")
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--metric", default="recall@5", choices=METRICS)
    ap.add_argument("--tolerance", type=float, default=TOLERANCE)
    ap.add_argument("--update", action="store_true", help="用這次的分數覆寫基準")
    args = ap.parse_args(argv)

    qrels = load_qrels(args.qrels)
    problems = check_inputs(
        qrels, _load_if_exists(args.queries, load_queries), _chunk_ids(args.chunks)
    )
    if problems:
        print(f"qrels 與 dev set／chunks 對不上，共 {len(problems)} 個問題：")
        for p in problems:
            print(f"  {p}")
        return 1
    current = mean_scores(evaluate(load_run(args.run), qrels))
    qrels_sha = file_sha256(args.qrels)

    if args.update:
        save_baseline(args.baseline, current, qrels_sha)
        print(f"已更新 {args.baseline}：" + " ".join(f"{m}={current[m]:.4f}" for m in METRICS))
        return 0
    if not Path(args.baseline).exists():
        print(f"找不到基準 {args.baseline}，請先用 --update 建立")
        return 1
    baseline, baseline_sha = load_baseline(args.baseline)
    if baseline_sha != qrels_sha:
        print(f"{args.qrels} 和建立基準時不同，舊基準不能比；請重跑並加 --update，PR 說明新舊數字")
        return 1

    print(f"{'metric':<9} {'baseline':>8} {'current':>8}")
    for m in METRICS:
        print(f"{m:<9} {baseline[m]:>8.4f} {current[m]:>8.4f}")
    problem = find_regression(current, baseline, args.metric, args.tolerance)
    if problem:
        print(f"回歸：{problem}")
        return 1
    if current[args.metric] - baseline[args.metric] > args.tolerance:
        print(f"{args.metric} 比基準高出 {args.tolerance} 以上，可以考慮用 --update 更新基準")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
