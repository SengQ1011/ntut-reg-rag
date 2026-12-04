"""消融實驗：依設定名稱產生 run 檔，給 --qrels 時一併和 bm25 比較。

用法：
  uv run python scripts/run_ablation.py
  uv run python scripts/run_ablation.py --qrels eval/dev.qrels
  uv run python scripts/run_ablation.py --config bm25-exp --qrels eval/dev.qrels

設定名稱見 regrag.retrieval.presets.ABLATION_NAMES。正式數字要用 dev-v1 的 qrels
（見 Note/plans/08-retrieval-data.md「消融實驗規則」）。
"""

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from regrag.evaluation.run_eval import (
    METRICS,
    check_inputs,
    evaluate,
    load_qrels,
    load_queries,
    load_run,
    mean_scores,
)
from regrag.ingest import load_chunks, load_expansions
from regrag.retrieval.presets import ABLATION_NAMES, DEFAULT_EXPANSIONS, build
from regrag.retrieval.runfile import run_queries, write_run
from regrag.schemas import Chunk

BASELINE = ABLATION_NAMES[0]
RUN_K = 10
PerQuery = Mapping[str, Mapping[str, float]]


def check_coverage(chunks: Sequence[Chunk], expansions: Mapping[str, list[str]]) -> None:
    """問法檔要和 chunks 一一對應；缺漏或多出代表兩個檔版本不同，實驗數字會失真。"""
    ids = {c.chunk_id for c in chunks}
    problems: list[str] = []
    if missing := sorted(ids - expansions.keys()):
        problems.append(f"缺少問法 {len(missing)} 條（例如 {missing[0]}）")
    if unknown := sorted(expansions.keys() - ids):
        problems.append(f"不在 chunks 的問法 {len(unknown)} 條（例如 {unknown[0]}）")
    if problems:
        raise ValueError("問法檔和 chunks 對不上：" + "；".join(problems))


def compare(base: PerQuery, new: PerQuery, metric: str = "recall@5") -> tuple[list[str], list[str]]:
    """回傳 (進步題號, 退步題號)。"""
    improved = sorted(q for q in base if new[q][metric] > base[q][metric])
    regressed = sorted(q for q in base if new[q][metric] < base[q][metric])
    return improved, regressed


def report(results: Mapping[str, PerQuery]) -> str:
    """各設定的平均指標，以及相對 BASELINE 的 Recall@5 進步與退步題號。"""
    lines = ["config".ljust(16) + " ".join(m.rjust(9) for m in METRICS)]
    for name, per_query in results.items():
        means = mean_scores(dict(per_query))
        lines.append(name.ljust(16) + " ".join(f"{means[m]:9.4f}" for m in METRICS))
    for name, per_query in results.items():
        if name == BASELINE:
            continue
        improved, regressed = compare(results[BASELINE], per_query)
        lines.append(f"{name} 相對 {BASELINE}（recall@5）")
        lines.append(f"  進步 {len(improved)}：{' '.join(improved)}")
        lines.append(f"  退步 {len(regressed)}：{' '.join(regressed)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="產生消融實驗的 run 檔")
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--queries", default="eval/dev.jsonl")
    ap.add_argument("--expansions", default=DEFAULT_EXPANSIONS)
    ap.add_argument("--out-dir", type=Path, default=Path("eval/runs/ablation"))
    ap.add_argument("--config", nargs="+", default=list(ABLATION_NAMES), choices=ABLATION_NAMES)
    ap.add_argument("--qrels", help="給了就算指標並和 bm25 比較（會一併跑 bm25）")
    args = ap.parse_args(argv)

    chunks = load_chunks(args.chunks)
    queries = load_queries(args.queries)
    qrels = load_qrels(args.qrels) if args.qrels else None
    if qrels is not None:
        problems = check_inputs(qrels, queries, {c.chunk_id for c in chunks})
        if problems:
            raise SystemExit("qrels 與 dev set／chunks 對不上：\n" + "\n".join(problems))

    names = list(dict.fromkeys([BASELINE, *args.config] if qrels is not None else args.config))
    if any("-exp" in name for name in names):
        check_coverage(chunks, load_expansions(args.expansions))

    results: dict[str, PerQuery] = {}
    for name in names:
        retriever = build(name, chunks, expansions=args.expansions)
        lines = run_queries(retriever, queries, name, RUN_K)
        path = write_run(lines, args.out_dir / f"{name}.trec")
        print(f"{name}: {len(lines)} 行 → {path}")
        if qrels is not None:
            results[name] = evaluate(load_run(path), qrels)
    if results:
        print(report(results))


if __name__ == "__main__":
    main()
