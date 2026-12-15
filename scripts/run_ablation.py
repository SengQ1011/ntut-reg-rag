"""消融實驗：依設定名稱產生 run 檔，給 --qrels 時一併和比較基準 bm25-noexp 比較。

bm25-noexp 是不加問法的版本（#29 的正式版）；現在的正式版 bm25 已含問法
（問法都沒過期時等同 bm25-exp）。重排與向量變體改和 bm25-exp 比較。

用法：
  uv run python scripts/run_ablation.py
  uv run python scripts/run_ablation.py --qrels eval/dev.qrels
  uv run python scripts/run_ablation.py --config bm25-exp --qrels eval/dev.qrels
  uv run --extra rerank python scripts/run_ablation.py --config bm25-exp-rerank \
    --qrels eval/dev.qrels
  uv run --extra rerank python scripts/run_ablation.py --config dense dense-qwen3 dense-harrier \
    --qrels eval/dev.qrels

設定名稱見 regrag.retrieval.presets.ABLATION_NAMES 與 RERANK_VARIANTS（bm25-exp-rerank、
bm25-exp-rerank-rrf，需額外指定且以 bm25-exp 為比較基準）、DENSE_VARIANTS（dense*、
bm25-exp-dense*-rrf，同樣需額外指定、以 bm25-exp 為比較基準；條文向量快取在 --dense-cache-dir）。
正式數字要用 dev-v1 的 qrels
（見 Note/plans/08-retrieval-data.md「消融實驗規則」與 Note/plans/10-rerank.md）。
"""

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from regrag.evaluation import load_queries
from regrag.evaluation.run_eval import (
    Qrels,
    check_inputs,
    evaluate,
    load_qrels,
    load_run,
    mean_scores,
)
from regrag.ingest import coverage_problems, load_chunks, load_expansion_records
from regrag.ingest.expand import PROMPT_VERSION, ExpansionRecord
from regrag.retrieval.dense import DENSE_MODELS, DenseEncoder, make_dense_encoder
from regrag.retrieval.presets import (
    ABLATION_NAMES,
    DEFAULT_EXPANSIONS,
    DENSE_VARIANTS,
    EXPANSION_VARIANTS,
    RERANK_VARIANTS,
    build,
    dense_variant_model,
    resolve_rerank,
)
from regrag.retrieval.rerank import DEFAULT_RERANK_TOP_N, make_cross_encoder_scorer
from regrag.retrieval.runfile import run_queries, trec_lines, write_run
from regrag.schemas import Chunk, DevQuery, RetrievalResult

BASELINE = ABLATION_NAMES[0]
RERANK_BASELINE = "bm25-exp"
# 要載入模型的變體（重排、向量），都和 RERANK_BASELINE 比較
MODEL_VARIANTS = frozenset((*RERANK_VARIANTS, *DENSE_VARIANTS))
DEFAULT_DENSE_CACHE_DIR = Path("index")
RUN_K = 50
ABLATION_METRICS = ("recall@5", "recall@10", "recall@20", "recall@50", "mrr@10", "ndcg@10")
BM25F_CV_GRID = (0.5, 1.0, 2.0)
PerQuery = Mapping[str, Mapping[str, float]]


def check_coverage(
    chunks: Sequence[Chunk],
    expansions: Mapping[str, list[str] | ExpansionRecord],
    *,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    """問法檔要和 chunks 一一對應；缺漏、多出或條文／prompt 版本不符都代表資料過期。"""
    problems = coverage_problems(chunks, expansions, prompt_version=prompt_version)
    if problems:
        raise ValueError("問法檔和 chunks 對不上：" + "；".join(problems))


def compare(base: PerQuery, new: PerQuery, metric: str = "recall@5") -> tuple[list[str], list[str]]:
    """回傳 (進步題號, 退步題號)。"""
    improved = sorted(q for q in base if new[q][metric] > base[q][metric])
    regressed = sorted(q for q in base if new[q][metric] < base[q][metric])
    return improved, regressed


def report(results: Mapping[str, PerQuery]) -> str:
    """各設定的平均指標、zero@5，以及相對 BASELINE 的 Recall@5 進步與退步題號。"""
    cols = [*ABLATION_METRICS, "zero@5"]
    lines = ["config".ljust(16) + " ".join(c.rjust(9) for c in cols)]
    for name, per_query in results.items():
        means = mean_scores(per_query, metrics=ABLATION_METRICS)
        zero5 = sum(1 for s in per_query.values() if s["recall@5"] == 0.0)
        vals = [f"{means[m]:9.4f}" for m in ABLATION_METRICS] + [f"{zero5:9d}"]
        note = "  （樣本內，僅供對照）" if name == "bm25f-exp-full" else ""
        lines.append(name.ljust(16) + " ".join(vals) + note)
    for name, per_query in results.items():
        ref = RERANK_BASELINE if name in MODEL_VARIANTS else BASELINE
        if name == ref or ref not in results:
            continue
        improved, regressed = compare(results[ref], per_query)
        lines.append(f"{name} 相對 {ref}（recall@5）")
        lines.append(f"  進步 {len(improved)}：{' '.join(improved)}")
        lines.append(f"  退步 {len(regressed)}：{' '.join(regressed)}")
    return "\n".join(lines)


def _qid_parity(qid: str) -> int:
    """依 qid 尾端數字奇偶分 fold（例如 dev-001 → 1、dev-002 → 0）。"""
    digits = "".join(ch for ch in qid if ch.isdigit())
    if not digits:
        raise ValueError(f"qid 缺少數字，無法分 fold：{qid}")
    return int(digits) % 2


def select_two_fold(
    cand_scores: Mapping[tuple[float, float], PerQuery],
    qids: Sequence[str],
    *,
    default: tuple[float, float] = (1.0, 1.0),
) -> tuple[
    dict[str, Mapping[str, float]],
    tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
]:
    """對 (title, exp) 候選權重做奇偶 qid 2-fold 選擇。

    依 recall@5、次看 ndcg@10 選最佳組，兩者皆同分時優先選 default（1.0, 1.0）。
    回傳 (2-fold 合併逐題分數, (奇數選, 偶數選, 全量選))。
    """
    candidates = list(cand_scores)

    def _subset_key(c: tuple[float, float], subset: Sequence[str]) -> tuple[float, float, int]:
        means = mean_scores({qid: cand_scores[c][qid] for qid in subset}, metrics=ABLATION_METRICS)
        return (round(means["recall@5"], 12), round(means["ndcg@10"], 12), int(c == default))

    odd_qids = [qid for qid in qids if _qid_parity(qid) == 1]
    even_qids = [qid for qid in qids if _qid_parity(qid) == 0]
    best_odd = max(candidates, key=lambda c: _subset_key(c, odd_qids)) if odd_qids else default
    best_even = max(candidates, key=lambda c: _subset_key(c, even_qids)) if even_qids else default
    best_all = max(candidates, key=lambda c: _subset_key(c, qids))

    cv_per_query: dict[str, Mapping[str, float]] = {}
    for qid in even_qids:
        cv_per_query[qid] = cand_scores[best_odd][qid]
    for qid in odd_qids:
        cv_per_query[qid] = cand_scores[best_even][qid]
    return cv_per_query, (best_odd, best_even, best_all)


def bm25f_two_fold_cv(
    chunks: Sequence[Chunk],
    queries: Sequence[DevQuery],
    qrels: Qrels,
    expansions: str | Path,
    *,
    grid: Sequence[float] = BM25F_CV_GRID,
) -> tuple[
    PerQuery,
    PerQuery,
    tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    list[str],
    list[str],
]:
    """對 bm25f-exp 的 (title, exp) 權重做奇偶 qid 2-fold 交叉驗證。

    回傳 (2-fold 合併逐題分數, 全量最佳逐題分數, (奇數選, 偶數選, 全量選), cv run 行, full run 行)。
    """
    candidates = [(wt, we) for wt in grid for we in grid]
    cand_scores: dict[tuple[float, float], PerQuery] = {}
    cand_results: dict[tuple[float, float], dict[str, RetrievalResult]] = {}
    for wt, we in candidates:
        weights = {"title": wt, "chapter": 1.0, "text": 1.0, "exp": we}
        retriever = build("bm25f-exp", chunks, expansions=expansions, weights=weights)
        run: dict[str, list[str]] = {}
        per_q_results: dict[str, RetrievalResult] = {}
        for q in queries:
            if not q.answerable:
                continue
            res = retriever.search(q.query, RUN_K)
            per_q_results[q.qid] = res
            run[q.qid] = [h.chunk_id for h in res.hits]
        cand_scores[(wt, we)] = evaluate(run, qrels, metrics=ABLATION_METRICS)
        cand_results[(wt, we)] = per_q_results

    cv_per_query, picks = select_two_fold(cand_scores, sorted(qrels))
    best_odd, best_even, best_all = picks
    cv_lines: list[str] = []
    full_lines: list[str] = []
    for q in queries:
        if not q.answerable:
            continue
        chosen = best_even if _qid_parity(q.qid) == 1 else best_odd
        cv_lines.extend(trec_lines(q.qid, cand_results[chosen][q.qid], "bm25f-exp-cv"))
        full_lines.extend(trec_lines(q.qid, cand_results[best_all][q.qid], "bm25f-exp-full"))
    return cv_per_query, cand_scores[best_all], picks, cv_lines, full_lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="產生消融實驗的 run 檔")
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--queries", default="eval/dev.jsonl")
    ap.add_argument("--expansions", default=DEFAULT_EXPANSIONS)
    ap.add_argument("--out-dir", type=Path, default=Path("eval/runs/ablation"))
    ap.add_argument(
        "--config",
        nargs="+",
        default=list(ABLATION_NAMES),
        choices=(*ABLATION_NAMES, *RERANK_VARIANTS, *DENSE_VARIANTS),
    )
    ap.add_argument(
        "--qrels",
        help="給了就算指標並和比較基準比較"
        f"（重排、向量變體用 {RERANK_BASELINE}，其他用 {BASELINE}；會一併跑基準）",
    )
    ap.add_argument(
        "--bm25f-cv", action="store_true", help="搭配 --qrels 加跑 bm25f-exp 2-fold 權重選擇"
    )
    ap.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="模型執行裝置。重排：auto 需要 CUDA，要用 CPU 重排請指定 cpu；"
        "向量：auto 沒有 CUDA 時用 CPU",
    )
    ap.add_argument(
        "--dense-cache-dir",
        type=Path,
        default=DEFAULT_DENSE_CACHE_DIR,
        help="條文向量快取資料夾，每個模型一個檔（僅 DENSE_VARIANTS 使用；條文或模型變了會重編）",
    )
    ap.add_argument(
        "--rerank-top-n",
        type=int,
        default=DEFAULT_RERANK_TOP_N,
        help="重排取底層前 N 筆候選（僅 RERANK_VARIANTS 使用）",
    )
    args = ap.parse_args(argv)
    if args.bm25f_cv and not args.qrels:
        ap.error("--bm25f-cv 需要搭配 --qrels")
    # 退回不重排會讓 run 檔的名稱和內容不符，所以直接報錯
    if any(resolve_rerank(name, args.device) != name for name in args.config):
        ap.error("沒有可用的 CUDA（或未安裝 rerank extra）；要用 CPU 重排請加 --device cpu")

    chunks = load_chunks(args.chunks)
    queries = load_queries(args.queries)
    qrels = load_qrels(args.qrels) if args.qrels else None
    if qrels is not None:
        problems = check_inputs(qrels, queries, {c.chunk_id for c in chunks})
        if problems:
            raise SystemExit("qrels 與 dev set／chunks 對不上：\n" + "\n".join(problems))

    prefixes: list[str] = []
    if qrels is not None:
        has_model = any(name in MODEL_VARIANTS for name in args.config)
        has_other = any(name not in MODEL_VARIANTS for name in args.config)
        if has_other or args.bm25f_cv:
            prefixes.append(BASELINE)
        if has_model:
            prefixes.append(RERANK_BASELINE)
    names = list(dict.fromkeys([*prefixes, *args.config]))
    if args.bm25f_cv or any(name in EXPANSION_VARIANTS for name in names):
        check_coverage(chunks, load_expansion_records(args.expansions))

    shared_scorer = (
        make_cross_encoder_scorer(device=args.device)
        if any(name in RERANK_VARIANTS for name in names)
        else None
    )
    # 同一個模型的設定共用一次載入
    encoders: dict[str, DenseEncoder] = {}
    results: dict[str, PerQuery] = {}
    for name in names:
        if name in RERANK_VARIANTS:
            retriever = build(
                name,
                chunks,
                expansions=args.expansions,
                scorer=shared_scorer,
                rerank_top_n=args.rerank_top_n,
            )
        elif name in DENSE_VARIANTS:
            model = dense_variant_model(name)
            if model not in encoders:
                encoders[model] = make_dense_encoder(DENSE_MODELS[model], device=args.device)
            retriever = build(
                name,
                chunks,
                expansions=args.expansions,
                encoder=encoders[model],
                dense_cache_dir=args.dense_cache_dir,
            )
        else:
            retriever = build(name, chunks, expansions=args.expansions)
        lines = run_queries(retriever, queries, name, RUN_K)
        path = write_run(lines, args.out_dir / f"{name}.trec")
        print(f"{name}: {len(lines)} 行 → {path}")
        if qrels is not None:
            results[name] = evaluate(load_run(path), qrels, metrics=ABLATION_METRICS)
    if qrels is not None and args.bm25f_cv:
        _, _, (b_odd, b_even, b_all), cv_lines, full_lines = bm25f_two_fold_cv(
            chunks, queries, qrels, args.expansions
        )
        cv_path = write_run(cv_lines, args.out_dir / "bm25f-exp-cv.trec")
        full_path = write_run(full_lines, args.out_dir / "bm25f-exp-full.trec")
        print(f"bm25f-exp-cv: {len(cv_lines)} 行 → {cv_path}")
        print(f"bm25f-exp-full: {len(full_lines)} 行 → {full_path}")
        print(f"bm25f-cv picks: odd->{b_odd} even->{b_even} full->{b_all}")
        results["bm25f-exp-cv"] = evaluate(load_run(cv_path), qrels, metrics=ABLATION_METRICS)
        results["bm25f-exp-full"] = evaluate(load_run(full_path), qrels, metrics=ABLATION_METRICS)
    if results:
        print(report(results))


if __name__ == "__main__":
    main()
