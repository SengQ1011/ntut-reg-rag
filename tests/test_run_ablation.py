"""scripts/run_ablation.py。只用 tests/fixtures 的假資料，輸出寫到 tmp_path。"""

import importlib.util
from pathlib import Path

import pytest

from regrag.evaluation import load_queries
from regrag.evaluation.run_eval import load_run
from regrag.ingest.expand import chunk_text_hash
from regrag.retrieval import presets

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"

_spec = importlib.util.spec_from_file_location("run_ablation", ROOT / "scripts" / "run_ablation.py")
assert _spec is not None and _spec.loader is not None
run_ablation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_ablation)


def _args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--chunks", str(FIX / "chunks.jsonl"),
        "--queries", str(FIX / "dev.jsonl"),
        "--expansions", str(FIX / "expansions.jsonl"),
        "--out-dir", str(tmp_path),
        *extra,
    ]  # fmt: skip


def test_uses_evaluation_load_queries():
    assert run_ablation.load_queries is load_queries


def test_main_writes_runs_that_evaluation_can_read(tmp_path):
    """寫出的 run 檔讀得回來，而且內容是同一組排名。"""
    run_ablation.main(_args(tmp_path))
    for name in presets.ABLATION_NAMES:
        run = load_run(tmp_path / f"{name}.trec")
        assert "dev-001" in run
        assert "dev-002" not in run  # 無解題不輸出
    chunks = run_ablation.load_chunks(FIX / "chunks.jsonl")
    retriever = presets.build("bm25-exp", chunks, expansions=FIX / "expansions.jsonl")
    expected = [h.chunk_id for h in retriever.search("被當一半會怎樣？", k=10).hits]
    assert load_run(tmp_path / "bm25-exp.trec")["dev-001"] == expected


def test_main_can_pick_configs(tmp_path):
    run_ablation.main(_args(tmp_path, "--config", "bm25-title"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bm25-title.trec"]


def test_check_coverage_rejects_missing_and_unknown_ids():
    chunks = run_ablation.load_chunks(FIX / "chunks.jsonl")
    ids = [c.chunk_id for c in chunks]
    run_ablation.check_coverage(chunks, {i: ["問"] for i in ids})
    with pytest.raises(ValueError, match="缺少問法 1 條"):
        run_ablation.check_coverage(chunks, {ids[0]: ["問"]})
    with pytest.raises(ValueError, match="不在 chunks 的問法 1 條"):
        run_ablation.check_coverage(chunks, {i: ["問"] for i in [*ids, "fake-none#art9"]})

    fresh = {
        c.chunk_id: run_ablation.ExpansionRecord(
            queries=["問"],
            text_hash=chunk_text_hash(c),
            prompt_version=run_ablation.PROMPT_VERSION,
        )
        for c in chunks
    }
    run_ablation.check_coverage(chunks, fresh)
    stale_hash = dict(fresh)
    stale_hash[ids[0]] = run_ablation.ExpansionRecord(
        queries=["問"], text_hash="bad", prompt_version=run_ablation.PROMPT_VERSION
    )
    with pytest.raises(ValueError, match="條文內容已變更 1 條"):
        run_ablation.check_coverage(chunks, stale_hash)
    stale_pv = dict(fresh)
    stale_pv[ids[0]] = run_ablation.ExpansionRecord(
        queries=["問"], text_hash=chunk_text_hash(chunks[0]), prompt_version="v0"
    )
    with pytest.raises(ValueError, match="prompt 版本不符 1 條"):
        run_ablation.check_coverage(chunks, stale_pv)


def test_compare_lists_improved_and_regressed():
    base = {
        "dev-001": {"recall@5": 0.5},
        "dev-002": {"recall@5": 1.0},
        "dev-003": {"recall@5": 0.0},
    }
    new = {"dev-001": {"recall@5": 1.0}, "dev-002": {"recall@5": 0.5}, "dev-003": {"recall@5": 0.0}}
    assert run_ablation.compare(base, new) == (["dev-001"], ["dev-002"])


def test_report_with_qrels(tmp_path, capsys):
    assert run_ablation.RUN_K == 50
    run_ablation.main(_args(tmp_path, "--qrels", str(FIX / "dev.qrels")))
    out = capsys.readouterr().out
    for col in ("recall@5", "recall@10", "recall@20", "recall@50", "mrr@10", "ndcg@10", "zero@5"):
        assert col in out
    assert "bm25-exp-title" in out
    assert "進步" in out and "退步" in out


def test_report_always_runs_baseline_for_comparison(tmp_path, capsys):
    run_ablation.main(_args(tmp_path, "--config", "bm25-title", "--qrels", str(FIX / "dev.qrels")))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bm25-noexp.trec", "bm25-title.trec"]


def test_report_rejects_mismatched_qrels(tmp_path):
    bad = tmp_path / "bad.qrels"
    bad.write_text("dev-001 0 fake-none#art9 2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="對不上"):
        run_ablation.main(_args(tmp_path / "out", "--qrels", str(bad)))


def test_bm25f_cv_flag_outputs_cv_and_full_rows(tmp_path, capsys):
    run_ablation.main(
        _args(tmp_path, "--config", "bm25f-exp", "--qrels", str(FIX / "dev.qrels"), "--bm25f-cv")
    )
    out = capsys.readouterr().out
    assert "bm25f-cv picks:" in out
    assert "bm25f-exp-cv" in out
    assert "bm25f-exp-full" in out
    assert "樣本內，僅供對照" in out
    assert "dev-001" in load_run(tmp_path / "bm25f-exp-cv.trec")
    assert "dev-001" in load_run(tmp_path / "bm25f-exp-full.trec")


def test_select_two_fold_uses_opposite_fold_and_prefers_default_on_tie():
    def _row(r5: float, ndcg: float) -> dict[str, float]:
        return {
            "recall@5": r5,
            "recall@10": r5,
            "recall@20": r5,
            "recall@50": r5,
            "mrr@10": r5,
            "ndcg@10": ndcg,
        }

    # 奇數題由 (2.0, 2.0) 獲勝；偶數題由 (0.5, 2.0) 獲勝
    cand_scores = {
        (0.5, 0.5): {"dev-001": _row(0.0, 0.0), "dev-002": _row(0.0, 0.0)},
        (1.0, 1.0): {"dev-001": _row(0.5, 0.5), "dev-002": _row(0.5, 0.5)},
        (2.0, 2.0): {"dev-001": _row(1.0, 1.0), "dev-002": _row(0.1, 0.1)},
        (0.5, 2.0): {"dev-001": _row(0.2, 0.2), "dev-002": _row(1.0, 1.0)},
    }
    cv_pq, (b_odd, b_even, _) = run_ablation.select_two_fold(cand_scores, ["dev-001", "dev-002"])
    assert b_odd == (2.0, 2.0)
    assert b_even == (0.5, 2.0)
    # 偶數題用 odd 選出的 (2.0, 2.0) 分數；奇數題用 even 選出的 (0.5, 2.0) 分數
    assert cv_pq["dev-002"]["recall@5"] == 0.1
    assert cv_pq["dev-001"]["recall@5"] == 0.2

    # 同分時優先選 (1.0, 1.0)，不選網格第一組 (0.5, 0.5)
    tied = {
        (0.5, 0.5): {"dev-001": _row(0.5, 0.5), "dev-002": _row(0.5, 0.5)},
        (1.0, 1.0): {"dev-001": _row(0.5, 0.5), "dev-002": _row(0.5, 0.5)},
    }
    _, (t_odd, t_even, t_all) = run_ablation.select_two_fold(tied, ["dev-001", "dev-002"])
    assert (t_odd, t_even, t_all) == ((1.0, 1.0), (1.0, 1.0), (1.0, 1.0))


def test_report_compares_rerank_against_bm25_exp():
    def _row(r5: float) -> dict[str, float]:
        return {
            "recall@5": r5,
            "recall@10": r5,
            "recall@20": r5,
            "recall@50": r5,
            "mrr@10": r5,
            "ndcg@10": r5,
        }

    results = {
        "bm25": {"dev-001": _row(0.0)},
        "bm25-exp": {"dev-001": _row(1.0)},
        "bm25-exp-rerank": {"dev-001": _row(0.5)},
    }
    text = run_ablation.report(results)
    assert "bm25-exp-rerank 相對 bm25-exp（recall@5）" in text
    assert "退步 1：dev-001" in text


def test_rerank_config_without_cuda_refuses_to_write_mislabeled_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(presets, "cuda_available", lambda: False)
    with pytest.raises(SystemExit):
        run_ablation.main(_args(tmp_path, "--config", "bm25-exp-rerank-rrf"))
    assert "--device cpu" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_rerank_config_with_explicit_cpu_still_reranks(tmp_path, monkeypatch):
    devices: list[str] = []

    def fake_scorer(*, device: str):
        devices.append(device)
        return lambda query, docs: [0.0] * len(docs)

    monkeypatch.setattr(presets, "cuda_available", lambda: False)
    monkeypatch.setattr(run_ablation, "make_cross_encoder_scorer", fake_scorer)
    run_ablation.main(_args(tmp_path, "--config", "bm25-exp-rerank-rrf", "--device", "cpu"))
    assert devices == ["cpu"]
    assert [p.name for p in tmp_path.iterdir()] == ["bm25-exp-rerank-rrf.trec"]


def test_report_compares_dense_variants_against_bm25_exp():
    row = dict.fromkeys(run_ablation.ABLATION_METRICS, 1.0)
    worse = dict.fromkeys(run_ablation.ABLATION_METRICS, 0.0)
    results = {
        "bm25-noexp": {"dev-001": worse},
        "bm25-exp": {"dev-001": row},
        "dense": {"dev-001": worse},
        "bm25-exp-dense-rrf": {"dev-001": row},
    }
    text = run_ablation.report(results)
    assert "dense 相對 bm25-exp（recall@5）" in text
    assert "bm25-exp-dense-rrf 相對 bm25-exp（recall@5）" in text


def test_dense_configs_share_one_encoder_and_write_runs(tmp_path, monkeypatch):
    devices: list[str] = []

    def fake_encoder_factory(spec, *, device: str):
        devices.append(f"{spec.key}:{device}")
        return lambda texts: [[float(t.count("成績")), float(t.count("選"))] for t in texts]

    monkeypatch.setattr(run_ablation, "make_dense_encoder", fake_encoder_factory)
    cache = tmp_path / "cache"
    out = tmp_path / "runs"
    run_ablation.main(
        [
            *_args(out, "--config", "dense", "bm25-exp-dense-rrf", "dense-qwen3"),
            "--qrels",
            str(FIX / "dev.qrels"),
            "--dense-cache-dir",
            str(cache),
        ]  # fmt: skip
    )
    # 同一個模型的設定共用一次載入，不同模型各載一次
    assert devices == ["bge-m3:auto", "qwen3:auto"]
    assert sorted(p.name for p in cache.iterdir()) == ["dense-bge-m3.npz", "dense-qwen3.npz"]
    names = sorted(p.name for p in out.iterdir())
    assert names == [
        "bm25-exp-dense-rrf.trec",
        "bm25-exp.trec",
        "dense-qwen3.trec",
        "dense.trec",
    ]
    assert "dev-001" in load_run(out / "dense.trec")
