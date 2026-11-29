"""③ 硬體實測：量 kickoff 門檻表，結果寫進 docs/hardware-<模型>.md。

用法（Ollama 要先啟動、模型要先 pull；筆電插電、電源模式設最佳效能）：
    uv run python scripts/bench_llm.py                    # 預設模型，寫到 docs/hardware-qwen3-4b.md
    uv run python scripts/bench_llm.py --model qwen3:8b   # 寫到 docs/hardware-qwen3-8b.md
"""

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

from regrag.ingest import load_chunks
from regrag.llm import bench
from regrag.llm.backends import DEFAULT_OLLAMA_MODEL
from regrag.llm.bench_report import render_markdown
from regrag.llm.gpu_monitor import GpuSampler, query_gpu_name
from regrag.llm.ollama import DEFAULT_HOST, NUM_CTX, OllamaClient

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_CHUNKS = ROOT / "tests" / "fixtures" / "chunks.jsonl"


def default_out(model: str) -> Path:
    """每個模型一份報告，重跑不會蓋掉別的模型：qwen3:8b → docs/hardware-qwen3-8b.md。"""
    return ROOT / "docs" / f"hardware-{re.sub(r'[^A-Za-z0-9.]+', '-', model)}.md"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ollama 硬體實測")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--runs", type=int, default=20, help="連續問幾題（不含 2 次校正暖機）")
    parser.add_argument("--out", type=Path, help="預設 docs/hardware-<模型>.md")
    args = parser.parse_args(argv)
    return argparse.Namespace(**{**vars(args), "out": args.out or default_out(args.model)})


def print_run(run: bench.BenchRun) -> None:
    r = run.result
    print(
        f"  [{run.index:>2}] prompt {r.prompt_tokens} tok / {r.prompt_eval_s:.2f}s，"
        f"輸出 {r.output_tokens} tok @ {r.tokens_per_s:.1f} tok/s，"
        f"{'可解析' if run.parsed else '解析失敗'}"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    client = OllamaClient(model=args.model, host=args.host)
    chunks = load_chunks(FIXTURE_CHUNKS)
    started_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    print(f"Ollama {client.server_version()}，模型 {args.model}。校正 prompt 長度並暖機…")
    copies = bench.calibrate(client, chunks)
    print(f"假條文重複 {copies} 份。連續問 {args.runs} 題：")
    with GpuSampler() as sampler:
        runs = bench.run_bench(client, chunks, copies, args.runs, on_run=print_run)
        gpu_fraction = bench.gpu_fraction_of(client.loaded_models(), args.model)

    checks = bench.evaluate(runs, sampler.samples, gpu_fraction)
    meta = bench.BenchMeta(
        model=args.model,
        ollama_version=client.server_version(),
        gpu=query_gpu_name(),
        copies=copies,
        num_ctx=NUM_CTX,
        started_at=started_at,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(meta, checks, runs, sampler.samples), encoding="utf-8")

    print()
    for c in checks:
        label = {True: "通過", False: "未通過", None: "量不到"}[c.passed]
        print(f"  {label:<4} {c.item}：{c.measured}（門檻 {c.threshold}）")
    print(f"報告寫到 {args.out}")
    return 1 if any(c.passed is False for c in checks) else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Windows 主控台預設 cp1252
    sys.exit(main())
