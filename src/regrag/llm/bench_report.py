"""把硬體實測結果寫成 Markdown（docs/hardware-<模型>.md）。"""

from collections.abc import Sequence
from statistics import mean

from regrag.llm.bench import BenchMeta, BenchRun, Check
from regrag.llm.gpu_monitor import GpuSample

_PASS_LABEL = {True: "✅ 通過", False: "❌ 未通過", None: "⚠️ 量不到"}


def render_markdown(
    meta: BenchMeta,
    checks: Sequence[Check],
    runs: Sequence[BenchRun],
    samples: Sequence[GpuSample],
) -> str:
    sections = [
        _header(meta),
        "## 結論\n\n" + _verdict(meta.model, checks),
        "## 測試條件\n\n" + _conditions(meta, runs, samples),
        "## 門檻對照\n\n" + _checks_table(checks),
        "## 每題紀錄\n\n" + _runs_table(runs),
        "## 備註\n\n" + _notes(meta),
    ]
    return "\n\n".join(sections) + "\n"


def _header(meta: BenchMeta) -> str:
    return (
        f"# 硬體實測：{meta.model}\n\n"
        "由 `scripts/bench_llm.py` 產生，不要手改。重跑："
        f"`uv run python scripts/bench_llm.py --model {meta.model} --chunks {meta.chunks_path}`。"
        "門檻出自 [kickoff.md](kickoff.md)「③ 硬體實測門檻」。"
    )


def _verdict(model: str, checks: Sequence[Check]) -> str:
    failed = [c.item for c in checks if c.passed is False]
    unknown = [c.item for c in checks if c.passed is None]
    if failed:
        fallback = (
            "把 MVP 的生成切到 Gemini"
            if "4b" in model.lower()
            else "照 kickoff 先改 qwen3:4b 重測，再不行把 MVP 的生成切到 Gemini"
        )
        return f"❌ 未通過：{'、'.join(failed)}。下一步：{fallback}。"
    if unknown:
        return f"⚠️ 量不到：{'、'.join(unknown)}。其餘項目都通過，補量之後再下結論。"
    return "✅ 門檻全部通過。"


def _conditions(meta: BenchMeta, runs: Sequence[BenchRun], samples: Sequence[GpuSample]) -> str:
    prompt_tokens = mean(r.result.prompt_tokens for r in runs)
    lines = [
        f"- 時間：{meta.started_at}",
        f"- GPU：{meta.gpu or '讀不到 nvidia-smi'}",
        f"- Ollama {meta.ollama_version}，模型 `{meta.model}`，"
        f"thinking 關閉，num_ctx {meta.num_ctx}",
        f"- Prompt：`{meta.chunks_path}` 的{'假' if meta.fake_chunks else ''}條文"
        f"重複 {meta.calibration.copies} 份，平均 {prompt_tokens:.0f} token；"
        "每題條號不同，避開 Ollama 的 prompt 快取",
        f"- 連續 {len(runs)} 題（不含校正用的 {meta.calibration.steps} 次暖機），"
        f"GPU 每秒取樣，共 {len(samples)} 筆",
        "- 電源：門檻要求插電並設為最佳效能，腳本無法自動確認",
    ]
    return "\n".join(lines)


def _checks_table(checks: Sequence[Check]) -> str:
    rows = [
        f"| {c.item} | {c.method} | {c.measured} | {c.threshold} | {_PASS_LABEL[c.passed]} |"
        for c in checks
    ]
    return "\n".join(["| 項目 | 怎麼量 | 實測 | 門檻 | 結果 |", "|---|---|---|---|---|", *rows])


def _runs_table(runs: Sequence[BenchRun]) -> str:
    header = (
        "| # | 問題 | prompt token | 首字延遲 (s) | 輸出 token | token/s | 總時間 (s) | 可解析 |"
    )
    rows = [
        f"| {r.index} | {r.question} | {r.result.prompt_tokens} | {r.result.prompt_eval_s:.2f} "
        f"| {r.result.output_tokens} | {r.result.tokens_per_s:.1f} | {r.wall_s:.2f} "
        f"| {'✅' if r.parsed else '❌'} |"
        for r in runs
    ]
    return "\n".join([header, "|---|---|---|---|---|---|---|---|", *rows])


def _notes(meta: BenchMeta) -> str:
    fake_note = (
        ["- 「輸出格式」用的是重複的假條文，等 ① 的真條文進來要重跑這一項。"]
        if meta.fake_chunks
        else []
    )
    return "\n".join(
        [
            "- 「完整回答」是推估值：實際回答只有幾十 token，"
            "用實測的首字延遲與速度換算 300 token。",
            "- 「輸出格式」：被長度上限截斷的回應也算解析失敗，和 answer() 的判斷一致。",
            *fake_note,
            "- VRAM 是整張卡的用量，包含桌面與其他程式。",
        ]
    )
