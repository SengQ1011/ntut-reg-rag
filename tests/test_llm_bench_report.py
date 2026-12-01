"""bench_report 測試：把實測結果寫成 docs/hardware-<模型>.md 的 Markdown。"""

from regrag.llm.bench import BenchMeta, BenchRun, Calibration, Check
from regrag.llm.bench_report import render_markdown
from regrag.llm.gpu_monitor import GpuSample
from regrag.llm.ollama import OllamaResult

META = BenchMeta(
    model="fake-qwen",
    ollama_version="0.0.0-fake",
    gpu="Fake GPU（driver 1.0）",
    chunks_path="tests/fixtures/chunks.jsonl",
    fake_chunks=True,
    calibration=Calibration(copies=40, prompt_tokens=2512, steps=3),
    num_ctx=4096,
    started_at="2026-01-01 00:00",
)
RUN = BenchRun(
    index=1,
    question="成績不及格會怎樣？",
    result=OllamaResult(
        text="{}",
        prompt_tokens=2512,
        prompt_eval_s=1.25,
        output_tokens=40,
        eval_s=1.0,
        load_s=0.0,
        total_s=2.25,
    ),
    wall_s=2.3,
    parsed=False,
)
SAMPLE = GpuSample(t=0.0, memory_used_mib=6000, temperature_c=70, sm_clock_mhz=1500)


def _check(passed: bool | None) -> Check:
    return Check(
        item="生成速度", method="m", measured="30 token/s", threshold="≥ 15", passed=passed
    )


def test_report_contains_conditions_checks_and_runs():
    md = render_markdown(META, [_check(True)], [RUN], [SAMPLE])
    assert md.startswith("# 硬體實測：fake-qwen")
    assert (
        "uv run python scripts/bench_llm.py --model fake-qwen --chunks tests/fixtures/chunks.jsonl"
        in md
    )
    assert "0.0.0-fake" in md and "Fake GPU" in md and "重複 40 份" in md
    assert "校正用的 3 次暖機" in md
    assert "| 生成速度 | m | 30 token/s | ≥ 15 | ✅ 通過 |" in md
    assert "| 1 | 成績不及格會怎樣？ | 2512 | 1.25 | 40 | 40.0 | 2.30 | ❌ |" in md


def test_verdict_all_pass_does_not_pick_model():
    """報告只說過不過門檻；用哪個模型由 docs/decisions 決定，不然兩份都過時會互相矛盾。"""
    md = render_markdown(META, [_check(True)], [RUN], [SAMPLE])
    assert "✅ 門檻全部通過。" in md
    assert "MVP 的生成用" not in md


def test_verdict_failure_suggests_fallback():
    md = render_markdown(META, [_check(True), _check(False)], [RUN], [SAMPLE])
    assert "❌ 未通過" in md and "qwen3:4b" in md


def test_verdict_unmeasured():
    md = render_markdown(META, [_check(None)], [RUN], [])
    assert "⚠️ 量不到" in md and "讀不到" not in md.split("## 測試條件")[0]


def test_missing_gpu_name_is_explained():
    meta = BenchMeta(**{**META.__dict__, "gpu": None})
    assert "讀不到 nvidia-smi" in render_markdown(meta, [_check(True)], [RUN], [])


def test_fake_chunks_note_only_for_fake_data():
    fake_md = render_markdown(META, [_check(True)], [RUN], [SAMPLE])
    assert "的假條文重複" in fake_md and "要重跑這一項" in fake_md

    real = BenchMeta(**{**META.__dict__, "chunks_path": "data/chunks.jsonl", "fake_chunks": False})
    real_md = render_markdown(real, [_check(True)], [RUN], [SAMPLE])
    assert "`data/chunks.jsonl` 的條文重複" in real_md
    assert "假條文" not in real_md and "要重跑這一項" not in real_md
