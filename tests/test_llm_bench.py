"""bench 測試：湊 prompt、校正份數、跑題、對照門檻。用假的 client，不連 Ollama。"""

import re
from collections.abc import Callable

import pytest

from regrag.llm import bench
from regrag.llm.bench import BenchRun, Check
from regrag.llm.gpu_monitor import GpuSample
from regrag.llm.ollama import NUM_CTX, LoadedModel, OllamaContextOverflowError, OllamaResult
from regrag.schemas import Chunk

GOOD_JSON = '{"answer": "可以。", "citations": [1], "refused": false}'


def _result(
    *,
    text: str = GOOD_JSON,
    prompt_tokens: int = 2500,
    prompt_eval_s: float = 1.0,
    output_tokens: int = 60,
    eval_s: float = 2.0,
    done_reason: str = "stop",
) -> OllamaResult:
    return OllamaResult(
        text=text,
        prompt_tokens=prompt_tokens,
        prompt_eval_s=prompt_eval_s,
        output_tokens=output_tokens,
        eval_s=eval_s,
        load_s=0.0,
        total_s=prompt_eval_s + eval_s,
        done_reason=done_reason,
    )


def _run(index: int = 1, *, parsed: bool = True, **kwargs: float) -> BenchRun:
    return BenchRun(index=index, question="q", result=_result(**kwargs), wall_s=3.0, parsed=parsed)


def _sample(*, mem_mib: int = 6000, temp: int = 70) -> GpuSample:
    return GpuSample(t=0.0, memory_used_mib=mem_mib, temperature_c=temp, sm_clock_mhz=1500)


def _good_runs(n: int = 20) -> list[BenchRun]:
    return [_run(i) for i in range(1, n + 1)]  # 30 token/s、首字 1 秒


def _check(checks: list[Check], item: str) -> Check:
    return next(c for c in checks if c.item == item)


class FakeStatsClient:
    """預設依 prompt 長度回報 prompt token：每 10 個字算 1 token。tokens_of 可換成別的算法。"""

    model = "fake-qwen"

    def __init__(
        self,
        texts: list[str] | None = None,
        *,
        tokens_of: Callable[[str], int] | None = None,
        done_reason: str = "stop",
    ) -> None:
        self.prompts: list[str] = []
        self._texts = texts
        self._tokens_of = tokens_of or (lambda prompt: len(prompt) // 10)
        self._done_reason = done_reason

    def complete_with_stats(self, prompt: str) -> OllamaResult:
        self.prompts.append(prompt)
        text = self._texts[len(self.prompts) - 1] if self._texts else GOOD_JSON
        return _result(
            text=text, prompt_tokens=self._tokens_of(prompt), done_reason=self._done_reason
        )


def _copies_in(prompt: str) -> int:
    """bench 的條號是 6 位數（第901001條…），數條號就知道 prompt 放了幾份。"""
    return len(re.findall(r"第\d{6}條", prompt))


def _overflowing(
    tokens_of_copies: Callable[[int], int], *, report_tokens: bool = True
) -> Callable[[str], int]:
    """模仿帶 truncate=false 的 Ollama：prompt 超過 num_ctx 就報錯，訊息裡通常有實際長度。"""

    def tokens_of(prompt: str) -> int:
        tokens = tokens_of_copies(_copies_in(prompt))
        if tokens > NUM_CTX:
            raise OllamaContextOverflowError("太長", tokens if report_tokens else None)
        return tokens

    return tokens_of


# ── 湊 prompt ──────────────────────────────────────────────


def test_bench_hits_repeat_chunks_with_valid_ranks(fake_chunks: list[Chunk]):
    hits = bench.build_bench_hits(fake_chunks, copies=5, run_id=3)
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert all(h.chunk_id == h.chunk.chunk_id for h in hits)
    assert len({h.chunk_id for h in hits}) == 5


def test_bench_hits_keep_text_unchanged(fake_chunks: list[Chunk]):
    hits = bench.build_bench_hits(fake_chunks, copies=4, run_id=0)
    assert [h.chunk.text for h in hits] == [c.text for c in fake_chunks] * 2
    assert all(h.chunk.doc_id.startswith("fake-") for h in hits)


def test_different_runs_differ_near_start_of_prompt(fake_chunks: list[Chunk]):
    """不同 run 的 prompt 要在很前面就不同，Ollama 才沒辦法重用上一題的快取。"""
    a = bench.build_bench_prompt(fake_chunks, copies=10, run_id=1, question="q")
    b = bench.build_bench_prompt(fake_chunks, copies=10, run_id=2, question="q")
    first_diff = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
    assert first_diff < 100


def test_calibrate_hits_target_on_fake_client(fake_chunks: list[Chunk]):
    client = FakeStatsClient()
    cal = bench.calibrate(client, fake_chunks, target=2500)
    prompt = bench.build_bench_prompt(
        fake_chunks, cal.copies, run_id=101, question="成績不及格會怎樣？"
    )
    assert cal.steps == len(client.prompts) <= bench.MAX_CALIBRATION_STEPS
    assert cal.prompt_tokens == pytest.approx(2500, rel=bench.CALIBRATION_TOLERANCE)
    assert len(prompt) // 10 == pytest.approx(2500, rel=bench.CALIBRATION_TOLERANCE)


def test_calibrate_starts_small_so_long_chunks_fit(fake_chunks: list[Chunk]):
    """真條文每份約 300 token：舊的固定 40 份會超過 num_ctx，逐步逼近要停在目標附近。"""
    client = FakeStatsClient(tokens_of=_overflowing(lambda copies: 200 + 300 * copies))
    cal = bench.calibrate(client, fake_chunks, target=2500)
    assert _copies_in(client.prompts[0]) == 3
    assert cal.prompt_tokens == pytest.approx(2500, rel=bench.CALIBRATION_TOLERANCE)
    assert cal.prompt_tokens <= bench.MAX_PROMPT_TOKENS


@pytest.mark.parametrize("report_tokens", [True, False])
def test_calibrate_backs_off_from_overflow(fake_chunks: list[Chunk], report_tokens: bool):
    """前 5 份很短、之後每份很長：外推會衝過 num_ctx 被 Ollama 拒絕，要退回來繼續找。"""

    def tokens(copies: int) -> int:
        return 200 + 50 * min(copies, 5) + 800 * max(copies - 5, 0)

    client = FakeStatsClient(tokens_of=_overflowing(tokens, report_tokens=report_tokens))
    cal = bench.calibrate(client, fake_chunks, target=2500)
    measured = [tokens(_copies_in(p)) for p in client.prompts]
    fitting = [t for t in measured if t <= bench.MAX_PROMPT_TOKENS]
    assert any(t > NUM_CTX for t in measured)  # 確實衝過頭、被拒絕過
    assert cal.prompt_tokens <= bench.MAX_PROMPT_TOKENS
    assert cal.prompt_tokens == min(fitting, key=lambda t: abs(t - 2500))
    assert cal.steps == len(client.prompts) <= bench.MAX_CALIBRATION_STEPS


def test_calibrate_shrinks_when_first_step_is_too_long(fake_chunks: list[Chunk]):
    client = FakeStatsClient(tokens_of=_overflowing(lambda copies: 100 + 1200 * copies))
    cal = bench.calibrate(client, fake_chunks, target=2500)
    assert (cal.copies, cal.prompt_tokens) == (2, 2500)


def test_calibrate_stops_when_first_step_is_on_target(fake_chunks: list[Chunk]):
    client = FakeStatsClient(tokens_of=lambda prompt: 2500)
    cal = bench.calibrate(client, fake_chunks, target=2500)
    assert (cal.copies, cal.steps) == (3, 1)


@pytest.mark.parametrize("one_copy_tokens", [NUM_CTX, NUM_CTX + 500])
def test_calibrate_raises_when_one_copy_is_too_long(fake_chunks: list[Chunk], one_copy_tokens: int):
    """放得進 num_ctx 但沒空間回答，或直接被 Ollama 拒絕，都要報錯。"""
    client = FakeStatsClient(tokens_of=_overflowing(lambda copies: one_copy_tokens * copies))
    with pytest.raises(bench.PromptTooLongError, match="NUM_CTX"):
        bench.calibrate(client, fake_chunks, target=2500)
    assert _copies_in(client.prompts[-1]) == 1


@pytest.mark.parametrize("target", [0, bench.MAX_PROMPT_TOKENS + 1])
def test_calibrate_rejects_bad_target(fake_chunks: list[Chunk], target: int):
    with pytest.raises(ValueError, match="target"):
        bench.calibrate(FakeStatsClient(), fake_chunks, target=target)


# ── 跑題 ───────────────────────────────────────────────────


def test_run_bench_cycles_questions_and_checks_parsing(fake_chunks: list[Chunk]):
    client = FakeStatsClient(texts=[GOOD_JSON, "not json", GOOD_JSON])
    seen: list[int] = []
    runs = bench.run_bench(
        client, fake_chunks, copies=2, n_runs=3, on_run=lambda r: seen.append(r.index)
    )
    assert [r.index for r in runs] == seen == [1, 2, 3]
    assert [r.parsed for r in runs] == [True, False, True]
    assert [r.question for r in runs] == list(bench.BENCH_QUESTIONS[:3])
    assert len(set(client.prompts)) == 3


def test_run_bench_counts_truncated_output_as_parse_failure(fake_chunks: list[Chunk]):
    """被截斷但剛好抽得出 JSON：answer() 會失敗，bench 也要算失敗。"""
    client = FakeStatsClient(done_reason="length")
    runs = bench.run_bench(client, fake_chunks, copies=2, n_runs=1)
    assert runs[0].parsed is False


def test_run_bench_raises_when_prompt_exceeds_limit(fake_chunks: list[Chunk]):
    client = FakeStatsClient(tokens_of=lambda prompt: bench.MAX_PROMPT_TOKENS + 1)
    with pytest.raises(bench.PromptTooLongError, match="第 1 題"):
        bench.run_bench(client, fake_chunks, copies=2, n_runs=3)
    assert len(client.prompts) == 1


def test_run_bench_propagates_context_overflow(fake_chunks: list[Chunk]):
    client = FakeStatsClient(tokens_of=_overflowing(lambda copies: NUM_CTX + 1))
    with pytest.raises(OllamaContextOverflowError):
        bench.run_bench(client, fake_chunks, copies=2, n_runs=3)
    assert len(client.prompts) == 1


def test_run_bench_rejects_zero_runs(fake_chunks: list[Chunk]):
    with pytest.raises(ValueError, match="n_runs"):
        bench.run_bench(FakeStatsClient(), fake_chunks, copies=2, n_runs=0)


def test_gpu_fraction_of_finds_model():
    models = [
        LoadedModel(name="other", size_bytes=10, vram_bytes=0, context_length=2048),
        LoadedModel(name="fake-qwen", size_bytes=10, vram_bytes=10, context_length=4096),
    ]
    assert bench.gpu_fraction_of(models, "fake-qwen") == 1.0
    assert bench.gpu_fraction_of(models, "missing") is None


# ── 門檻對照 ───────────────────────────────────────────────


def test_all_checks_pass_on_good_runs():
    checks = bench.evaluate(_good_runs(), [_sample()], gpu_fraction=1.0)
    assert [c.item for c in checks] == list(bench.CHECK_ITEMS)
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]


def test_partial_gpu_fails():
    checks = bench.evaluate(_good_runs(), [_sample()], gpu_fraction=0.8)
    assert _check(checks, bench.ITEM_GPU).passed is False


def test_unknown_gpu_and_no_samples_are_unmeasured():
    checks = bench.evaluate(_good_runs(), [], gpu_fraction=None)
    assert _check(checks, bench.ITEM_GPU).passed is None
    assert _check(checks, bench.ITEM_VRAM).passed is None
    assert _check(checks, bench.ITEM_SUSTAINED).passed is None


def test_vram_over_limit_fails():
    checks = bench.evaluate(_good_runs(), [_sample(mem_mib=7800)], gpu_fraction=1.0)
    assert _check(checks, bench.ITEM_VRAM).passed is False


def test_slowest_first_token_decides():
    runs = [*_good_runs(19), _run(20, prompt_eval_s=3.5)]
    checks = bench.evaluate(runs, [_sample()], gpu_fraction=1.0)
    assert _check(checks, bench.ITEM_FIRST_TOKEN).passed is False


def test_slow_generation_fails_speed_and_full_answer():
    runs = [_run(i, eval_s=6.0) for i in range(1, 21)]  # 10 token/s → 300 token 要 30 秒
    checks = bench.evaluate(runs, [_sample()], gpu_fraction=1.0)
    assert _check(checks, bench.ITEM_SPEED).passed is False
    assert _check(checks, bench.ITEM_FULL_ANSWER).passed is False


def test_speed_drop_over_limit_fails_sustained():
    runs = [_run(i, eval_s=2.0 if i <= 15 else 3.0) for i in range(1, 21)]  # 30 → 20 token/s
    checks = bench.evaluate(runs, [_sample()], gpu_fraction=1.0)
    assert _check(checks, bench.ITEM_SUSTAINED).passed is False


def test_overheat_fails_sustained():
    checks = bench.evaluate(_good_runs(), [_sample(temp=90)], gpu_fraction=1.0)
    assert _check(checks, bench.ITEM_SUSTAINED).passed is False


def test_too_few_runs_for_speed_drop_is_unmeasured():
    checks = bench.evaluate(_good_runs(6), [_sample()], gpu_fraction=1.0)
    assert _check(checks, bench.ITEM_SUSTAINED).passed is None


@pytest.mark.parametrize(("failures", "passed"), [(1, True), (2, False)])
def test_format_needs_19_of_20(failures: int, passed: bool):
    runs = [_run(i, parsed=i > failures) for i in range(1, 21)]
    checks = bench.evaluate(runs, [_sample()], gpu_fraction=1.0)
    assert _check(checks, bench.ITEM_FORMAT).passed is passed


def test_evaluate_rejects_empty_runs():
    with pytest.raises(ValueError, match="runs"):
        bench.evaluate([], [], gpu_fraction=1.0)
