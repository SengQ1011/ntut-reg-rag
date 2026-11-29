"""③ 硬體實測：用假條文湊出約 2,500 token 的 prompt，連續問 N 題，對照 kickoff 的門檻表。

只給 scripts/bench_llm.py 用，不是 answer() 的一部分。門檻見 docs/kickoff.md「③ 硬體實測門檻」。
"""

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Protocol

from regrag.llm.gpu_monitor import GpuSample
from regrag.llm.ollama import LoadedModel, OllamaResult
from regrag.llm.parsing import LLMOutputError, parse_llm_output
from regrag.llm.prompt import build_prompt
from regrag.schemas import Chunk, Hit

TARGET_PROMPT_TOKENS = 2500
ANSWER_TOKENS = 300  # 門檻「完整回答」假設的回答長度

# 門檻，數字照 docs/kickoff.md
MAX_VRAM_GIB = 7.5
MAX_FIRST_TOKEN_S = 3.0
MIN_TOKENS_PER_S = 15.0
MAX_FULL_ANSWER_S = 20.0
MAX_TEMPERATURE_C = 87
MAX_SPEED_DROP = 0.20
MIN_PARSE_PERCENT = 95  # 20 次裡 19 次
SPEED_WINDOW = 5  # 比較前 5 題與最後 5 題的速度

ITEM_GPU = "模型全部在 GPU"
ITEM_VRAM = "VRAM 峰值"
ITEM_FIRST_TOKEN = "首字延遲"
ITEM_SPEED = "生成速度"
ITEM_FULL_ANSWER = "完整回答"
ITEM_SUSTAINED = "連續負載溫度"
ITEM_FORMAT = "輸出格式"
CHECK_ITEMS = (
    ITEM_GPU,
    ITEM_VRAM,
    ITEM_FIRST_TOKEN,
    ITEM_SPEED,
    ITEM_FULL_ANSWER,
    ITEM_SUSTAINED,
    ITEM_FORMAT,
)

BENCH_QUESTIONS = (
    "成績不及格會怎樣？",
    "被當一半的學分會被輔導嗎？",
    "加退選要在什麼時候辦？",
    "加退選可以用紙本申請嗎？",
    "宿舍可以養貓嗎？",  # 無解題，順便看拒答的輸出格式
)

# 校正點取接近目標的份數、條號位數和正式題目相同（都是 6 位數），直線外推的誤差才小
_CALIBRATION_COPIES = (10, 40)
_CALIBRATION_RUN_IDS = (901, 902)
_FIRST_RUN_ID = 100  # 正式題目的 run_id 是 101、102…，和校正用的錯開


class StatsClient(Protocol):
    model: str

    def complete_with_stats(self, prompt: str) -> OllamaResult: ...


@dataclass(frozen=True)
class BenchRun:
    index: int  # 從 1 開始
    question: str
    result: OllamaResult
    wall_s: float  # 送出到收到完整回應，含 HTTP
    parsed: bool  # parse_llm_output 成功


@dataclass(frozen=True)
class Check:
    item: str
    method: str
    measured: str
    threshold: str
    passed: bool | None  # None = 這次量不到（例如沒有 nvidia-smi）


@dataclass(frozen=True)
class BenchMeta:
    model: str
    ollama_version: str
    gpu: str | None
    copies: int
    num_ctx: int
    started_at: str


# ── 湊 prompt ──────────────────────────────────────────────


def build_bench_hits(chunks: Sequence[Chunk], copies: int, run_id: int) -> list[Hit]:
    """假條文輪流重複 copies 份湊長度，條文內容不改。

    條號依 run_id 編（run 3 → 第3001條、第3002條…），讓每題 prompt 從第一條就不同，
    避免 Ollama 重用上一題的 prompt 快取、把首字延遲量得太短。
    """
    hits = []
    for i in range(copies):
        source = chunks[i % len(chunks)]
        n = run_id * 1000 + i + 1
        chunk = source.model_copy(
            update={"chunk_id": f"{source.doc_id}#art{n}", "article_no": f"第{n}條"}
        )
        hits.append(Hit(chunk_id=chunk.chunk_id, score=float(copies - i), rank=i + 1, chunk=chunk))
    return hits


def build_bench_prompt(chunks: Sequence[Chunk], copies: int, run_id: int, question: str) -> str:
    return build_prompt(question, build_bench_hits(chunks, copies, run_id))


def copies_for_target(
    small: tuple[int, int], large: tuple[int, int], target: int = TARGET_PROMPT_TOKENS
) -> int:
    """兩組 (份數, prompt token) 畫一條直線，回傳湊到 target token 需要的份數。"""
    (c1, t1), (c2, t2) = small, large
    if c2 <= c1 or t2 <= t1:
        raise ValueError(f"校正資料不合理：{small} → {large}，份數多的 prompt token 應該比較多")
    per_copy = (t2 - t1) / (c2 - c1)
    base = t1 - per_copy * c1
    return max(1, math.ceil((target - base) / per_copy))


def calibrate(
    client: StatsClient, chunks: Sequence[Chunk], target: int = TARGET_PROMPT_TOKENS
) -> int:
    """實際送兩次 prompt 量 token 數，算出要重複幾份。順便把模型載進 VRAM（暖機）。"""
    question = BENCH_QUESTIONS[0]
    points = [
        (copies, client.complete_with_stats(build_bench_prompt(chunks, copies, rid, question)))
        for copies, rid in zip(_CALIBRATION_COPIES, _CALIBRATION_RUN_IDS, strict=True)
    ]
    (c1, r1), (c2, r2) = points
    return copies_for_target((c1, r1.prompt_tokens), (c2, r2.prompt_tokens), target)


# ── 跑題 ───────────────────────────────────────────────────


def run_bench(
    client: StatsClient,
    chunks: Sequence[Chunk],
    copies: int,
    n_runs: int,
    on_run: Callable[[BenchRun], None] | None = None,
) -> list[BenchRun]:
    """連續問 n_runs 題（題目輪流用 BENCH_QUESTIONS）。每題跑完呼叫 on_run，給腳本印進度。"""
    if n_runs < 1:
        raise ValueError(f"n_runs 必須 >= 1，收到 {n_runs}")
    runs = []
    for index in range(1, n_runs + 1):
        question = BENCH_QUESTIONS[(index - 1) % len(BENCH_QUESTIONS)]
        prompt = build_bench_prompt(chunks, copies, _FIRST_RUN_ID + index, question)
        started = time.perf_counter()
        result = client.complete_with_stats(prompt)
        run = BenchRun(
            index=index,
            question=question,
            result=result,
            wall_s=time.perf_counter() - started,
            parsed=_parses(result.text),
        )
        runs.append(run)
        if on_run is not None:
            on_run(run)
    return runs


def _parses(text: str) -> bool:
    try:
        parse_llm_output(text)
    except LLMOutputError:
        return False
    return True


def gpu_fraction_of(models: Sequence[LoadedModel], name: str) -> float | None:
    """模型沒在 ollama ps 裡（例如已被卸載）就回 None。"""
    return next((m.gpu_fraction for m in models if m.name == name), None)


# ── 門檻對照 ───────────────────────────────────────────────


def evaluate(
    runs: Sequence[BenchRun], samples: Sequence[GpuSample], gpu_fraction: float | None
) -> list[Check]:
    if not runs:
        raise ValueError("runs 不可為空")
    return [
        _check_gpu(gpu_fraction),
        _check_vram(samples),
        _check_first_token(runs),
        _check_speed(runs),
        _check_full_answer(runs),
        _check_sustained(runs, samples),
        _check_format(runs),
    ]


def _check_gpu(gpu_fraction: float | None) -> Check:
    measured = "模型不在 ollama ps 裡" if gpu_fraction is None else f"{gpu_fraction:.0%} GPU"
    passed = None if gpu_fraction is None else gpu_fraction >= 1.0
    return Check(ITEM_GPU, "/api/ps（等同 ollama ps）", measured, "100% GPU", passed)


def _check_vram(samples: Sequence[GpuSample]) -> Check:
    method = "nvidia-smi 每秒取樣，整張卡用量"
    threshold = f"≤ {MAX_VRAM_GIB} GiB"
    if not samples:
        return Check(ITEM_VRAM, method, "沒有 nvidia-smi 樣本", threshold, None)
    peak = max(s.memory_used_gib for s in samples)
    return Check(ITEM_VRAM, method, f"{peak:.2f} GiB", threshold, peak <= MAX_VRAM_GIB)


def _check_first_token(runs: Sequence[BenchRun]) -> Check:
    values = [r.result.prompt_eval_s for r in runs]
    worst = max(values)
    measured = f"平均 {mean(values):.2f} s、最慢 {worst:.2f} s"
    threshold = f"最慢 ≤ {MAX_FIRST_TOKEN_S:.0f} s"
    return Check(
        ITEM_FIRST_TOKEN, "prompt_eval_duration", measured, threshold, worst <= MAX_FIRST_TOKEN_S
    )


def _check_speed(runs: Sequence[BenchRun]) -> Check:
    values = [r.result.tokens_per_s for r in runs]
    average = mean(values)
    measured = f"平均 {average:.1f}、最慢 {min(values):.1f} token/s"
    threshold = f"平均 ≥ {MIN_TOKENS_PER_S:.0f} token/s"
    return Check(
        ITEM_SPEED, "eval_count ÷ eval_duration", measured, threshold, average >= MIN_TOKENS_PER_S
    )


def _check_full_answer(runs: Sequence[BenchRun]) -> Check:
    """回答實際只有幾十 token，300 token 的時間用實測的首字延遲與速度推估。"""
    speed = mean(r.result.tokens_per_s for r in runs)
    estimate = mean(r.result.prompt_eval_s for r in runs) + (
        ANSWER_TOKENS / speed if speed > 0 else math.inf
    )
    method = f"推估：平均首字延遲 + {ANSWER_TOKENS} ÷ 平均速度"
    return Check(
        ITEM_FULL_ANSWER,
        method,
        f"{estimate:.1f} s",
        f"≤ {MAX_FULL_ANSWER_S:.0f} s",
        estimate <= MAX_FULL_ANSWER_S,
    )


def _check_sustained(runs: Sequence[BenchRun], samples: Sequence[GpuSample]) -> Check:
    """溫度與速度掉幅都要過；任一項沒過就是沒過，都沒失敗但有一項量不到就是量不到。"""
    parts: list[str] = []
    temp_ok: bool | None = None
    if samples:
        hottest = max(s.temperature_c for s in samples)
        clocks = [s.sm_clock_mhz for s in samples]
        parts.append(f"最高 {hottest}°C、SM 時脈 {min(clocks)}–{max(clocks)} MHz")
        temp_ok = hottest <= MAX_TEMPERATURE_C
    else:
        parts.append("沒有溫度樣本")

    drop_ok: bool | None = None
    if len(runs) >= 2 * SPEED_WINDOW:
        first = mean(r.result.tokens_per_s for r in runs[:SPEED_WINDOW])
        last = mean(r.result.tokens_per_s for r in runs[-SPEED_WINDOW:])
        drop = 1 - last / first if first > 0 else 0.0
        parts.append(f"最後 {SPEED_WINDOW} 題速度掉 {drop:.0%}")
        drop_ok = drop <= MAX_SPEED_DROP
    else:
        parts.append(f"題數少於 {2 * SPEED_WINDOW}，無法比較速度掉幅")

    results = (temp_ok, drop_ok)
    passed = False if False in results else (None if None in results else True)
    return Check(
        ITEM_SUSTAINED,
        f"連續 {len(runs)} 題，記錄溫度與時脈",
        "；".join(parts),
        f"≤ {MAX_TEMPERATURE_C}°C，速度掉幅 ≤ {MAX_SPEED_DROP:.0%}",
        passed,
    )


def _check_format(runs: Sequence[BenchRun]) -> Check:
    n = len(runs)
    required = -(-n * MIN_PARSE_PERCENT // 100)  # 無條件進位：20 題要 19 題
    parsed = sum(r.parsed for r in runs)
    return Check(
        ITEM_FORMAT,
        "parse_llm_output 能否解析",
        f"{parsed} / {n} 可解析",
        f"≥ {required} / {n}",
        parsed >= required,
    )
