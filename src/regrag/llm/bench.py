"""③ 硬體實測：用條文湊出約 2,500 token 的 prompt，連續問 N 題，對照 kickoff 的門檻表。

只給 scripts/bench_llm.py 用，不是 answer() 的一部分。門檻見 docs/kickoff.md「③ 硬體實測門檻」。
"""

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Protocol

from regrag.llm.gpu_monitor import GpuSample
from regrag.llm.ollama import NUM_CTX, LoadedModel, OllamaContextOverflowError, OllamaResult
from regrag.llm.parsing import LLMOutputError, parse_llm_output
from regrag.llm.prompt import build_prompt
from regrag.schemas import Chunk, Hit

TARGET_PROMPT_TOKENS = 2500
ANSWER_TOKENS = 300  # 門檻「完整回答」假設的回答長度
# prompt 超過這個長度就沒空間放 300 token 的回答。超過 NUM_CTX 的，OllamaClient 會直接丟
# OllamaContextOverflowError（不會默默截斷）
MAX_PROMPT_TOKENS = NUM_CTX - ANSWER_TOKENS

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

# 校正從少量份數開始逐步逼近目標，不管條文多長，第一步都不會超過 context
_FIRST_CALIBRATION_COPIES = 3
MAX_CALIBRATION_STEPS = 5  # 每步是一次完整呼叫，順便當暖機
CALIBRATION_TOLERANCE = 0.05  # prompt token 落在目標 ±5% 就停
# 校正與正式題目的 run_id 都是 3 位數，條號位數相同（6 位數），token 數才對得上
_CALIBRATION_RUN_ID = 901  # 第 n 步用 901 + n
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
class Calibration:
    copies: int
    prompt_tokens: int  # 校正時這個份數量到的 prompt token
    steps: int  # 校正呼叫了幾次（也是暖機次數）


@dataclass(frozen=True)
class BenchMeta:
    model: str
    ollama_version: str
    gpu: str | None
    chunks_path: str  # 相對 repo 根目錄，寫進報告和重跑指令
    fake_chunks: bool  # 全部是 fake- 開頭的測試資料
    calibration: Calibration
    num_ctx: int
    started_at: str


# ── 湊 prompt ──────────────────────────────────────────────


def build_bench_hits(chunks: Sequence[Chunk], copies: int, run_id: int) -> list[Hit]:
    """條文輪流重複 copies 份湊長度，條文內容不改。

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


class PromptTooLongError(ValueError):
    """prompt 超過 MAX_PROMPT_TOKENS，沒空間放回答。"""


@dataclass(frozen=True)
class _Point:
    copies: int
    tokens: int | None  # None = 超過 num_ctx，Ollama 報錯但讀不到實際長度

    @property
    def fits(self) -> bool:
        return self.tokens is not None and self.tokens <= MAX_PROMPT_TOKENS


def calibrate(
    client: StatsClient, chunks: Sequence[Chunk], target: int = TARGET_PROMPT_TOKENS
) -> Calibration:
    """逐步找出湊到 target token 要重複幾份。每步都實際送 prompt 量 token，順便暖機。

    條文長短不一，份數和 token 數不是直線，所以不用固定兩點外推：從少量份數開始，
    量一次、修正一次，落在目標 ±5% 或用完 MAX_CALIBRATION_STEPS 步就停，取最接近的一步。
    """
    if not 0 < target <= MAX_PROMPT_TOKENS:
        raise ValueError(f"target 必須在 1–{MAX_PROMPT_TOKENS} 之間，收到 {target}")
    points: list[_Point] = []
    copies: int | None = _FIRST_CALIBRATION_COPIES
    while copies is not None and len(points) < MAX_CALIBRATION_STEPS:
        run_id = _CALIBRATION_RUN_ID + len(points)
        prompt = build_bench_prompt(chunks, copies, run_id, BENCH_QUESTIONS[0])
        point = _Point(copies, _measure_tokens(client, prompt))
        points.append(point)
        if point.fits and abs(point.tokens - target) <= target * CALIBRATION_TOLERANCE:
            break
        copies = _next_copies(points, target)
    return _best_calibration(points, target)


def _measure_tokens(client: StatsClient, prompt: str) -> int | None:
    try:
        return client.complete_with_stats(prompt).prompt_tokens
    except OllamaContextOverflowError as e:  # 太長是校正預期會遇到的情況，記下長度繼續找
        return e.prompt_tokens


def _next_copies(points: Sequence[_Point], target: int) -> int | None:
    """依量過的點決定下一個份數，夾在「太短的最大份數」與「太長的最小份數」之間。

    兩者之間已經沒有沒量過的份數時回 None，代表不可能更接近了。
    """
    short = [p for p in points if p.fits and p.tokens < target]
    lo = max(short, key=lambda p: p.copies, default=None)
    hi = min(
        (p for p in points if not p.fits or p.tokens >= target),
        key=lambda p: p.copies,
        default=None,
    )
    lower = lo.copies + 1 if lo else 1
    upper = hi.copies - 1 if hi else None
    if upper is not None and lower > upper:
        return None
    if hi is None:  # 量過的都太短（至少有一點）
        guess = _extrapolate(short, target)
    elif hi.tokens is None:  # 太長但不知道多長，只能取中間
        guess = ((lo.copies if lo else 0) + hi.copies) // 2
    elif lo is None:  # 量過的都太長
        guess = _scale(hi, target)
    else:
        guess = _secant(lo, hi, target)
    guess = max(guess, lower)
    return guess if upper is None else min(guess, upper)


def _extrapolate(short: Sequence[_Point], target: int) -> int:
    """都太短時往上推：兩點以上用最大的兩點畫割線，只有一點就按比例放大。"""
    ordered = sorted(short, key=lambda p: p.copies)
    if len(ordered) >= 2:
        return _secant(ordered[-2], ordered[-1], target)
    return _scale(ordered[-1], target)


def _scale(p: _Point, target: int) -> int:
    """按比例縮放。token 數含固定開銷（說明、問題），放大會略為低估、縮小會略為高估，不會衝過頭。"""
    return max(1, math.floor(p.copies * target / max(p.tokens, 1)))


def _secant(a: _Point, b: _Point, target: int) -> int:
    """a、b 兩點畫直線求 target 的份數；份數多 token 卻沒變多時量測不合理，改按比例。"""
    if b.tokens <= a.tokens or b.copies <= a.copies:
        return _scale(b, target)
    per_copy = (b.tokens - a.tokens) / (b.copies - a.copies)
    return round(b.copies + (target - b.tokens) / per_copy)


def _best_calibration(points: Sequence[_Point], target: int) -> Calibration:
    fitting = [p for p in points if p.fits]
    if not fitting:
        tried = "、".join(str(p.copies) for p in points)
        raise PromptTooLongError(
            f"試了 {tried} 份條文，prompt 都超過 {MAX_PROMPT_TOKENS} token"
            f"（num_ctx {NUM_CTX} 減回答 {ANSWER_TOKENS}）。條文太長，"
            "請調大 NUM_CTX 或調小 TARGET_PROMPT_TOKENS"
        )
    best = min(fitting, key=lambda p: abs(p.tokens - target))
    return Calibration(copies=best.copies, prompt_tokens=best.tokens, steps=len(points))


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
        if result.prompt_tokens > MAX_PROMPT_TOKENS:
            raise PromptTooLongError(
                f"第 {index} 題 prompt {result.prompt_tokens} token，超過 {MAX_PROMPT_TOKENS}"
                f"（num_ctx {NUM_CTX} 減回答 {ANSWER_TOKENS}），量到的數字不可信，停止實測"
            )
        run = BenchRun(
            index=index,
            question=question,
            result=result,
            wall_s=time.perf_counter() - started,
            parsed=_parses_like_answer(result),
        )
        runs.append(run)
        if on_run is not None:
            on_run(run)
    return runs


def _parses_like_answer(result: OllamaResult) -> bool:
    """和 answer() 判斷一致：截斷的輸出 OllamaClient.complete() 會丟錯，抽得出 JSON 也算失敗。"""
    if result.done_reason == "length":
        return False
    try:
        parse_llm_output(result.text)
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
