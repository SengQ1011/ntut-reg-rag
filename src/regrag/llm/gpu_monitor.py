"""用 nvidia-smi 定時取樣 GPU 顯存、溫度、時脈，給硬體實測用。

沒有 NVIDIA 顯卡或 nvidia-smi 時取不到樣本、回 None，不丟例外：實測報告會標成「量不到」。
"""

import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType

_FIELDS = "memory.used,temperature.gpu,clocks.sm"
_TIMEOUT_S = 5

Runner = Callable[[list[str]], str]  # 帶參數跑 nvidia-smi，回傳 stdout


@dataclass(frozen=True)
class GpuSample:
    t: float  # time.perf_counter()
    memory_used_mib: int  # 整張卡的用量，含桌面等其他程式
    temperature_c: int
    sm_clock_mhz: int

    @property
    def memory_used_gib(self) -> float:
        return self.memory_used_mib / 1024


def _run_nvidia_smi(args: list[str]) -> str:
    completed = subprocess.run(
        ["nvidia-smi", *args], capture_output=True, text=True, check=True, timeout=_TIMEOUT_S
    )
    return completed.stdout


def _first_line(run: Runner, args: list[str]) -> str | None:
    """跑 nvidia-smi 取第一張 GPU 那行；指令不存在、失敗或逾時都回 None。"""
    try:
        lines = run(args).strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    return lines[0] if lines else None


def parse_sample(line: str, t: float) -> GpuSample | None:
    """解析 "6123, 71, 1755"；欄位數不對或有 [N/A] 就回 None。"""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 3:
        return None
    try:
        memory, temperature, clock = (int(float(p)) for p in parts)
    except ValueError:
        return None
    return GpuSample(t=t, memory_used_mib=memory, temperature_c=temperature, sm_clock_mhz=clock)


def query_sample(run: Runner = _run_nvidia_smi) -> GpuSample | None:
    line = _first_line(run, [f"--query-gpu={_FIELDS}", "--format=csv,noheader,nounits"])
    return parse_sample(line, time.perf_counter()) if line is not None else None


def query_gpu_name(run: Runner = _run_nvidia_smi) -> str | None:
    """例如 "NVIDIA GeForce RTX 3070 Ti Laptop GPU（driver 621.01）"。"""
    line = _first_line(run, ["--query-gpu=name,driver_version", "--format=csv,noheader"])
    if line is None:
        return None
    name, _, driver = (p.strip() for p in line.partition(","))
    return f"{name}（driver {driver}）" if driver else name


class GpuSampler:
    """在 with 區塊期間於背景每 interval_s 秒取樣一次，離開後看 sampler.samples。"""

    def __init__(
        self,
        interval_s: float = 1.0,
        query: Callable[[], GpuSample | None] = query_sample,
    ) -> None:
        self._interval_s = interval_s
        self._query = query
        self._samples: list[GpuSample] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @property
    def samples(self) -> tuple[GpuSample, ...]:
        with self._lock:
            return tuple(self._samples)

    def __enter__(self) -> "GpuSampler":
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()

    def _loop(self) -> None:
        while True:
            sample = self._query()
            if sample is not None:
                with self._lock:
                    self._samples.append(sample)
            if self._stop.wait(self._interval_s):
                return
