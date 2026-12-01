"""gpu_monitor 測試。nvidia-smi 換成假的 runner，不需要真的顯卡。"""

import subprocess
import time

import pytest

from regrag.llm.gpu_monitor import (
    GpuSample,
    GpuSampler,
    parse_sample,
    query_gpu_name,
    query_sample,
)


def _runner(stdout: str):
    calls: list[list[str]] = []

    def run(args: list[str]) -> str:
        calls.append(args)
        return stdout

    run.calls = calls  # type: ignore[attr-defined]
    return run


def _failing_runner(error: BaseException):
    def run(args: list[str]) -> str:
        raise error

    return run


def test_parse_sample():
    sample = parse_sample("6123, 71, 1755", t=1.0)
    assert sample == GpuSample(t=1.0, memory_used_mib=6123, temperature_c=71, sm_clock_mhz=1755)
    assert sample.memory_used_gib == pytest.approx(6123 / 1024)


@pytest.mark.parametrize("line", ["[N/A], 71, 1755", "6123, 71", "", "a, b, c"])
def test_parse_sample_bad_line_returns_none(line: str):
    assert parse_sample(line, t=0.0) is None


def test_query_sample_uses_first_gpu():
    run = _runner("6000, 70, 1500\n100, 40, 300\n")
    sample = query_sample(run)
    assert sample is not None
    assert (sample.memory_used_mib, sample.temperature_c) == (6000, 70)
    assert "--format=csv,noheader,nounits" in run.calls[0]  # type: ignore[attr-defined]


def test_query_sample_empty_output():
    assert query_sample(_runner("")) is None


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("nvidia-smi"),
        subprocess.CalledProcessError(9, "nvidia-smi"),
        subprocess.TimeoutExpired("nvidia-smi", 5),
    ],
)
def test_query_sample_without_nvidia_smi_returns_none(error: BaseException):
    assert query_sample(_failing_runner(error)) is None


def test_query_gpu_name():
    assert query_gpu_name(_runner("Fake GPU 8GB, 999.01\n")) == "Fake GPU 8GB（driver 999.01）"


def test_query_gpu_name_unavailable():
    assert query_gpu_name(_failing_runner(FileNotFoundError())) is None
    assert query_gpu_name(_runner("")) is None


def test_sampler_collects_until_exit():
    counter = iter(range(1000))

    def fake_query() -> GpuSample:
        return GpuSample(t=float(next(counter)), memory_used_mib=1, temperature_c=1, sm_clock_mhz=1)

    with GpuSampler(interval_s=0.01, query=fake_query) as sampler:
        time.sleep(0.05)
    collected = len(sampler.samples)
    assert collected >= 2
    time.sleep(0.03)
    assert len(sampler.samples) == collected  # 離開 with 之後就停止取樣


def test_sampler_skips_failed_samples():
    with GpuSampler(interval_s=0.01, query=lambda: None) as sampler:
        time.sleep(0.03)
    assert sampler.samples == ()
