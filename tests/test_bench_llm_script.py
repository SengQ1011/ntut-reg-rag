"""scripts/bench_llm.py 的組裝測試：Ollama 與 nvidia-smi 都換成假的，不連網。"""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from regrag.llm.backends import DEFAULT_OLLAMA_MODEL
from regrag.llm.gpu_monitor import GpuSample
from regrag.llm.ollama import LoadedModel, OllamaResult

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_llm.py"
FIXTURE = ROOT / "tests" / "fixtures" / "chunks.jsonl"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bench_llm_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeOllamaClient:
    """prompt 每 10 個字算 1 token；速度 30 token/s、首字 1 秒、100% GPU。"""

    def __init__(self, model: str, *, host: str) -> None:
        self.model = model
        self.host = host

    def server_version(self) -> str:
        return "0.0.0-fake"

    def complete_with_stats(self, prompt: str) -> OllamaResult:
        return OllamaResult(
            text='{"answer": "可以。", "citations": [1], "refused": false}',
            prompt_tokens=len(prompt) // 10,
            prompt_eval_s=1.0,
            output_tokens=60,
            eval_s=2.0,
            load_s=0.0,
            total_s=3.0,
        )

    def loaded_models(self) -> list[LoadedModel]:
        return [LoadedModel(self.model, size_bytes=10, vram_bytes=10, context_length=4096)]


def _fake_sample() -> GpuSample:
    return GpuSample(t=0.0, memory_used_mib=6000, temperature_c=70, sm_clock_mhz=1500)


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = _load_script()
    monkeypatch.setattr(module, "OllamaClient", FakeOllamaClient)
    monkeypatch.setattr(module, "query_gpu_name", lambda: "Fake GPU")
    real_sampler = module.GpuSampler
    monkeypatch.setattr(module, "GpuSampler", lambda: real_sampler(query=_fake_sample))
    return module


def test_main_writes_report_and_returns_0_when_all_pass(script: ModuleType, tmp_path: Path):
    out = tmp_path / "docs" / "hardware.md"
    code = script.main(
        ["--model", "fake-qwen", "--runs", "10", "--out", str(out), "--chunks", str(FIXTURE)]
    )
    md = out.read_text(encoding="utf-8")
    assert code == 0
    assert md.startswith("# 硬體實測：fake-qwen")
    assert "--chunks tests/fixtures/chunks.jsonl" in md  # repo 內的路徑寫成相對路徑
    assert "假條文" in md
    assert "✅ 門檻全部通過。" in md
    assert md.count("| ✅ |") == 10  # 每題紀錄 10 列


def test_main_returns_1_when_a_check_fails(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        FakeOllamaClient,
        "loaded_models",
        lambda self: [LoadedModel(self.model, size_bytes=10, vram_bytes=5, context_length=4096)],
    )
    out = tmp_path / "hw.md"
    argv = ["--model", "fake-qwen", "--runs", "10", "--out", str(out), "--chunks", str(FIXTURE)]
    assert script.main(argv) == 1
    assert "❌ 未通過：模型全部在 GPU" in out.read_text(encoding="utf-8")


def test_default_model_follows_backends():
    args = _load_script().parse_args([])
    assert (args.model, args.runs) == (DEFAULT_OLLAMA_MODEL, 20)


def test_default_chunks_are_real_data():
    assert _load_script().parse_args([]).chunks == ROOT / "data" / "chunks.jsonl"


def test_missing_chunks_returns_2_with_fixture_hint(
    script: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    out = tmp_path / "hw.md"
    code = script.main(["--chunks", str(tmp_path / "nope.jsonl"), "--out", str(out)])
    assert code == 2
    assert "--chunks tests/fixtures/chunks.jsonl" in capsys.readouterr().err
    assert not out.exists()


def test_default_out_is_named_after_model():
    script = _load_script()
    assert script.default_out("qwen3:8b").name == "hardware-qwen3-8b.md"
    assert script.parse_args(["--model", "fake/qwen:1b"]).out.name == "hardware-fake-qwen-1b.md"
    assert script.parse_args(["--out", "x.md"]).out == Path("x.md")
