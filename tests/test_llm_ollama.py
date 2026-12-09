"""OllamaClient 測試。把 urllib.request.urlopen 換成假的，不連網、不需要 Ollama 在跑。"""

import io
import json
import urllib.error
from email.message import Message
from typing import Any

import pytest

from regrag.llm import ollama
from regrag.llm.ollama import (
    OllamaClient,
    OllamaContextOverflowError,
    OllamaError,
    OllamaUnavailableError,
)
from regrag.llm.parsing import LLMOutputError

OK_BODY = {
    "response": '{"answer": "可以。", "citations": [1], "refused": false}',
    "prompt_eval_count": 2500,
    "prompt_eval_duration": 1_500_000_000,
    "eval_count": 300,
    "eval_duration": 10_000_000_000,
    "total_duration": 12_000_000_000,
    "load_duration": 400_000_000,
    "done_reason": "stop",
}


class FakeResponse(io.BytesIO):
    """模仿 urlopen 回傳的物件：可 read()、可當 context manager（BytesIO 本來就可以）。"""


class FakeUrlopen:
    """記下每次請求，回固定內容；raises 不為 None 時改丟這個例外。"""

    def __init__(self) -> None:
        self.body: dict[str, Any] = dict(OK_BODY)
        self.raises: BaseException | None = None
        self.requests: list[Any] = []
        self.timeouts: list[float] = []

    def __call__(self, request: Any, timeout: float) -> FakeResponse:
        self.requests.append(request)
        self.timeouts.append(timeout)
        if self.raises is not None:
            raise self.raises
        return FakeResponse(json.dumps(self.body).encode())

    def sent_json(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].data)


@pytest.fixture
def fake_urlopen(monkeypatch: pytest.MonkeyPatch) -> FakeUrlopen:
    fake = FakeUrlopen()
    monkeypatch.setattr(ollama.urllib.request, "urlopen", fake)
    return fake


def _http_error(code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://fake", code, "err", Message(), io.BytesIO(body))


def test_model_name_kept():
    assert OllamaClient(model="fake-qwen").model == "fake-qwen"


@pytest.mark.parametrize("host", ["localhost:11434", "ftp://x", ""])
def test_host_without_http_scheme_raises(host: str):
    with pytest.raises(ValueError, match="http"):
        OllamaClient(model="fake-qwen", host=host)


def test_posts_to_generate_endpoint(fake_urlopen: FakeUrlopen):
    OllamaClient(model="fake-qwen", host="http://fake-host:1234/").complete("p")
    req = fake_urlopen.requests[0]
    assert req.full_url == "http://fake-host:1234/api/generate"
    assert req.get_method() == "POST"
    assert req.get_header("Content-type") == "application/json"


def test_request_body(fake_urlopen: FakeUrlopen):
    OllamaClient(model="fake-qwen").complete("問題 prompt")
    body = fake_urlopen.sent_json()
    assert body["model"] == "fake-qwen"
    assert body["prompt"] == "問題 prompt"
    assert body["stream"] is False
    assert body["think"] is False  # 門檻表規定關 thinking mode
    assert body["format"] == "json"
    assert body["truncate"] is False  # 超長要報錯，不可默默截掉 prompt 前段
    assert body["options"]["num_ctx"] == ollama.NUM_CTX


def test_timeout_is_set(fake_urlopen: FakeUrlopen):
    OllamaClient(model="fake-qwen").complete("p")
    assert fake_urlopen.timeouts[0] > 0


def test_complete_returns_raw_text(fake_urlopen: FakeUrlopen):
    fake_urlopen.body["response"] = "```json\n{}\n```"  # 原樣交回，清理是 parsing 的事
    assert OllamaClient(model="fake-qwen").complete("p") == "```json\n{}\n```"


def test_missing_response_returns_empty_string(fake_urlopen: FakeUrlopen):
    del fake_urlopen.body["response"]
    assert OllamaClient(model="fake-qwen").complete("p") == ""


def test_complete_with_stats_reports_timings(fake_urlopen: FakeUrlopen):
    result = OllamaClient(model="fake-qwen").complete_with_stats("p")
    assert result.text == OK_BODY["response"]
    assert result.prompt_tokens == 2500
    assert result.prompt_eval_s == pytest.approx(1.5)
    assert result.output_tokens == 300
    assert result.eval_s == pytest.approx(10.0)
    assert result.tokens_per_s == pytest.approx(30.0)
    assert result.load_s == pytest.approx(0.4)
    assert result.total_s == pytest.approx(12.0)


def test_tokens_per_s_zero_when_no_eval_time(fake_urlopen: FakeUrlopen):
    fake_urlopen.body["eval_duration"] = 0
    assert OllamaClient(model="fake-qwen").complete_with_stats("p").tokens_per_s == 0.0


def test_missing_stats_default_to_zero(fake_urlopen: FakeUrlopen):
    fake_urlopen.body = {"response": "{}"}
    result = OllamaClient(model="fake-qwen").complete_with_stats("p")
    assert (result.prompt_tokens, result.output_tokens, result.total_s) == (0, 0, 0.0)


def test_error_field_in_body_raises(fake_urlopen: FakeUrlopen):
    fake_urlopen.body = {"error": "something broke"}
    with pytest.raises(OllamaError, match="something broke"):
        OllamaClient(model="fake-qwen").complete("p")


def test_http_error_includes_server_message(fake_urlopen: FakeUrlopen):
    fake_urlopen.raises = _http_error(404, b'{"error": "model \\"fake-qwen\\" not found"}')
    with pytest.raises(OllamaError, match="404.*not found.*ollama pull fake-qwen") as exc_info:
        OllamaClient(model="fake-qwen").complete("p")
    assert not isinstance(exc_info.value, OllamaUnavailableError)  # 模型沒 pull，重送也沒用


def test_context_overflow_raises_with_prompt_tokens(fake_urlopen: FakeUrlopen):
    # Ollama 0.40 帶 truncate=false 時的實際回應
    fake_urlopen.raises = _http_error(
        400,
        b'{"error":"request (5707 tokens) exceeds the available context size (4096 tokens),'
        b' try increasing it"}',
    )
    with pytest.raises(OllamaContextOverflowError, match="5707 token.*num_ctx 4096") as exc_info:
        OllamaClient(model="fake-qwen").complete("p")
    assert exc_info.value.prompt_tokens == 5707
    assert isinstance(exc_info.value, OllamaError)  # 呼叫端只接 OllamaError 也接得到


def test_context_overflow_without_token_count(fake_urlopen: FakeUrlopen):
    fake_urlopen.raises = _http_error(
        400, b'{"error":"request exceeds the available context size, try increasing it"}'
    )
    with pytest.raises(OllamaContextOverflowError) as exc_info:
        OllamaClient(model="fake-qwen").complete_with_stats("p")
    assert exc_info.value.prompt_tokens is None


def test_other_400_is_plain_ollama_error(fake_urlopen: FakeUrlopen):
    fake_urlopen.raises = _http_error(400, b'{"error":"invalid format"}')
    with pytest.raises(OllamaError) as exc_info:
        OllamaClient(model="fake-qwen").complete("p")
    assert not isinstance(exc_info.value, OllamaContextOverflowError)


def test_http_error_with_non_json_body(fake_urlopen: FakeUrlopen):
    fake_urlopen.raises = _http_error(500, b"Internal Server Error")
    with pytest.raises(OllamaError, match="500.*Internal Server Error"):
        OllamaClient(model="fake-qwen").complete("p")


def test_connection_refused_raises_helpful_error(fake_urlopen: FakeUrlopen):
    fake_urlopen.raises = urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
    with pytest.raises(OllamaUnavailableError, match="連不到 Ollama.*http://localhost:11434"):
        OllamaClient(model="fake-qwen").complete("p")


def test_read_timeout_raises_ollama_error(fake_urlopen: FakeUrlopen):
    fake_urlopen.raises = TimeoutError("timed out")
    with pytest.raises(OllamaUnavailableError, match="逾時"):
        OllamaClient(model="fake-qwen").complete("p")


def test_non_json_body_raises(fake_urlopen: FakeUrlopen, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        ollama.urllib.request, "urlopen", lambda req, timeout: FakeResponse(b"<html>")
    )
    with pytest.raises(OllamaError, match="JSON"):
        OllamaClient(model="fake-qwen").complete("p")


def test_loaded_models_parses_ps(fake_urlopen: FakeUrlopen):
    fake_urlopen.body = {
        "models": [{"name": "fake-qwen", "size": 200, "size_vram": 150, "context_length": 4096}]
    }
    [model] = OllamaClient(model="fake-qwen", host="http://fake-host:1").loaded_models()
    req = fake_urlopen.requests[0]
    assert (req.full_url, req.get_method()) == ("http://fake-host:1/api/ps", "GET")
    assert (model.name, model.size_bytes, model.vram_bytes) == ("fake-qwen", 200, 150)
    assert model.context_length == 4096
    assert model.gpu_fraction == pytest.approx(0.75)


def test_loaded_models_empty(fake_urlopen: FakeUrlopen):
    fake_urlopen.body = {"models": []}
    assert OllamaClient(model="fake-qwen").loaded_models() == []


def test_gpu_fraction_zero_when_size_unknown(fake_urlopen: FakeUrlopen):
    fake_urlopen.body = {"models": [{"name": "fake-qwen"}]}
    [model] = OllamaClient(model="fake-qwen").loaded_models()
    assert (model.gpu_fraction, model.context_length) == (0.0, 0)


def test_server_version(fake_urlopen: FakeUrlopen):
    fake_urlopen.body = {"version": "0.0.0-fake"}
    assert OllamaClient(model="fake-qwen").server_version() == "0.0.0-fake"
    assert fake_urlopen.requests[0].full_url.endswith("/api/version")


def test_done_reason_recorded(fake_urlopen: FakeUrlopen):
    fake_urlopen.body["done_reason"] = "length"
    assert OllamaClient(model="fake-qwen").complete_with_stats("p").done_reason == "length"


def test_truncated_output_raises_with_raw(fake_urlopen: FakeUrlopen):
    # 輸出到長度上限被截斷：裡面可能只是思考到一半的草稿 JSON，不能當答案
    fake_urlopen.body["done_reason"] = "length"
    with pytest.raises(LLMOutputError, match="截斷") as exc_info:
        OllamaClient(model="fake-qwen").complete("p")
    assert exc_info.value.raw == OK_BODY["response"]
