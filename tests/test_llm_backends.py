"""make_client：依 backend 建 client，模型名稱從環境變數讀。不連網。"""

import pytest

from regrag.llm import backends
from regrag.llm.backends import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    GEMINI_MODEL_ENV,
    OLLAMA_MODEL_ENV,
    OLLAMA_URL_ENV,
    make_client,
)
from regrag.llm.ollama import DEFAULT_HOST


class FakeGeminiClient:
    def __init__(self, model: str) -> None:
        self.model = model


class FakeOllamaClient:
    def __init__(self, model: str, *, host: str) -> None:
        self.model = model
        self.host = host


@pytest.fixture(autouse=True)
def fake_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends, "GeminiClient", FakeGeminiClient)
    monkeypatch.setattr(backends, "OllamaClient", FakeOllamaClient)


def test_gemini_model_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(GEMINI_MODEL_ENV, "fake-gemini-x")
    client = make_client("gemini")
    assert isinstance(client, FakeGeminiClient)
    assert client.model == "fake-gemini-x"


@pytest.mark.parametrize("value", [None, "", "   "])
def test_gemini_model_defaults_when_unset(monkeypatch: pytest.MonkeyPatch, value: str | None):
    if value is None:
        monkeypatch.delenv(GEMINI_MODEL_ENV, raising=False)
    else:
        monkeypatch.setenv(GEMINI_MODEL_ENV, value)
    assert make_client("gemini").model == DEFAULT_GEMINI_MODEL


def test_gemini_model_env_is_stripped(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(GEMINI_MODEL_ENV, "  fake-gemini-x \n")
    assert make_client("gemini").model == "fake-gemini-x"


def test_ollama_model_and_url_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(OLLAMA_MODEL_ENV, " fake-qwen-x ")
    monkeypatch.setenv(OLLAMA_URL_ENV, "http://fake-host:1234")
    client = make_client("ollama")
    assert isinstance(client, FakeOllamaClient)
    assert (client.model, client.host) == ("fake-qwen-x", "http://fake-host:1234")


def test_default_ollama_model_is_8b():
    # docs/decisions/0002：乾淨條件下 8B 七項門檻全過，照 kickoff 用 8B
    assert DEFAULT_OLLAMA_MODEL == "qwen3:8b"


def test_ollama_defaults_when_unset(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(OLLAMA_MODEL_ENV, raising=False)
    monkeypatch.setenv(OLLAMA_URL_ENV, "  ")
    client = make_client("ollama")
    assert (client.model, client.host) == (DEFAULT_OLLAMA_MODEL, DEFAULT_HOST)


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="backend"):
        make_client("openai")  # type: ignore[arg-type]
