"""依 backend 名稱建出 LLMClient。模型名稱從環境變數讀，沒設就用預設值。"""

import os
from typing import Literal

from regrag.llm.client import LLMClient
from regrag.llm.gemini import GeminiClient
from regrag.llm.ollama import DEFAULT_HOST, OllamaClient

Backend = Literal["ollama", "gemini"]

GEMINI_MODEL_ENV = "GEMINI_MODEL"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"

OLLAMA_MODEL_ENV = "OLLAMA_MODEL"
# 8B 連續負載降頻、未過門檻，照 kickoff 改用 4B（docs/decisions/0002）
DEFAULT_OLLAMA_MODEL = "qwen3:4b"
# 不用 Ollama 自己的 OLLAMA_HOST：那是伺服器綁定位址（常是 0.0.0.0、沒有 http://），
# 給 client 用會連錯
OLLAMA_URL_ENV = "OLLAMA_URL"


def make_client(backend: Backend) -> LLMClient:
    if backend == "gemini":
        return GeminiClient(model=_env_or_default(GEMINI_MODEL_ENV, DEFAULT_GEMINI_MODEL))
    if backend == "ollama":
        return OllamaClient(
            model=_env_or_default(OLLAMA_MODEL_ENV, DEFAULT_OLLAMA_MODEL),
            host=_env_or_default(OLLAMA_URL_ENV, DEFAULT_HOST),
        )
    raise ValueError(f"不認識的 backend：{backend!r}（可用：ollama、gemini）")


def _env_or_default(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default
