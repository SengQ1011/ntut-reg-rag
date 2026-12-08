"""例外 → 給使用者看的 HTTP 狀態與訊息。/ask 和 /ask/stream 共用，前端只要處理一套。

訊息是固定文字，不帶例外內容，以免洩漏路徑或設定；細節只進 server log 與 request log。
"""

import logging
from dataclasses import dataclass
from typing import Any

from regrag.llm.ollama import OllamaContextOverflowError, OllamaError, OllamaUnavailableError
from regrag.llm.parsing import LLMOutputError


@dataclass(frozen=True)
class ApiError:
    status: int
    detail: str
    retryable: bool  # 同一題原樣重送有沒有機會成功；前端據此決定要不要顯示「重試」
    log_level: int


def classify(exc: Exception) -> ApiError:
    # 子類別要排在 OllamaError 前面
    if isinstance(exc, OllamaContextOverflowError):
        # 條文太長或 k 太大塞爆 num_ctx：是輸入超出能力，不是服務掛了，所以是 422 而不是 503。
        # 網頁一般模式沒有 k 欄位，所以訊息叫使用者換問法，不叫他調 k
        detail = "相關條文太長，超出模型可讀長度，請換個更具體的問法"
        return ApiError(422, detail, False, logging.WARNING)
    if isinstance(exc, LLMOutputError):
        # 生成有隨機性，重送常常就好
        return ApiError(502, "模型回答格式有誤，請再試一次", True, logging.WARNING)
    if isinstance(exc, OllamaUnavailableError):
        # 服務沒開或逾時，恢復後重送就好
        return ApiError(503, "模型服務暫時無法使用，請稍後再試", True, logging.ERROR)
    if isinstance(exc, OllamaError):
        # 模型沒 pull、Ollama 回報錯誤等：要有人處理，重送也一樣失敗，所以不給重試
        return ApiError(500, "模型服務發生錯誤，請通知管理員", False, logging.ERROR)
    return ApiError(500, "系統發生錯誤，請稍後再試", False, logging.ERROR)


def error_info(exc: Exception) -> dict[str, Any]:
    """寫進 request log 的錯誤內容。LLM 輸出壞掉時附原始輸出，才能統計是哪種格式錯誤。"""
    info: dict[str, Any] = {"type": type(exc).__name__, "message": str(exc)}
    if isinstance(exc, LLMOutputError):
        info["raw"] = exc.raw
    return info
