"""③ FastAPI：POST /ask 回傳 Answer JSON；有 static/ 時順便提供網頁。

啟動：uv run python -m regrag.api（或 uv run uvicorn regrag.api.app:app）
"""

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import get_args

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from regrag import llm
from regrag.llm.backends import Backend
from regrag.llm.ollama import OllamaError
from regrag.llm.parsing import LLMOutputError
from regrag.schemas import Answer

logger = logging.getLogger(__name__)

# backend 由伺服器決定，不開放前端選，免得網頁使用者隨意耗用 Gemini 額度
BACKEND_ENV = "REGRAG_BACKEND"
DEFAULT_BACKEND: Backend = "ollama"

MAX_QUERY_CHARS = 500
MAX_K = 20
STATIC_DIR = Path(__file__).parent / "static"

AnswerFn = Callable[[str, int], Answer]


class AskRequest(BaseModel):
    """POST /ask 的 body。只在 API 層用，不是模組間合約，所以不放 schemas.py。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    k: int = Field(default=5, ge=1, le=MAX_K)


def backend_from_env() -> Backend:
    """讀 REGRAG_BACKEND；沒設用 ollama，打錯直接報錯，不默默換成預設值。"""
    value = os.environ.get(BACKEND_ENV, "").strip() or DEFAULT_BACKEND
    if value not in get_args(Backend):
        raise ValueError(f"{BACKEND_ENV} 不認識：{value!r}（可用：{', '.join(get_args(Backend))}）")
    return value  # type: ignore[return-value]


def _default_answer_fn() -> AnswerFn:
    backend = backend_from_env()

    def run(query: str, k: int) -> Answer:
        return llm.answer(query, k=k, backend=backend)

    return run


def create_app(answer_fn: AnswerFn | None = None, static_dir: Path = STATIC_DIR) -> FastAPI:
    """建 app。測試時傳假的 answer_fn，就不會碰到檢索或 LLM。"""
    run_answer = answer_fn or _default_answer_fn()
    app = FastAPI(title="ntut-reg-rag", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # 用同步 def：answer() 會卡住等 LLM，FastAPI 會把它丟到 thread pool 跑
    @app.post("/ask", response_model=Answer)
    def ask(req: AskRequest) -> Answer:
        try:
            return run_answer(req.query, req.k)
        except LLMOutputError as e:
            logger.warning("LLM 輸出無法解析：%s", e)
            raise HTTPException(502, "模型回答格式有誤，請再試一次") from e
        except OllamaError as e:
            logger.error("Ollama 呼叫失敗：%s", e)
            raise HTTPException(503, "模型服務暫時無法使用，請稍後再試") from e
        except Exception as e:
            # 細節只寫進 log，不回給使用者，以免洩漏路徑或設定
            logger.exception("/ask 發生未預期錯誤")
            raise HTTPException(500, "系統發生錯誤，請稍後再試") from e

    # 網頁放在 static/；還沒做網頁時只提供 API。要掛在所有路由之後，才不會蓋掉 /ask
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

    return app
