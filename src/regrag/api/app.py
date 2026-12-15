"""③ FastAPI：POST /ask、/ask/stream、/feedback；有 static/ 時順便提供網頁。

啟動：uv run python -m regrag.api
"""

import logging
import os
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Generator, Iterator
from pathlib import Path
from typing import Any, get_args

import anyio
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from regrag import llm, retrieval
from regrag.api.errors import classify, error_info
from regrag.api.feedback import FeedbackRequest
from regrag.api.request_log import RequestLog
from regrag.api.stream import Outcome, Step, stream_answer
from regrag.llm.backends import Backend
from regrag.llm.programs import Clarification, ProgramChoice, applied_programs
from regrag.schemas import Answer, RetrievalResult

logger = logging.getLogger(__name__)

# backend 由伺服器決定，不開放前端選，免得網頁使用者隨意耗用 Gemini 額度
BACKEND_ENV = "REGRAG_BACKEND"
DEFAULT_BACKEND: Backend = "ollama"

MAX_QUERY_CHARS = 500
MAX_K = 20
STATIC_DIR = Path(__file__).parent / "static"
# 每個回應都帶；前端顯示錯誤時一起顯示，回報問題時拿它 grep request log
REQUEST_ID_HEADER = "X-Request-ID"

# (query, k, program, clarify, default_program, on_rerank)
# /ask 不反問（回應一定是 Answer），/ask/stream 會；on_rerank 在這題重排過時被呼叫
StepsFn = Callable[
    [str, int, ProgramChoice | None, bool, ProgramChoice | None, Callable[[], None]],
    Iterator[Step],
]


class ClosingStreamingResponse(StreamingResponse):
    """回應結束時一定關掉同步串流，讓 stream_answer 馬上記下結果，不用等 GC。

    使用者中途離開時 Starlette 只是不再取值，不會關 generator。也不能交給 background：
    ASGI spec 2.4 起斷線改成丟 ClientDisconnect，background 不會執行。
    """

    def __init__(self, content: Generator[str, None, None], **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._events = content

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # 走到這裡時取值的執行緒已經跑完（取消會等它），generator 停在 yield，可以安全關掉。
            # 斷線時這裡多半已被取消，不擋住取消的話 await 會立刻中斷，close 根本沒跑
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(self._events.close)


class AskRequest(BaseModel):
    """POST /ask 與 /ask/stream 的 body。只在 API 層用，不是模組間合約，所以不放 schemas.py。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    k: int = Field(default=5, ge=1, le=MAX_K)
    # 使用者為這題選的學制；「全部」代表各學制都看
    program: ProgramChoice | None = None
    # 使用者記住的學制，問題裡沒寫學制時用它
    default_program: ProgramChoice | None = None


def backend_from_env() -> Backend:
    """讀 REGRAG_BACKEND；沒設用 ollama，打錯直接報錯，不默默換成預設值。"""
    value = os.environ.get(BACKEND_ENV, "").strip() or DEFAULT_BACKEND
    if value not in get_args(Backend):
        raise ValueError(f"{BACKEND_ENV} 不認識：{value!r}（可用：{', '.join(get_args(Backend))}）")
    return value  # type: ignore[return-value]


def _default_steps_fn(backend: Backend) -> StepsFn:
    def run(
        query: str,
        k: int,
        program: ProgramChoice | None,
        clarify: bool,
        default_program: ProgramChoice | None,
        on_rerank: Callable[[], None],
    ) -> Iterator[Step]:
        return llm.answer_steps(
            query,
            k=k,
            backend=backend,
            program=program,
            clarify=clarify,
            default_program=default_program,
            on_rerank=on_rerank,
        )

    return run


def create_app(
    steps_fn: StepsFn | None = None,
    static_dir: Path = STATIC_DIR,
    request_log: RequestLog | None = None,
) -> FastAPI:
    """建 app。測試時傳假的 steps_fn，就不會碰到檢索或 LLM。

    request_log 為 None 時不寫 log（測試預設如此）；正式啟動由 __main__ 傳入。
    """
    backend = None if steps_fn is not None else backend_from_env()
    # 啟動時就判斷並載入模型：開關打錯直接報錯，沒有 CUDA 的提醒也在這時印出，
    # 第一個問題也不用等模型載入
    if steps_fn is None:
        retrieval.prepare_rerank()
    run_steps = steps_fn or _default_steps_fn(backend or DEFAULT_BACKEND)
    app = FastAPI(title="ntut-reg-rag", version="0.1.0")

    @app.middleware("http")
    async def add_request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = uuid.uuid4().hex
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request.state.request_id
        return response

    def log_outcome(
        endpoint: str,
        req: AskRequest,
        request_id: str,
        started: float,
        outcome: Outcome,
        reranked: bool,
    ) -> None:
        if outcome.error is not None:
            err = classify(outcome.error)
            logger.log(
                err.log_level,
                "%s 失敗（%s, request_id=%s）：%s",
                endpoint,
                err.status,
                request_id,
                outcome.error,
                exc_info=outcome.error if err.status == 500 else None,
            )
        if request_log is None:
            return
        record: dict[str, Any] = {
            "type": "ask",
            "request_id": request_id,
            "endpoint": endpoint,
            "query": req.query,
            "k": req.k,
            "program": req.program,
            "default_program": req.default_program,
            # 實際篩的學制當下就記：關鍵字表之後會改，事後重算不一定一樣
            "programs": applied_programs(
                req.query,
                req.program,
                req.default_program,
                clarify=endpoint == "/ask/stream",  # /ask 不反問
            ),
            # 這題實際有沒有重排，由 answer_steps 回報
            "reranked": reranked,
            "status": outcome.status,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        if backend is not None:
            record["backend"] = backend
        if outcome.answer is not None:
            record["answer"] = outcome.answer.model_dump(mode="json")
        elif outcome.retrieval is not None:
            record["retrieval"] = outcome.retrieval.model_dump(mode="json")
        if outcome.clarification is not None:
            record["clarify"] = list(outcome.clarification.options)
        if outcome.error is not None:
            record["error"] = error_info(outcome.error)
        request_log.write(record)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # 用同步 def：answer_steps 會卡住等 LLM，FastAPI 會把它丟到 thread pool 跑
    @app.post("/ask", response_model=Answer)
    def ask(req: AskRequest, request: Request) -> Answer:
        request_id, started = request.state.request_id, time.perf_counter()
        found: RetrievalResult | None = None
        reranked = threading.Event()
        try:
            for step in run_steps(
                req.query, req.k, req.program, False, req.default_program, reranked.set
            ):
                if isinstance(step, RetrievalResult):
                    found = step
                elif isinstance(step, Clarification):
                    raise RuntimeError("/ask 不反問，answer_steps 卻交出 Clarification")
                else:
                    answer = step
                    break
            else:
                raise RuntimeError("answer_steps 沒有交出 Answer")
        except Exception as exc:
            err = classify(exc)
            outcome = Outcome(err.status, retrieval=found, error=exc)
            log_outcome("/ask", req, request_id, started, outcome, reranked.is_set())
            raise HTTPException(err.status, err.detail) from exc
        outcome = Outcome(200, answer=answer)
        log_outcome("/ask", req, request_id, started, outcome, reranked.is_set())
        return answer

    @app.post("/ask/stream")
    def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
        """先送檢索結果，再送回答。參數錯誤（422）在串流開始前就以一般 HTTP 錯誤回傳。"""
        request_id, started = request.state.request_id, time.perf_counter()

        reranked = threading.Event()

        def on_done(outcome: Outcome) -> None:
            log_outcome("/ask/stream", req, request_id, started, outcome, reranked.is_set())

        events = stream_answer(
            run_steps(req.query, req.k, req.program, True, req.default_program, reranked.set),
            request_id,
            on_done,
            programs=applied_programs(req.query, req.program, req.default_program),
        )
        # 同步 iterator 在 thread pool 逐步取值，不會卡住 event loop
        return ClosingStreamingResponse(
            events,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    @app.post("/feedback", status_code=204)
    def feedback(req: FeedbackRequest) -> Response:
        if request_log is not None:
            request_log.write({"type": "feedback", **req.model_dump()})
        return Response(status_code=204)

    # 網頁放在 static/；還沒 build 網頁時只提供 API。要掛在所有路由之後，才不會蓋掉 API
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

    return app
