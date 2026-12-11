"""/ask/stream 的 SSE 內容：answer_steps 每交出一步就送一個事件。

事件格式（每個事件一行 data，JSON）：
- retrieval：{"request_id", "retrieval": RetrievalResult, "programs": [這題篩成的學制]}
- answer：   {"request_id", "answer": Answer}
- clarify：  {"request_id", "options": [學制, ...]}；要先問學制，不會再有 answer
- error：    {"request_id", "status", "detail", "retryable"}；status 沿用 /ask 的 HTTP 狀態意義
"""

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from regrag.api.errors import classify
from regrag.llm import Step
from regrag.llm.programs import Clarification
from regrag.schemas import Answer, RetrievalResult

# 沿用 nginx 的慣例：使用者在回答完成前就關掉連線（例如送出了新問題）
CLIENT_CLOSED = 499


@dataclass(frozen=True)
class Outcome:
    """一次請求的結果，交給呼叫端寫 log。"""

    status: int
    answer: Answer | None = None
    retrieval: RetrievalResult | None = None
    clarification: Clarification | None = None
    error: Exception | None = None


def format_sse(event: str, data: Mapping[str, Any]) -> str:
    # json.dumps 不會輸出換行，所以 data 一定只有一行
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_answer(
    steps: Iterator[Step],
    request_id: str,
    on_done: Callable[[Outcome], None],
    programs: Sequence[str] = (),
) -> Iterator[str]:
    """把 steps 轉成 SSE 文字。on_done 剛好被呼叫一次，連線提早關掉也算（status 499）。

    回答送出去之後才算 200：生成中使用者就離開時，LLM 仍會跑完，但那次要記成 499。
    """
    retrieval: RetrievalResult | None = None
    answer: Answer | None = None
    reported = False

    def report(outcome: Outcome) -> None:
        nonlocal reported
        reported = True
        on_done(outcome)

    try:
        for step in steps:
            if isinstance(step, RetrievalResult):
                retrieval = step
                payload = {
                    "request_id": request_id,
                    "retrieval": step.model_dump(mode="json"),
                    "programs": list(programs),
                }
                yield format_sse("retrieval", payload)
            elif isinstance(step, Clarification):
                yield format_sse(
                    "clarify", {"request_id": request_id, "options": list(step.options)}
                )
                report(Outcome(200, retrieval=retrieval, clarification=step))
            else:
                answer = step
                yield format_sse(
                    "answer", {"request_id": request_id, "answer": step.model_dump(mode="json")}
                )
                # 能走到這裡，代表呼叫端在回答送出後又來要下一段，連線還在
                report(Outcome(200, answer=step))
        if not reported:
            raise RuntimeError("answer_steps 沒有交出 Answer 或 Clarification")
    except Exception as exc:
        err = classify(exc)
        report(Outcome(err.status, retrieval=retrieval, error=exc))
        yield format_sse(
            "error",
            {
                "request_id": request_id,
                "status": err.status,
                "detail": err.detail,
                "retryable": err.retryable,
            },
        )
    finally:
        # 走到這裡還沒回報，代表 generator 在中途被關掉（GeneratorExit）
        if not reported:
            report(Outcome(CLIENT_CLOSED, answer=answer, retrieval=retrieval))
