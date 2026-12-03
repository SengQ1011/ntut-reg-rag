"""POST /ask/stream：SSE 依序送 retrieval → answer；失敗送 error。"""

import json
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from regrag.api.app import REQUEST_ID_HEADER
from regrag.api.stream import CLIENT_CLOSED, Outcome, format_sse, stream_answer
from regrag.llm.ollama import OllamaContextOverflowError, OllamaError
from regrag.llm.parsing import LLMOutputError
from regrag.schemas import Answer, RetrievalResult

MakeSteps = Callable[..., Any]
MakeClient = Callable[..., TestClient]


def _events(text: str) -> list[tuple[str, dict]]:
    """把 SSE 文字拆成 (event, data)。每個事件只有一行 data。"""
    out = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((fields["event"], json.loads(fields["data"])))
    return out


def test_stream_sends_retrieval_then_answer(
    make_steps: MakeSteps, make_client: MakeClient, retrieval: RetrievalResult
) -> None:
    resp = make_client(make_steps()).post("/ask/stream", json={"query": "選課", "k": 2})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _events(resp.text)
    assert [name for name, _ in events] == ["retrieval", "answer"]
    assert RetrievalResult.model_validate(events[0][1]["retrieval"]) == retrieval
    assert Answer.model_validate(events[1][1]["answer"]).query == "選課"
    request_id = resp.headers[REQUEST_ID_HEADER]
    assert all(data["request_id"] == request_id for _, data in events)


def test_stream_validates_before_streaming(make_steps: MakeSteps, make_client: MakeClient) -> None:
    steps = make_steps()
    resp = make_client(steps).post("/ask/stream", json={"query": "選課", "k": 99})

    assert resp.status_code == 422
    assert resp.headers["content-type"].startswith("application/json")
    assert steps.calls == []


@pytest.mark.parametrize(
    ("error", "fail_after_retrieval", "expected"),
    [
        (
            LLMOutputError("壞掉的 JSON", "raw"),
            True,
            {"status": 502, "detail": "模型回答格式有誤，請再試一次", "retryable": True},
        ),
        (
            OllamaContextOverflowError("prompt 太長", 5000),
            True,
            {
                "status": 422,
                "detail": "相關條文太長，超出模型可讀長度，請換個更具體的問法",
                "retryable": False,
            },
        ),
        (
            OllamaError("連不上 Ollama"),
            False,
            {"status": 503, "detail": "模型服務暫時無法使用，請稍後再試", "retryable": False},
        ),
        (
            RuntimeError("C:/secret/path 出錯"),
            False,
            {"status": 500, "detail": "系統發生錯誤，請稍後再試", "retryable": False},
        ),
    ],
)
def test_stream_errors_become_error_event(
    make_steps: MakeSteps,
    make_client: MakeClient,
    error: Exception,
    fail_after_retrieval: bool,
    expected: dict,
) -> None:
    resp = make_client(make_steps(error, fail_after_retrieval)).post(
        "/ask/stream", json={"query": "選課"}
    )

    assert resp.status_code == 200  # 串流一開始狀態就定了，錯誤放在事件裡
    events = _events(resp.text)
    names = [name for name, _ in events]
    assert names == (["retrieval", "error"] if fail_after_retrieval else ["error"])
    error_data = events[-1][1]
    assert {k: error_data[k] for k in expected} == expected
    assert str(error) not in resp.text


def test_stream_logs_success_and_error(
    make_steps: MakeSteps, make_client: MakeClient, read_log
) -> None:
    make_client(make_steps()).post("/ask/stream", json={"query": "選課"})
    make_client(make_steps(LLMOutputError("壞", "raw!"), True)).post(
        "/ask/stream", json={"query": "休學"}
    )

    ok, bad = read_log()
    assert (ok["endpoint"], ok["status"], ok["query"]) == ("/ask/stream", 200, "選課")
    assert "answer" in ok
    assert (bad["status"], bad["error"]["raw"]) == (502, "raw!")
    assert "retrieval" in bad


def _steps(retrieval: RetrievalResult, answer: Answer):
    yield retrieval
    yield answer


def test_closing_stream_early_logs_client_closed(retrieval: RetrievalResult) -> None:
    """使用者送出新問題時前端會丟掉舊串流；這也要留一筆，才知道那次沒跑完。"""
    outcomes: list[Outcome] = []
    answer = Answer.model_validate(
        {
            "query": "q",
            "answer": "a",
            "citations": [],
            "refused": True,
            "model": "fake-llm",
            "retrieval": retrieval.model_dump(),
            "latency_ms": 1.0,
        }
    )
    events = stream_answer(_steps(retrieval, answer), "rid", outcomes.append)

    first = next(events)
    events.close()

    assert first.startswith("event: retrieval\n")
    assert [o.status for o in outcomes] == [CLIENT_CLOSED]
    assert outcomes[0].retrieval == retrieval


def test_finished_stream_logs_once(retrieval: RetrievalResult) -> None:
    outcomes: list[Outcome] = []
    answer = Answer.model_validate(
        {
            "query": "q",
            "answer": "a",
            "citations": [],
            "refused": True,
            "model": "fake-llm",
            "retrieval": retrieval.model_dump(),
            "latency_ms": 1.0,
        }
    )
    events = stream_answer(_steps(retrieval, answer), "rid", outcomes.append)

    assert len(list(events)) == 2
    events.close()
    assert [o.status for o in outcomes] == [200]


def test_format_sse_is_single_data_line() -> None:
    text = format_sse("answer", {"answer": "第一行\n第二行"})
    assert text == 'event: answer\ndata: {"answer": "第一行\\n第二行"}\n\n'
