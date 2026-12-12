"""POST /ask/stream：SSE 依序送 retrieval → answer；失敗送 error。"""

import asyncio
import contextlib
import json
import threading
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from regrag.api import app as app_module
from regrag.api.app import REQUEST_ID_HEADER, create_app
from regrag.api.request_log import RequestLog
from regrag.api.stream import CLIENT_CLOSED, Outcome, format_sse, stream_answer
from regrag.llm.ollama import OllamaContextOverflowError, OllamaError, OllamaUnavailableError
from regrag.llm.parsing import LLMOutputError
from regrag.llm.programs import Clarification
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
            OllamaUnavailableError("連不上 Ollama"),
            False,
            {"status": 503, "detail": "模型服務暫時無法使用，請稍後再試", "retryable": True},
        ),
        (
            OllamaError("Ollama 回 HTTP 404：model not found"),
            False,
            {"status": 500, "detail": "模型服務發生錯誤，請通知管理員", "retryable": False},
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


@pytest.fixture
def answer(make_answer: Callable[..., Answer]) -> Answer:
    return make_answer(refused=True)


def test_answer_not_delivered_logs_client_closed(
    retrieval: RetrievalResult, answer: Answer
) -> None:
    """生成中使用者離開：LLM 照樣跑完，但回答沒送到，不能記成 200。"""
    outcomes: list[Outcome] = []
    events = stream_answer(_steps(retrieval, answer), "rid", outcomes.append)

    next(events)
    assert next(events).startswith("event: answer\n")
    events.close()  # 回答還沒送出去連線就斷了

    assert [o.status for o in outcomes] == [CLIENT_CLOSED]
    assert outcomes[0].answer == answer  # 留著，才知道生出了什麼卻沒送到


# 2.3 是現在的 uvicorn：斷線由 receive 收到 http.disconnect 得知。
# 2.4 起改成 send 丟 OSError、Starlette 轉成 ClientDisconnect，回應的 background 不會執行；
# 兩條路都要測，升級 uvicorn 後才不會悄悄退回等 GC 才記 499
@pytest.mark.parametrize("reranked", [True, False])
@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_client_leaving_while_generating_logs_client_closed(
    spec_version: str,
    reranked: bool,
    retrieval: RetrievalResult,
    answer: Answer,
    log_dir,
    read_log,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """走過整個 app（含 middleware）：收到檢索結果就斷線，LLM 跑完後要馬上記 499，不能記 200。"""
    client_left = threading.Event()
    # 實際的 uvicorn 斷線後，串流還會被別處拿著，要等 GC 才回收；這裡也拿著，才不會靠回收碰巧關掉
    held = []

    def holding(*args, **kwargs):
        events = stream_answer(*args, **kwargs)
        held.append(events)
        return events

    monkeypatch.setattr(app_module, "stream_answer", holding)

    def steps(
        query: str, k: int, program: str | None, clarify: bool, default: str | None, on_rerank
    ):
        if reranked:
            on_rerank()
        yield retrieval
        client_left.wait(timeout=5)  # 模擬 LLM 還在跑的時候使用者離開
        yield answer

    app = create_app(steps_fn=steps, request_log=RequestLog(log_dir))
    body = json.dumps({"query": "選課"}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/ask/stream",
        "raw_path": b"/ask/stream",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 80),
    }

    async def run() -> None:
        sent_retrieval = asyncio.Event()
        requested = False

        async def receive() -> dict:
            nonlocal requested
            if not requested:
                requested = True
                return {"type": "http.request", "body": body, "more_body": False}
            await sent_retrieval.wait()
            client_left.set()
            return {"type": "http.disconnect"}

        async def send(message: dict) -> None:
            if client_left.is_set() and spec_version == "2.4":
                raise OSError("client disconnected")
            if b"event: retrieval" in message.get("body", b""):
                sent_retrieval.set()
                if spec_version == "2.4":
                    client_left.set()  # 2.4 不會再呼叫 receive，在這裡讓使用者離開

        # 2.4 斷線會往外丟（經過 middleware 是 OSError，沒經過是 ClientDisconnect），uvicorn 會接住
        with contextlib.suppress(OSError, ClientDisconnect):
            await app(scope, receive, send)

    asyncio.run(run())
    assert held  # 確定走的是 /ask/stream
    (record,) = read_log()
    assert record["status"] == CLIENT_CLOSED
    assert record["reranked"] is reranked
    assert "answer" in record  # 生出了什麼卻沒送到，也留著


def test_closing_stream_early_logs_client_closed(
    retrieval: RetrievalResult, answer: Answer
) -> None:
    """使用者送出新問題時前端會丟掉舊串流；這也要留一筆，才知道那次沒跑完。"""
    outcomes: list[Outcome] = []
    events = stream_answer(_steps(retrieval, answer), "rid", outcomes.append)

    first = next(events)
    events.close()

    assert first.startswith("event: retrieval\n")
    assert [o.status for o in outcomes] == [CLIENT_CLOSED]
    assert outcomes[0].retrieval == retrieval


def test_finished_stream_logs_once(retrieval: RetrievalResult, answer: Answer) -> None:
    outcomes: list[Outcome] = []
    events = stream_answer(_steps(retrieval, answer), "rid", outcomes.append)

    assert len(list(events)) == 2
    events.close()
    assert [o.status for o in outcomes] == [200]


def test_format_sse_is_single_data_line() -> None:
    text = format_sse("answer", {"answer": "第一行\n第二行"})
    assert text == 'event: answer\ndata: {"answer": "第一行\\n第二行"}\n\n'


def test_stream_sends_clarify_instead_of_answer(
    make_steps: MakeSteps, make_client: MakeClient, read_log
) -> None:
    steps = make_steps(clarification=Clarification(("大學部", "研究所")))
    resp = make_client(steps).post("/ask/stream", json={"query": "最多修幾學分？"})

    events = _events(resp.text)
    assert [name for name, _ in events] == ["retrieval", "clarify"]
    assert events[1][1] == {
        "request_id": resp.headers[REQUEST_ID_HEADER],
        "options": ["大學部", "研究所"],
    }
    assert steps.programs == [(None, True)]  # 網頁要反問
    (record,) = read_log()
    assert (record["status"], record["clarify"], record["program"]) == (
        200,
        ["大學部", "研究所"],
        None,
    )
    assert "retrieval" in record


def test_stream_passes_chosen_program(make_steps: MakeSteps, make_client: MakeClient) -> None:
    steps = make_steps(clarification=Clarification(("大學部",)))
    resp = make_client(steps).post("/ask/stream", json={"query": "學分", "program": "大學部"})

    assert resp.status_code == 200
    assert steps.programs == [("大學部", True)]


def test_stream_passes_default_program_and_reports_what_applied(
    make_steps: MakeSteps, make_client: MakeClient, read_log
) -> None:
    steps = make_steps()
    resp = make_client(steps).post(
        "/ask/stream", json={"query": "學分", "default_program": "五專部"}
    )

    assert steps.defaults == ["五專部"]
    assert _events(resp.text)[0][1]["programs"] == ["五專部"]
    (record,) = read_log()
    assert record["default_program"] == "五專部"


@pytest.mark.parametrize(
    ("body", "programs"),
    [
        ({"query": "學分", "default_program": "五專部"}, ["五專部"]),
        ({"query": "五專部學分"}, ["五專部"]),
        ({"query": "研究生學分", "default_program": "大學部"}, []),  # 要先問，沒有篩
    ],
)
def test_stream_logs_the_programs_it_reports(
    make_steps: MakeSteps, make_client: MakeClient, read_log, body: dict, programs: list[str]
) -> None:
    resp = make_client(make_steps()).post("/ask/stream", json=body)

    assert _events(resp.text)[0][1].get("programs", []) == programs
    (record,) = read_log()
    assert record["programs"] == programs
