"""POST /ask：answer_steps 換成假的，不碰檢索與 LLM。"""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from regrag import retrieval as retrieval_module
from regrag.api import app as api_app
from regrag.api.app import MAX_K, MAX_QUERY_CHARS, REQUEST_ID_HEADER, backend_from_env, create_app
from regrag.api.request_log import RequestLog
from regrag.llm import backends
from regrag.llm.ollama import OllamaContextOverflowError, OllamaError, OllamaUnavailableError
from regrag.llm.parsing import LLMOutputError
from regrag.retrieval import rerank
from regrag.schemas import Answer, RetrievalResult

# make_steps／make_client 是 tests/api/conftest.py 的 fixture（不直接 import conftest）
MakeSteps = Callable[..., Any]
MakeClient = Callable[..., TestClient]

REQUEST_ID = re.compile(r"^[0-9a-f]{32}$")


def test_ask_returns_answer_json(make_steps: MakeSteps, make_client: MakeClient) -> None:
    steps = make_steps()
    resp = make_client(steps).post("/ask", json={"query": "成績不及格會怎樣？", "k": 3})

    assert resp.status_code == 200
    body = Answer.model_validate(resp.json())
    assert body.query == "成績不及格會怎樣？"
    assert body.citations[0].chunk_id == "fake-xueze#art1"
    assert steps.calls == [("成績不及格會怎樣？", 3)]


def test_ask_default_k_and_strips_query(make_steps: MakeSteps, make_client: MakeClient) -> None:
    steps = make_steps()
    resp = make_client(steps).post("/ask", json={"query": "  選課  "})

    assert resp.status_code == 200
    assert steps.calls == [("選課", 5)]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "x" * (MAX_QUERY_CHARS + 1)},
        {"query": "選課", "k": 0},
        {"query": "選課", "k": MAX_K + 1},
        {"query": "選課", "backend": "gemini"},
        {"query": "選課", "program": "博士班"},
    ],
)
def test_ask_rejects_bad_request(
    make_steps: MakeSteps, make_client: MakeClient, read_log, body: dict
) -> None:
    steps = make_steps()
    resp = make_client(steps).post("/ask", json=body)

    assert resp.status_code == 422
    assert steps.calls == []
    assert read_log() == []  # 沒進到 handler 的請求不寫 log


@pytest.mark.parametrize(
    ("error", "status", "detail"),
    [
        (LLMOutputError("壞掉的 JSON", "raw"), 502, "模型回答格式有誤，請再試一次"),
        (OllamaUnavailableError("連不上 Ollama"), 503, "模型服務暫時無法使用，請稍後再試"),
        (OllamaError("Ollama 回 HTTP 404"), 500, "模型服務發生錯誤，請通知管理員"),
        (RuntimeError("C:/secret/path 出錯"), 500, "系統發生錯誤，請稍後再試"),
    ],
)
def test_ask_maps_errors_without_leaking_detail(
    make_steps: MakeSteps, make_client: MakeClient, error: Exception, status: int, detail: str
) -> None:
    resp = make_client(make_steps(error)).post("/ask", json={"query": "選課"})

    assert resp.status_code == status
    assert resp.json() == {"detail": detail}
    assert str(error) not in resp.text


def test_context_overflow_is_422_not_503(make_steps: MakeSteps, make_client: MakeClient) -> None:
    """條文太長塞爆 num_ctx 是輸入超出能力，不是模型服務掛了；網頁沒有 k 欄位，不叫使用者調 k。"""
    error = OllamaContextOverflowError("prompt 5707 tokens 超過 num_ctx 4096", 5707)
    resp = make_client(make_steps(error, fail_after_retrieval=True)).post(
        "/ask", json={"query": "選課", "k": 20}
    )

    assert resp.status_code == 422
    assert "換個更具體的問法" in resp.json()["detail"]
    assert "k" not in resp.json()["detail"]
    assert "5707" not in resp.text


def test_every_response_has_request_id(make_steps: MakeSteps, make_client: MakeClient) -> None:
    client = make_client(make_steps())

    ok = client.post("/ask", json={"query": "選課"})
    bad = client.post("/ask", json={"query": ""})

    ids = [ok.headers[REQUEST_ID_HEADER], bad.headers[REQUEST_ID_HEADER]]
    assert all(REQUEST_ID.match(i) for i in ids)
    assert ids[0] != ids[1]


def test_ask_logs_success(make_steps: MakeSteps, make_client: MakeClient, read_log) -> None:
    resp = make_client(make_steps()).post("/ask", json={"query": "選課", "k": 2})

    (record,) = read_log()
    assert record["type"] == "ask"
    assert record["endpoint"] == "/ask"
    assert record["request_id"] == resp.headers[REQUEST_ID_HEADER]
    assert (record["query"], record["k"], record["status"]) == ("選課", 2, 200)
    assert Answer.model_validate(record["answer"]).query == "選課"
    assert record["duration_ms"] >= 0
    assert "error" not in record


def test_ask_logs_error_with_raw_llm_output(
    make_steps: MakeSteps, make_client: MakeClient, read_log, retrieval: RetrievalResult
) -> None:
    """502 時要留下 LLM 原始輸出，之後才能統計是哪種格式錯誤。"""
    error = LLMOutputError("找不到 JSON", "我覺得答案是……")
    make_client(make_steps(error, fail_after_retrieval=True)).post("/ask", json={"query": "選課"})

    (record,) = read_log()
    assert record["status"] == 502
    assert record["error"] == {
        "type": "LLMOutputError",
        "message": "找不到 JSON",
        "raw": "我覺得答案是……",
    }
    assert RetrievalResult.model_validate(record["retrieval"]) == retrieval
    assert "answer" not in record


def test_no_request_log_means_no_files(
    make_steps: MakeSteps, make_client: MakeClient, log_dir: Path
) -> None:
    make_client(make_steps(), with_log=False).post("/ask", json={"query": "選課"})
    assert not log_dir.exists()


def test_healthz(make_steps: MakeSteps, make_client: MakeClient) -> None:
    resp = make_client(make_steps()).get("/healthz")
    assert resp.json() == {"status": "ok"}


def test_static_page_served_without_shadowing_ask(
    make_steps: MakeSteps, make_client: MakeClient, tmp_path: Path
) -> None:
    (tmp_path / "index.html").write_text("<h1>fake-page</h1>", encoding="utf-8")
    client = make_client(make_steps(), static_dir=tmp_path)

    assert "fake-page" in client.get("/").text
    assert client.post("/ask", json={"query": "選課"}).status_code == 200
    assert client.post("/ask/stream", json={"query": "選課"}).status_code == 200


def test_no_static_dir_means_api_only(make_steps: MakeSteps, make_client: MakeClient) -> None:
    assert make_client(make_steps()).get("/").status_code == 404


def test_backend_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(api_app.BACKEND_ENV, raising=False)
    assert backend_from_env() == "ollama"
    monkeypatch.setenv(api_app.BACKEND_ENV, " gemini ")
    assert backend_from_env() == "gemini"
    monkeypatch.setenv(api_app.BACKEND_ENV, "gpt")
    with pytest.raises(ValueError, match="REGRAG_BACKEND"):
        backend_from_env()


def test_default_steps_fn_uses_env_backend(
    monkeypatch: pytest.MonkeyPatch, make_steps: MakeSteps
) -> None:
    fake = make_steps()
    backends: list[str] = []

    def fake_answer_steps(query: str, k: int = 5, backend: str = "ollama", **kwargs):
        backends.append(backend)
        return fake(query, k, **kwargs)

    monkeypatch.setenv(api_app.BACKEND_ENV, "gemini")
    monkeypatch.setattr(api_app.llm, "answer_steps", fake_answer_steps)
    client = TestClient(create_app(static_dir=Path("no-such-dir")))

    assert client.post("/ask", json={"query": "選課", "k": 2}).status_code == 200
    assert fake.calls == [("選課", 2)]
    assert backends == ["gemini"]


def test_fake_steps_is_lazy_like_answer_steps(make_steps: MakeSteps) -> None:
    """防呆：假的 steps 要在第一次取值時才記錄呼叫，和真的 answer_steps 一樣。"""
    steps = make_steps()
    gen = steps("選課", 1)
    assert steps.calls == []
    next(gen)
    assert steps.calls == [("選課", 1)]


def test_ask_never_clarifies_but_passes_program(
    make_steps: MakeSteps, make_client: MakeClient
) -> None:
    """/ask 的回應一定是 Answer：不反問，但使用者選的學制照樣傳下去。"""
    steps = make_steps()
    resp = make_client(steps).post("/ask", json={"query": "學分", "program": "五專部"})

    assert resp.status_code == 200
    assert steps.programs == [("五專部", False)]


@pytest.mark.parametrize(
    ("body", "programs"),
    [
        ({"query": "學分", "default_program": "五專部"}, ["五專部"]),
        ({"query": "學分"}, []),
        # /ask 不反問：說法模糊又對不上記住的學制時，照問題寫的篩
        ({"query": "研究生學分", "default_program": "大學部"}, ["研究所", "碩士在職專班"]),
        # 沒帶任何學制時和 answer() 一樣不篩，即使問題寫了學制
        ({"query": "五專部學分"}, []),
    ],
)
def test_ask_logs_applied_programs(
    make_steps: MakeSteps, make_client: MakeClient, read_log, body: dict, programs: list[str]
) -> None:
    make_client(make_steps()).post("/ask", json=body)

    (record,) = read_log()
    assert record["programs"] == programs


@pytest.mark.parametrize(
    ("enabled", "endpoint", "query", "has_hits", "reranked"),
    [
        (True, "/ask", "選課", True, True),
        (True, "/ask/stream", "選課", True, True),
        (True, "/ask", "選課", False, False),
        (True, "/ask/stream", "研究生學分", True, False),  # 反問學制
        (False, "/ask", "選課", True, False),
    ],
)
def test_ask_logs_whether_reranked(
    monkeypatch: pytest.MonkeyPatch,
    retrieval: RetrievalResult,
    empty_retrieval: RetrievalResult,
    log_dir: Path,
    read_log,
    enabled: bool,
    endpoint: str,
    query: str,
    has_hits: bool,
    reranked: bool,
) -> None:
    """走真的 answer_steps，log 要和 scorer 有沒有被呼叫一致。"""
    calls: list[str] = []

    def scorer(query: str, docs) -> list[float]:
        calls.append(query)
        return [0.0] * len(docs)

    class FakeLLM:
        model = "fake-llm"

        def complete(self, prompt: str) -> str:
            return '{"answer": "應予輔導。", "citations": [1], "refused": false}'

    result = retrieval if has_hits else empty_retrieval
    monkeypatch.setattr(retrieval_module, "search", lambda q, k=10: result)
    monkeypatch.setattr(backends, "make_client", lambda backend: FakeLLM())
    if enabled:
        rerank.set_scorer(scorer)
    app = create_app(static_dir=Path("no-such-dir"), request_log=RequestLog(log_dir))

    assert TestClient(app).post(endpoint, json={"query": query}).status_code == 200

    (record,) = read_log()
    assert record["reranked"] is reranked
    assert bool(calls) is reranked


def test_bad_rerank_switch_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(rerank.RERANK_ENV, "yes")
    with pytest.raises(ValueError, match="REGRAG_RERANK"):
        create_app(static_dir=Path("no-such-dir"))


def test_startup_loads_rerank_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """有開重排時啟動就載入模型，第一個問題不用等。"""
    loads: list[str] = []

    def loader(*, device: str):
        loads.append(device)
        return lambda query, docs: [0.0] * len(docs)

    monkeypatch.setenv(rerank.RERANK_ENV, "1")
    monkeypatch.setattr(rerank, "cuda_available", lambda: True)
    monkeypatch.setattr(rerank, "make_cross_encoder_scorer", loader)
    create_app(static_dir=Path("no-such-dir"))
    assert loads == ["cuda"]
