"""POST /ask：answer_fn 換成假的，不碰檢索與 LLM。"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from regrag.api import app as api_app
from regrag.api.app import MAX_K, MAX_QUERY_CHARS, backend_from_env, create_app
from regrag.llm.ollama import OllamaError
from regrag.llm.parsing import LLMOutputError
from regrag.schemas import Answer, Citation, RetrievalResult


def _answer(retrieval: RetrievalResult, query: str) -> Answer:
    hit = retrieval.hits[0]
    return Answer(
        query=query,
        answer="應予輔導。",
        citations=[
            Citation(
                chunk_id=hit.chunk_id,
                doc_title=hit.chunk.doc_title,
                article_no=hit.chunk.article_no,
                source_url=hit.chunk.source_url,
            )
        ],
        refused=False,
        model="fake-llm",
        retrieval=retrieval,
        latency_ms=12.0,
    )


class FakeAnswer:
    """記下被怎麼呼叫；給 error 就丟例外。"""

    def __init__(self, retrieval: RetrievalResult, error: Exception | None = None) -> None:
        self.retrieval = retrieval
        self.error = error
        self.calls: list[tuple[str, int]] = []

    def __call__(self, query: str, k: int) -> Answer:
        self.calls.append((query, k))
        if self.error is not None:
            raise self.error
        return _answer(self.retrieval, query)


def _client(fake: FakeAnswer, static_dir: Path | None = None) -> TestClient:
    app = create_app(answer_fn=fake, static_dir=static_dir or Path("no-such-dir"))
    return TestClient(app, raise_server_exceptions=False)


def test_ask_returns_answer_json(retrieval: RetrievalResult) -> None:
    fake = FakeAnswer(retrieval)
    resp = _client(fake).post("/ask", json={"query": "成績不及格會怎樣？", "k": 3})

    assert resp.status_code == 200
    body = Answer.model_validate(resp.json())
    assert body.query == "成績不及格會怎樣？"
    assert body.citations[0].chunk_id == "fake-xueze#art1"
    assert fake.calls == [("成績不及格會怎樣？", 3)]


def test_ask_default_k_and_strips_query(retrieval: RetrievalResult) -> None:
    fake = FakeAnswer(retrieval)
    resp = _client(fake).post("/ask", json={"query": "  選課  "})

    assert resp.status_code == 200
    assert fake.calls == [("選課", 5)]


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
    ],
)
def test_ask_rejects_bad_request(retrieval: RetrievalResult, body: dict) -> None:
    fake = FakeAnswer(retrieval)
    resp = _client(fake).post("/ask", json=body)

    assert resp.status_code == 422
    assert fake.calls == []


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (LLMOutputError("壞掉的 JSON", "raw"), 502),
        (OllamaError("連不上 Ollama"), 503),
        (RuntimeError("C:/secret/path 出錯"), 500),
    ],
)
def test_ask_maps_errors_without_leaking_detail(
    retrieval: RetrievalResult, error: Exception, status: int
) -> None:
    resp = _client(FakeAnswer(retrieval, error)).post("/ask", json={"query": "選課"})

    assert resp.status_code == status
    assert str(error) not in resp.text


def test_healthz(retrieval: RetrievalResult) -> None:
    resp = _client(FakeAnswer(retrieval)).get("/healthz")
    assert resp.json() == {"status": "ok"}


def test_static_page_served_without_shadowing_ask(
    retrieval: RetrievalResult, tmp_path: Path
) -> None:
    (tmp_path / "index.html").write_text("<h1>fake-page</h1>", encoding="utf-8")
    client = _client(FakeAnswer(retrieval), static_dir=tmp_path)

    assert "fake-page" in client.get("/").text
    assert client.post("/ask", json={"query": "選課"}).status_code == 200


def test_no_static_dir_means_api_only(retrieval: RetrievalResult) -> None:
    assert _client(FakeAnswer(retrieval)).get("/").status_code == 404


def test_backend_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(api_app.BACKEND_ENV, raising=False)
    assert backend_from_env() == "ollama"
    monkeypatch.setenv(api_app.BACKEND_ENV, " gemini ")
    assert backend_from_env() == "gemini"
    monkeypatch.setenv(api_app.BACKEND_ENV, "gpt")
    with pytest.raises(ValueError, match="REGRAG_BACKEND"):
        backend_from_env()


def test_default_answer_fn_uses_env_backend(
    monkeypatch: pytest.MonkeyPatch, retrieval: RetrievalResult
) -> None:
    calls: list[tuple[str, int, str]] = []

    def fake_llm_answer(query: str, k: int = 5, backend: str = "ollama") -> Answer:
        calls.append((query, k, backend))
        return _answer(retrieval, query)

    monkeypatch.setenv(api_app.BACKEND_ENV, "gemini")
    monkeypatch.setattr(api_app.llm, "answer", fake_llm_answer)
    client = TestClient(create_app(static_dir=Path("no-such-dir")))

    assert client.post("/ask", json={"query": "選課", "k": 2}).status_code == 200
    assert calls == [("選課", 2, "gemini")]
