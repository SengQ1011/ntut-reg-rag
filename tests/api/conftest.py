"""API 測試共用：假的 answer_steps，不碰檢索與 LLM；log 寫到 tmp_path。"""

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from regrag.api.app import create_app
from regrag.api.request_log import RequestLog
from regrag.llm import Step
from regrag.llm.programs import Clarification, ProgramChoice
from regrag.schemas import Answer, Citation, RetrievalResult


def build_answer(retrieval: RetrievalResult, query: str, refused: bool = False) -> Answer:
    """API 測試唯一建 Answer 的地方：合約（schemas.Answer）改了只要改這裡。

    refused=True 給拒答（無引用、有原因）；預設給有引用的正常回答。
    """
    if refused:
        return Answer(
            query=query,
            answer="無法回答。",
            citations=[],
            refused=True,
            refusal_reason="llm_refused",
            model="fake-llm",
            retrieval=retrieval,
            latency_ms=12.0,
        )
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


class FakeSteps:
    """假的 answer_steps：記下被怎麼呼叫。

    error 給了就丟：fail_after_retrieval=False 時一開始就丟（例如連不上模型），
    True 時先交出檢索結果再丟（例如 LLM 輸出壞掉）。
    clarification 給了，而且呼叫端要求反問時，交出它代替回答。
    calls 記 (query, k)；學制與要不要反問另外記在 programs，記住的學制記在 defaults。
    """

    def __init__(
        self,
        retrieval: RetrievalResult,
        error: Exception | None = None,
        fail_after_retrieval: bool = False,
        clarification: Clarification | None = None,
    ) -> None:
        self.retrieval = retrieval
        self.error = error
        self.fail_after_retrieval = fail_after_retrieval
        self.clarification = clarification
        self.calls: list[tuple[str, int]] = []
        self.programs: list[tuple[ProgramChoice | None, bool]] = []
        self.defaults: list[ProgramChoice | None] = []

    def __call__(
        self,
        query: str,
        k: int,
        program: ProgramChoice | None = None,
        clarify: bool = False,
        default_program: ProgramChoice | None = None,
        on_rerank: Callable[[], None] | None = None,
    ) -> Iterator[Step]:
        self.calls.append((query, k))
        self.defaults.append(default_program)
        self.programs.append((program, clarify))
        if self.error is not None and not self.fail_after_retrieval:
            raise self.error
        yield self.retrieval
        if self.error is not None:
            raise self.error
        if clarify and self.clarification is not None:
            yield self.clarification
            return
        yield build_answer(self.retrieval, query)


MakeSteps = Callable[..., FakeSteps]
MakeAnswer = Callable[..., Answer]
MakeClient = Callable[..., TestClient]


@pytest.fixture
def make_answer(retrieval: RetrievalResult) -> MakeAnswer:
    def _make(query: str = "q", refused: bool = False) -> Answer:
        return build_answer(retrieval, query, refused)

    return _make


@pytest.fixture
def make_steps(retrieval: RetrievalResult) -> MakeSteps:
    def _make(
        error: Exception | None = None,
        fail_after_retrieval: bool = False,
        clarification: Clarification | None = None,
    ) -> FakeSteps:
        return FakeSteps(retrieval, error, fail_after_retrieval, clarification)

    return _make


@pytest.fixture
def log_dir(tmp_path: Path) -> Path:
    return tmp_path / "logs"


@pytest.fixture
def make_client(log_dir: Path) -> MakeClient:
    def _make(
        steps: FakeSteps, static_dir: Path | None = None, with_log: bool = True
    ) -> TestClient:
        app = create_app(
            steps_fn=steps,
            static_dir=static_dir or Path("no-such-dir"),
            request_log=RequestLog(log_dir) if with_log else None,
        )
        return TestClient(app, raise_server_exceptions=False)

    return _make


@pytest.fixture
def read_log(log_dir: Path) -> Callable[[], list[dict]]:
    """讀出目前所有 log 行（所有日期的檔案）。"""

    def _read() -> list[dict]:
        return [
            json.loads(line)
            for path in sorted(log_dir.glob("requests-*.jsonl"))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    return _read
