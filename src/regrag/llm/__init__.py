"""③ 生成。對外提供 answer；網頁要分段顯示時用 answer_steps。"""

import os
import time
from collections.abc import Callable, Iterator
from functools import lru_cache

from regrag import ingest, retrieval
from regrag.llm import backends
from regrag.llm.backends import Backend
from regrag.llm.generate import generate
from regrag.llm.programs import (
    Clarification,
    ProgramChoice,
    add_borrowed,
    borrows,
    keep_programs,
    ordered,
    plan_for,
)
from regrag.schemas import Answer, RetrievalResult

Step = RetrievalResult | Answer | Clarification

# 照學制篩選或重排時先多抓這麼多條，篩完才夠 k 條
PROGRAM_POOL_K = 50


@lru_cache(maxsize=4)
def _load_collected_names(chunks_path: str) -> frozenset[str]:
    return ingest.load_collected_names(chunks_path)


def _collected_names() -> frozenset[str]:
    return _load_collected_names(os.environ.get("REGRAG_CHUNKS") or "data/chunks.jsonl")


def answer_steps(
    query: str,
    k: int = 5,
    backend: Backend = "ollama",
    *,
    program: ProgramChoice | None = None,
    clarify: bool = False,
    default_program: ProgramChoice | None = None,
    on_rerank: Callable[[], None] | None = None,
) -> Iterator[Step]:
    """和 answer() 同一套流程，但分兩步交出：先 RetrievalResult，再 Answer 或 Clarification。

    網頁用它在 LLM 生成時先顯示檢索結果。latency_ms 從第一次取值時開始算，
    所以 Answer.latency_ms 仍然是 answer() 端到端的意義（含 search）。
    參數或 client 有問題時，第一次取值就丟例外，不會先做檢索。

    program：使用者為這題選的學制；「全部」照原樣回答。
    default_program：使用者記住的學制，問題裡沒寫學制時用它。
    clarify：問題的說法模糊（例如「研究生」）又對不上 default_program 時，交出
    Clarification（不呼叫 LLM）。預設 False，answer() 的行為和以前一樣。
    篩學制時只留該學制和不分學制的條文，優先順序見 programs.plan_for。
    研究所、碩專另外補上學則寫「比照」大學部的條文。
    retrieval.rerank_enabled() 為 True 時，篩完學制先重排再取前 k 條，最後才補「比照」的條文。
    on_rerank：這題真的重排過才呼叫一次，在交出 RetrievalResult 之前；給 request log 用。
    """
    started_at = time.perf_counter()
    if k < 1:
        raise ValueError(f"k 必須 >= 1，收到 {k}")
    client = backends.make_client(backend)
    plan = plan_for(query, program, clarify, default_program)
    # 反問學制時不會呼叫 LLM，不用重排
    reranking = plan.ask is None and retrieval.rerank_enabled()
    # 模型載入或打分失敗時 rerank_result 會照原順序回傳，所以另外記這題有沒有真的重排
    reranked = False

    def mark_reranked() -> None:
        nonlocal reranked
        reranked = True
        if on_rerank is not None:
            on_rerank()

    def rerank(candidates: RetrievalResult) -> RetrievalResult:
        return retrieval.rerank_result(candidates, k, on_rerank=mark_reranked)

    if plan.filter is None:
        if reranking:
            result = rerank(retrieval.search(plan.search_query, k=max(k, PROGRAM_POOL_K)))
        else:
            result = retrieval.search(plan.search_query, k=k)
    else:
        pool = retrieval.search(plan.search_query, k=max(k, PROGRAM_POOL_K))
        if reranking:
            result = rerank(keep_programs(pool, plan.filter))
        else:
            result = keep_programs(pool, plan.filter, k)
        if borrows(plan.filter):
            same = plan.search_query == query
            plain = pool if same else retrieval.search(query, k=max(k, PROGRAM_POOL_K))
            result = add_borrowed(result, pool, plain, plan.filter, k, reranked=reranked)
    yield result
    if plan.ask is not None:
        yield Clarification(tuple(ordered(plan.ask)))
    else:
        programs = ordered(plan.filter or frozenset())
        yield generate(
            result, client, started_at, programs=programs, collected_names=_collected_names()
        )


def answer(query: str, k: int = 5, backend: Backend = "ollama") -> Answer:
    """檢索 → LLM 回答。latency_ms 從這裡開始算（合約：answer() 端到端）。

    先檢查參數、建 client 再檢索：k 不合法、缺 key、backend 打錯這類錯誤要在檢索前就丟出來。
    """
    *_, last = answer_steps(query, k=k, backend=backend)
    if not isinstance(last, Answer):  # answer_steps 的最後一步一定是 Answer
        raise TypeError(f"answer_steps 最後一步應為 Answer，收到 {type(last).__name__}")
    return last
