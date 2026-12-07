"""③ 生成。對外提供 answer；網頁要分段顯示時用 answer_steps。"""

import time
from collections.abc import Iterator

from regrag import retrieval
from regrag.llm import backends
from regrag.llm.backends import Backend
from regrag.llm.generate import generate
from regrag.schemas import Answer, RetrievalResult

Step = RetrievalResult | Answer


def answer_steps(query: str, k: int = 5, backend: Backend = "ollama") -> Iterator[Step]:
    """和 answer() 同一套流程，但分兩步交出：先 RetrievalResult，再 Answer。

    網頁用它在 LLM 生成時先顯示檢索結果。latency_ms 從第一次取值時開始算，
    所以 Answer.latency_ms 仍然是 answer() 端到端的意義（含 search）。
    參數或 client 有問題時，第一次取值就丟例外，不會先做檢索。
    """
    started_at = time.perf_counter()
    if k < 1:
        raise ValueError(f"k 必須 >= 1，收到 {k}")
    client = backends.make_client(backend)
    result = retrieval.search(query, k=k)
    yield result
    yield generate(result, client, started_at)


def answer(query: str, k: int = 5, backend: Backend = "ollama") -> Answer:
    """檢索 → LLM 回答。latency_ms 從這裡開始算（合約：answer() 端到端）。

    先檢查參數、建 client 再檢索：k 不合法、缺 key、backend 打錯這類錯誤要在檢索前就丟出來。
    """
    *_, last = answer_steps(query, k=k, backend=backend)
    if not isinstance(last, Answer):  # answer_steps 的最後一步一定是 Answer
        raise TypeError(f"answer_steps 最後一步應為 Answer，收到 {type(last).__name__}")
    return last
