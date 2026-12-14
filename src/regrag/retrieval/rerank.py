"""重排：正式問答用的 rerank_result()，以及消融變體 RerankRetriever，兩者共用 rerank_hits()。

REGRAG_RERANK=1 且有 CUDA 時 rerank_result() 才重排；search() 一律不重排。
"""

import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from importlib.util import find_spec
from typing import Protocol

from regrag.schemas import Chunk, Hit, RetrievalResult

logger = logging.getLogger(__name__)

# 正式問答的重排開關：1 開啟，0 或沒設關閉
RERANK_ENV = "REGRAG_RERANK"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANK_TOP_N = 20
DEFAULT_RRF_K = 60

RerankScorer = Callable[[str, Sequence[str]], Sequence[float]]


class BaseRetriever(Protocol):
    def search(self, query: str, k: int = 10) -> RetrievalResult: ...


def rerank_doc_text(chunk: Chunk) -> str:
    """組合送給重排模型的條文文字（不修改 chunk.text 原文）。"""
    parts = (chunk.doc_title, chunk.chapter, chunk.text)
    return " ".join(p for p in parts if p)


def _check_params(top_n: int, rrf_k: int | None) -> None:
    if top_n < 1:
        raise ValueError(f"top_n 必須 >= 1，收到 {top_n}")
    if rrf_k is not None and rrf_k < 1:
        raise ValueError(f"rrf_k 必須 >= 1，收到 {rrf_k}")


def rerank_hits(
    query: str,
    hits: Sequence[Hit],
    scorer: RerankScorer,
    *,
    top_n: int = DEFAULT_RERANK_TOP_N,
    rrf_k: int | None = None,
) -> list[Hit]:
    """重排前 top_n 筆，其餘照原順序接在後面，rank 從 1 重新編。

    底層名次以 hits 的位置為準，篩選後 Hit.rank 可以不連續。
    rrf_k 為 None 時只看重排分數，否則融合底層名次與重排名次。
    hits 是空的就回傳空清單，不呼叫 scorer。
    """
    _check_params(top_n, rrf_k)
    if not hits:
        return []
    head, tail = hits[:top_n], hits[top_n:]
    raw_scores = [float(s) for s in scorer(query, [rerank_doc_text(h.chunk) for h in head])]
    if len(raw_scores) != len(head):
        raise ValueError(f"scorer 回傳分數數量（{len(raw_scores)}）與候選數（{len(head)}）不符")

    def by_score(scores: Sequence[float]) -> list[int]:
        # 同分時保留底層檢索的名次
        return sorted(range(len(head)), key=lambda i: (-scores[i], i))

    scores = raw_scores
    if rrf_k is not None:
        rerank_rank = {i: rank for rank, i in enumerate(by_score(raw_scores), start=1)}
        scores = [1.0 / (rrf_k + i + 1) + 1.0 / (rrf_k + rerank_rank[i]) for i in range(len(head))]
    ranked = [(head[i], scores[i]) for i in by_score(scores)]

    # 底層分數的尺度不同，接在後面會比前段高，依 score 排序的工具會讀錯名次
    floor = ranked[-1][1]
    ranked += [(hit, floor - i) for i, hit in enumerate(tail, start=1)]
    return [
        hit.model_copy(update={"score": score, "rank": rank})
        for rank, (hit, score) in enumerate(ranked, start=1)
    ]


class RerankRetriever:
    """在底層檢索器前 top_n 名候選上重排；第 top_n 名之後照底層順序接在後面。

    前 top_n 名的 Hit.score 為重排分數（或 RRF 分數）；第 top_n+1 名之後從前段最低分逐名減 1，
    只表示順序，不是底層分數。整份結果的分數不會隨 rank 上升。
    """

    def __init__(
        self,
        base: BaseRetriever,
        scorer: RerankScorer,
        *,
        top_n: int = DEFAULT_RERANK_TOP_N,
        rrf_k: int | None = None,
    ) -> None:
        _check_params(top_n, rrf_k)
        self.base = base
        self.scorer = scorer
        self.top_n = top_n
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        if k < 1:
            raise ValueError(f"k 必須 >= 1，收到 {k}")
        started = time.perf_counter()
        base_result = self.base.search(query, k=max(k, self.top_n))
        hits = rerank_hits(query, base_result.hits, self.scorer, top_n=self.top_n, rrf_k=self.rrf_k)
        return RetrievalResult(
            query=base_result.query,
            retriever="bm25",
            hits=hits[:k],
            query_terms=base_result.query_terms,
            latency_ms=(time.perf_counter() - started) * 1000,
        )


def cuda_available() -> bool:
    """目前環境能不能用 CUDA 跑重排模型；沒有安裝 rerank extra 時回傳 False。"""
    # 只查有沒有安裝，不 import，啟動才不會變慢
    if find_spec("transformers") is None:
        return False
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def make_cross_encoder_scorer(
    model_name: str = DEFAULT_RERANK_MODEL,
    *,
    max_length: int = 1024,
    batch_size: int = 1,
    device: str = "auto",
) -> RerankScorer:
    """載入 HuggingFace Cross-Encoder 並回傳打分函式。

    device="auto" 時有 CUDA 自動用 fp16，無 CUDA 則用 CPU fp32；載入時印出實際裝置與精度。
    """
    if max_length < 1:
        raise ValueError(f"max_length 必須 >= 1，收到 {max_length}")
    if batch_size < 1:
        raise ValueError(f"batch_size 必須 >= 1，收到 {batch_size}")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"不支援的 device：{device!r}（可用：auto、cpu、cuda）")

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "使用重排模型需要安裝選用套件，請執行 `uv sync --extra rerank` "
            "或 `uv run --extra rerank ...`"
        ) from exc

    cuda_ok = torch.cuda.is_available()
    if device == "cuda" and not cuda_ok:
        raise RuntimeError(
            "指定 device='cuda'，但目前環境找不到可用 CUDA（請確認已安裝 CUDA 版 torch 與驅動）"
        )
    resolved = ("cuda" if cuda_ok else "cpu") if device == "auto" else device
    dtype_name = "fp16" if resolved == "cuda" else "fp32"
    print(f"rerank: model={model_name} device={resolved} dtype={dtype_name}", file=sys.stderr)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model = model.half().to(resolved) if resolved == "cuda" else model.float().to(resolved)
    model.eval()

    @torch.inference_mode()
    def _score(query: str, docs: Sequence[str]) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(docs), batch_size):
            part = list(docs[i : i + batch_size])
            enc = tokenizer(
                [query] * len(part),
                part,
                padding=len(part) > 1,
                truncation="only_second",
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(resolved) for k, v in enc.items()}
            logits = model(**enc).logits.view(-1).float().cpu().tolist()
            scores.extend(float(x) for x in logits)
        return scores

    return _score


_scorer: RerankScorer | None = None
# None 代表還沒讀過開關與 CUDA；模型載入失敗後改成 False，之後不再重排
_enabled: bool | None = None
# 開關和模型分開鎖：載入或打分時，其他請求問 rerank_enabled() 不用等
_enabled_lock = threading.Lock()
# API 用 thread pool 跑請求：模型只能載入一次，tokenizer 也不能同時給多個執行緒用
_model_lock = threading.Lock()


def set_scorer(scorer: RerankScorer | None) -> None:
    """換掉 rerank_result() 的打分函式並開啟重排（測試用）；傳 None 代表下次重新判斷與載入。"""
    global _scorer, _enabled
    with _model_lock:
        _scorer = scorer
    with _enabled_lock:
        _enabled = None if scorer is None else True


def _resolve_enabled() -> bool:
    value = os.environ.get(RERANK_ENV, "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{RERANK_ENV} 不認識：{value!r}（可用：0、1）")
    if value != "1":
        return False
    if cuda_available():
        return True
    logger.warning("%s=1，但沒有可用的 CUDA（或未安裝 rerank extra），不重排", RERANK_ENV)
    return False


def rerank_enabled() -> bool:
    """正式問答實際會不會重排：開關有開、有可用的 CUDA，而且模型沒有載入失敗。

    第一次呼叫時決定，之後只會從 True 變成 False（模型載入失敗）。
    不載入模型；開關關閉時也不 import torch。
    """
    global _enabled
    if _enabled is not None:
        return _enabled
    with _enabled_lock:
        if _enabled is None:
            _enabled = _resolve_enabled()
        return _enabled


def _loaded_scorer() -> RerankScorer | None:
    """回傳打分函式，第一次呼叫時載入模型；呼叫前要先拿 _model_lock。

    載入失敗就關掉重排並回傳 None，之後的請求不再重試（每次重試都要等好幾 GB 的載入）。
    """
    global _scorer, _enabled
    if _scorer is None:
        try:
            _scorer = make_cross_encoder_scorer(device="cuda")
        except Exception:
            logger.exception("重排模型載入失敗，之後都不重排")
            with _enabled_lock:
                _enabled = False
            return None
    return _scorer


def prepare_rerank() -> bool:
    """決定要不要重排，要的話先載入模型，第一個問題才不用等；回傳之後會不會重排。

    API 啟動時呼叫。開關的值打錯時丟 ValueError；模型載入失敗只記 log，之後不重排。
    """
    if not rerank_enabled():
        return False
    with _model_lock:
        return _loaded_scorer() is not None


def rerank_result(
    result: RetrievalResult, k: int = 5, *, on_rerank: Callable[[], None] | None = None
) -> RetrievalResult:
    """重排檢索結果並取前 k 條，用 RRF 融合 BM25 名次與重排名次。

    要篩選的話先篩再傳進來，否則沒重排過的條文會補進前 k 條。
    rerank_enabled() 為 False 或沒有命中時不呼叫模型，照原順序取前 k 條；
    模型載入或打分失敗時也一樣，記 log 但不丟例外。
    on_rerank：真的重排過才呼叫一次。
    第一次重排時載入模型（API 已在啟動時用 prepare_rerank() 載入）。
    latency_ms 維持 search() 的時間，不含重排。
    """
    if k < 1:
        raise ValueError(f"k 必須 >= 1，收到 {k}")
    unranked = result.model_copy(update={"hits": result.hits[:k]})
    if not result.hits or not rerank_enabled():
        return unranked
    with _model_lock:
        scorer = _loaded_scorer()
        if scorer is None:
            return unranked
        try:
            hits = rerank_hits(result.query, result.hits, scorer, rrf_k=DEFAULT_RRF_K)
        except Exception:
            logger.exception("重排失敗，這題照原順序回答")
            return unranked
    if on_rerank is not None:
        on_rerank()
    return result.model_copy(update={"hits": hits[:k]})
