"""重排檢索器（opt-in 消融變體，不改變預設 search() 行為）。"""

import sys
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from regrag.schemas import Chunk, Hit, RetrievalResult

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
        if top_n < 1:
            raise ValueError(f"top_n 必須 >= 1，收到 {top_n}")
        if rrf_k is not None and rrf_k < 1:
            raise ValueError(f"rrf_k 必須 >= 1，收到 {rrf_k}")
        self.base = base
        self.scorer = scorer
        self.top_n = top_n
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        if k < 1:
            raise ValueError(f"k 必須 >= 1，收到 {k}")
        started = time.perf_counter()
        base_result = self.base.search(query, k=max(k, self.top_n))
        if not base_result.hits:
            return RetrievalResult(
                query=base_result.query,
                retriever="bm25",
                hits=[],
                query_terms=base_result.query_terms,
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        head = base_result.hits[: self.top_n]
        tail = base_result.hits[self.top_n :]
        docs = [rerank_doc_text(h.chunk) for h in head]
        raw_scores = [float(s) for s in self.scorer(query, docs)]
        if len(raw_scores) != len(head):
            raise ValueError(f"scorer 回傳分數數量（{len(raw_scores)}）與候選數（{len(head)}）不符")

        # 同分時保留底層檢索原本名次（orig_idx 較小者優先）
        scored_head = sorted(
            enumerate(zip(head, raw_scores, strict=True)),
            key=lambda item: (-item[1][1], item[0]),
        )

        if self.rrf_k is None:
            reranked_head = [
                hit.model_copy(update={"score": score}) for _, (hit, score) in scored_head
            ]
        else:
            rerank_rank = {orig_idx: pos for pos, (orig_idx, _) in enumerate(scored_head, start=1)}
            rrf_k = self.rrf_k

            def _rrf_score(orig_idx: int) -> float:
                return 1.0 / (rrf_k + orig_idx + 1) + 1.0 / (rrf_k + rerank_rank[orig_idx])

            fused = sorted(
                enumerate(head),
                key=lambda item: (-_rrf_score(item[0]), item[0]),
            )
            reranked_head = [
                hit.model_copy(update={"score": _rrf_score(orig_idx)}) for orig_idx, hit in fused
            ]

        # 底層分數的尺度不同，接在後面會比前段高，依 score 排序的工具會讀錯名次
        floor = reranked_head[-1].score
        tail = [hit.model_copy(update={"score": floor - i}) for i, hit in enumerate(tail, start=1)]

        combined: list[Hit] = [
            hit.model_copy(update={"rank": rank})
            for rank, hit in enumerate((*reranked_head, *tail)[:k], start=1)
        ]
        return RetrievalResult(
            query=base_result.query,
            retriever="bm25",
            hits=combined,
            query_terms=base_result.query_terms,
            latency_ms=(time.perf_counter() - started) * 1000,
        )


def cuda_available() -> bool:
    """目前環境能不能用 CUDA 跑重排模型；沒有安裝 torch 時回傳 False。"""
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
