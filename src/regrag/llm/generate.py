"""generate：檢索結果 → prompt → LLM → Answer。"""

import logging
import re
import time
from collections.abc import Collection, Sequence

from regrag.llm.client import LLMClient
from regrag.llm.parsing import LLMOutputError, parse_llm_output
from regrag.llm.prompt import build_prompt
from regrag.llm.references import uncollected_references, with_uncollected_notice
from regrag.schemas import Answer, Chunk, Citation, Hit, RefusalReason, RetrievalResult

logger = logging.getLogger(__name__)

REFUSAL_MESSAGE = "目前收錄的校規中查無相關規定，建議直接洽詢承辦單位。"

# 回答內殘留的 prompt 編號：[3]、[1, 3]、[1，3]、[1、3]
_MARKER = re.compile(r"\[\s*\d+(?:\s*[,，、]\s*\d+)*\s*\]")

# 「之」後面接數字是另一條：「第十九條之一」不是「第十九條」
_NOT_SUB_ARTICLE = r"(?!之[一二三四五六七八九十\d])"


def generate(
    retrieval: RetrievalResult,
    llm: LLMClient,
    started_at: float,
    *,
    include_chapter: bool = True,
    programs: Sequence[str] = (),
    collected_names: Collection[str] | None = None,
) -> Answer:
    """把檢索結果全部交給 LLM 回答，組成通過合約驗證的 Answer。

    取幾筆由 answer() 呼叫 search(k=...) 決定（合約保證 hits 最多 k 筆），這裡不再切。
    問題一律用 retrieval.query（② 原樣回傳呼叫端的查詢），避免 prompt 和 Answer 記的不一致。

    - 沒有任何命中：直接拒答，不呼叫 LLM（refusal_reason="no_hits"）。
    - LLM 回 refused：拒答，忽略它附的引用（refusal_reason="llm_refused"）。
    - 不合法的引用編號丟掉並記 warning；一筆合法引用都沒有 → LLMOutputError。
    - LLM 輸出解析失敗 → LLMOutputError（系統錯誤，不可當成拒答）。

    started_at：answer() 開始時的 time.perf_counter()。合約規定 latency_ms 量 answer() 端到端。
    include_chapter：prompt 是否帶篇章名，給「有無 chapter」的端到端比較用。
    programs：提問者的學制，寫進 prompt；不改 Answer.query。
    collected_names：有收錄的法規名稱；給了就在回答後面註明沒收錄的引用。
    """
    hits = retrieval.hits
    if not hits:
        return _refuse(retrieval, llm.model, started_at, "no_hits")

    prompt = build_prompt(retrieval.query, hits, include_chapter=include_chapter, programs=programs)
    raw = llm.complete(prompt)
    output = parse_llm_output(raw)
    if output.refused:
        return _refuse(retrieval, llm.model, started_at, "llm_refused")

    citations = _resolve_citations(output.citations, hits)
    if not citations:
        raise LLMOutputError("LLM 回答了，但沒有任何合法的引用編號", raw)
    answer_text = _replace_markers(output.answer, hits)
    if collected_names is not None:
        cited = {c.chunk_id for c in citations}
        texts = [h.chunk.text for h in hits if h.chunk.chunk_id in cited]
        names = uncollected_references(answer_text, texts, collected_names)
        answer_text = with_uncollected_notice(answer_text, names)
    return _build_answer(retrieval, llm.model, started_at, answer_text, citations)


def _refuse(
    retrieval: RetrievalResult, model: str, started_at: float, reason: RefusalReason
) -> Answer:
    return _build_answer(retrieval, model, started_at, REFUSAL_MESSAGE, [], reason)


def _build_answer(
    retrieval: RetrievalResult,
    model: str,
    started_at: float,
    text: str,
    citations: list[Citation],
    refusal_reason: RefusalReason | None = None,
) -> Answer:
    """沒有引用就是拒答，和合約「refused 若且唯若 citations 為空」一致。"""
    return Answer(
        query=retrieval.query,
        answer=text,
        citations=citations,
        refused=not citations,
        refusal_reason=refusal_reason,
        model=model,
        retrieval=retrieval,
        latency_ms=(time.perf_counter() - started_at) * 1000,
    )


def _resolve_citations(numbers: list[int], hits: list[Hit]) -> list[Citation]:
    """編號 1..len(hits) 對回 hit.chunk；不合法的丟掉並記錄，重複的只留第一次。"""
    allowed = range(1, len(hits) + 1)
    invalid = [n for n in numbers if n not in allowed]
    if invalid:
        logger.warning("LLM 引用了不合法的編號 %s（合法範圍 1–%d），已丟掉", invalid, len(hits))
    valid = dict.fromkeys(n for n in numbers if n in allowed)
    return [_to_citation(hits[n - 1].chunk) for n in valid]


def _replace_markers(text: str, hits: list[Hit]) -> str:
    """把回答內的 [n] 換成「法規名稱條號」；使用者看不到編號。超出範圍的編號直接刪掉。"""

    def label(match: re.Match[str]) -> str:
        numbers = (int(n) for n in re.findall(r"\d+", match.group()))
        chunks = [hits[n - 1].chunk for n in numbers if 1 <= n <= len(hits)]
        return "、".join(f"{c.doc_title}{c.article_no}" for c in chunks)

    return _MARKER.sub(label, _merge_copied_headers(text, hits))


def _merge_copied_headers(text: str, hits: list[Hit]) -> str:
    """模型常把 prompt 的條文標題抄成「[n] 法規名稱 條號」，併成一份，免得換掉編號後重複。"""
    for number, hit in enumerate(hits, start=1):
        title, article = hit.chunk.doc_title, hit.chunk.article_no
        header = rf"{re.escape(title)}\s*{re.escape(article)}{_NOT_SUB_ARTICLE}"
        text = re.sub(rf"\[\s*{number}\s*\]\s*{header}", f"{title}{article}", text)
    return text


def _to_citation(chunk: Chunk) -> Citation:
    return Citation(
        chunk_id=chunk.chunk_id,
        doc_title=chunk.doc_title,
        article_no=chunk.article_no,
        source_url=chunk.source_url,
    )
