"""② 斷詞、倒排索引、BM25 與 search()。全部自己寫，不依賴外部檢索套件。

斷詞只產生建索引／查詢用的詞，不會改動 Chunk.text。
- bigram_tokenize：正式用。漢字切成單字 + 相鄰兩字（unigram + bigram），不需詞典。
- char_tokenize：baseline，漢字只切單字。
英文字母、數字各自連續一段當一個詞（"toeic550" → toeic、550）。

BM25（Okapi）：
score(D, Q) = Σ_{q ∈ Q} idf(q) · tf(q,D)·(k1+1) / (tf(q,D) + k1·(1 − b + b·|D|/avgdl))
IDF 用 ln((N − df + 0.5)/(df + 0.5) + 1)：恆為正，不會像課本 Robertson IDF
在 df > N/2 時變負數而需要另設下限。查詢詞重複出現時每次都算。

另提供 5 種詞法檢索變體：ParagraphMaxPRetriever（依換行拆項取最高項分數）、
RRFRetriever（以 Reciprocal Rank Fusion 融合多個檢索器排名）、
BM25FRetriever（各欄位分開正規化後合併計分）、PRFRetriever（偽相關回饋）、
FoldRetriever（同文降到尾端），以及查詢端 unigram_weight 降權。
"""

import logging
import math
import os
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from regrag.ingest import coverage_problems, load_chunks, load_expansion_records
from regrag.schemas import Chunk, Hit, QueryTerm, RetrievalResult

logger = logging.getLogger(__name__)

K1 = 1.5
# b：長度正規化強度（0 = 不管長度，1 = 完全依長度打折）。校規裡真正回答問題的條文通常比平均長，
# b 太高會讓這些長條文吃虧，所以調低長度懲罰。依 dev set 掃描 b 與 k1：不論 k1，b 越低越好且
# 趨勢連續，取 0.3（避開掃描下限 0.2）。具體數字見 PR #29，dev set 改版後會變，不寫在這裡。
B = 0.3
# 指定 chunks 檔的環境變數；沒設就用 load_chunks() 的預設路徑（data/chunks.jsonl）
CHUNKS_ENV = "REGRAG_CHUNKS"
# 建好的索引放哪個資料夾（scripts/build_index.py 寫入；不進 repo）
INDEX_ENV = "REGRAG_INDEX_DIR"
# 指定 doc2query 問法檔的環境變數；沒設就用 presets.DEFAULT_EXPANSIONS（data/expansions.jsonl）。
# 換一份 chunks 時要一起換，不然問法對不上（對不上的條文只索引篇章名＋條文）
EXPANSIONS_ENV = "REGRAG_EXPANSIONS"
DEFAULT_INDEX_DIR = "index"

Tokenizer = Callable[[str], list[str]]
QueryExpander = Callable[[str], str]
# 從 Chunk 取出要建索引的文字。只影響索引，不改 Chunk 本身
DocText = Callable[[Chunk], str]


def text_only(chunk: Chunk) -> str:
    return chunk.text


def chapter_and_text(chunk: Chunk) -> str:
    """篇章名 ＋ 條文。學則裡同一段條文會出現在不同篇（大學部、進修部、研究所…），
    內容一字不差；加上篇章名，查詢提到學制時才分得出來。沒有篇章就只有條文。
    """
    return f"{chunk.chapter} {chunk.text}" if chunk.chapter else chunk.text


def make_doc_text(
    *,
    title: bool = False,
    expansions: Mapping[str, Sequence[str]] | Callable[[Chunk], Sequence[str]] | None = None,
) -> DocText:
    """以 chapter_and_text 為底，選擇性加入法規名稱與 doc2query 問法。
    各部分用空白隔開，斷詞不會產生跨部分的兩字詞。expansions 沒有的條文不加問法。
    expansions 可以是 {chunk_id: 問法} 或 ① 的 load_query_lookup 回傳的函式（會略過過期問法）。
    """

    def doc_text(chunk: Chunk) -> str:
        parts = [chunk.doc_title] if title else []
        parts.append(chapter_and_text(chunk))
        if callable(expansions):
            parts.extend(expansions(chunk))
        elif expansions is not None:
            parts.extend(expansions.get(chunk.chunk_id, ()))
        return " ".join(parts)

    return doc_text


# ---- 斷詞 ----

# 改了斷詞行為（normalize、_CJK、char/bigram_tokenize、lexicon 的 find_terms／MIN_TERM_LEN
# 或詞庫的解析規則）就把這個數字 +1。它會寫進索引指紋，舊索引才會被判定過期而重建；
# 否則查詢用新斷詞、索引用舊斷詞，不會報錯，只是結果變差。
TOKENIZER_VERSION = 1

# 漢字（含「〇」、擴充 A、相容漢字）。「〇」(U+3007) 不在 CJK 統一漢字區，要另外列，
# 否則「一〇三學年度」會在「〇」處被切斷
_CJK = "〇㐀-䶿一-鿿豈-﫿"
_HAS_CJK = re.compile(f"[{_CJK}]")
_RUN = re.compile(f"[a-z]+|[0-9]+|[{_CJK}]+")


def normalize(text: str) -> str:
    """NFKC（全形英數轉半形）＋ 轉小寫。只用在斷詞前，不回寫資料。"""
    return unicodedata.normalize("NFKC", text).lower()


def _runs(text: str) -> list[str]:
    """切成連續的英文、數字、漢字片段，標點與空白丟掉。"""
    return _RUN.findall(normalize(text))


def _is_cjk(run: str) -> bool:
    return not run[0].isascii()


def has_cjk(text: str) -> bool:
    """文字裡是否至少有一個漢字。"""
    return bool(_HAS_CJK.search(text))


def char_tokenize(text: str) -> list[str]:
    """baseline：漢字一字一詞。"""
    tokens: list[str] = []
    for run in _runs(text):
        tokens.extend(run if _is_cjk(run) else [run])
    return tokens


def bigram_tokenize(text: str) -> list[str]:
    """漢字片段產生所有單字與相鄰兩字；單字讓一字查詢也找得到，兩字保留詞序資訊。"""
    tokens: list[str] = []
    for run in _runs(text):
        if _is_cjk(run):
            tokens.extend(run)
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        else:
            tokens.append(run)
    return tokens


# ---- 倒排索引 ----


@dataclass(frozen=True)
class InvertedIndex:
    # term → [(doc 編號, 該詞在 doc 中出現次數)]；doc 編號 = 在 chunks 中的位置，由小到大
    postings: dict[str, list[tuple[int, int]]]
    doc_lens: list[int]  # 每個 doc 斷詞後的詞數

    @property
    def n_docs(self) -> int:
        return len(self.doc_lens)

    @property
    def avgdl(self) -> float:
        return sum(self.doc_lens) / self.n_docs if self.n_docs else 0.0


def build_index(docs_tokens: list[list[str]]) -> InvertedIndex:
    postings: dict[str, list[tuple[int, int]]] = {}
    for doc_id, tokens in enumerate(docs_tokens):
        for term, tf in Counter(tokens).items():
            postings.setdefault(term, []).append((doc_id, tf))
    return InvertedIndex(postings=postings, doc_lens=[len(t) for t in docs_tokens])


# ---- 計分 ----


def idf(n_docs: int, df: int) -> float:
    return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)


def score(
    index: InvertedIndex, query_tokens: list[str], k1: float = K1, b: float = B
) -> dict[int, float]:
    """回傳 {doc 編號: 分數}，只含至少命中一個查詢詞的 doc。"""
    scores: dict[int, float] = {}
    # avgdl、n_docs 是 property，每次讀都會重算；先取出來，不要在迴圈裡讀
    avgdl = index.avgdl
    n_docs = index.n_docs
    doc_lens = index.doc_lens
    for term in query_tokens:
        posting = index.postings.get(term)
        if not posting:
            continue
        w = idf(n_docs, len(posting))
        for doc_id, tf in posting:
            norm = k1 * (1 - b + b * doc_lens[doc_id] / avgdl)
            scores[doc_id] = scores.get(doc_id, 0.0) + w * tf * (k1 + 1) / (tf + norm)
    return scores


def score_weighted(
    index: InvertedIndex,
    term_weights: Mapping[str, float],
    k1: float = K1,
    b: float = B,
) -> dict[int, float]:
    """依查詢詞權重計分（消融變體用）；權重為 0 的詞直接略過。"""
    scores: dict[int, float] = {}
    avgdl = index.avgdl
    n_docs = index.n_docs
    doc_lens = index.doc_lens
    for term, qw in term_weights.items():
        if qw == 0.0:
            continue
        posting = index.postings.get(term)
        if not posting:
            continue
        w = qw * idf(n_docs, len(posting))
        for doc_id, tf in posting:
            norm = k1 * (1 - b + b * doc_lens[doc_id] / avgdl)
            scores[doc_id] = scores.get(doc_id, 0.0) + w * tf * (k1 + 1) / (tf + norm)
    return scores


def weighted_query_terms(
    tokens: Sequence[str], *, unigram_weight: float = 0.25
) -> dict[str, float]:
    """將單字漢字詞的權重設為 unigram_weight，其餘詞維持 1.0（重複詞累加）。"""
    if unigram_weight < 0:
        raise ValueError("unigram_weight 必須 >= 0")
    weights: dict[str, float] = {}
    for term in tokens:
        w = unigram_weight if (len(term) == 1 and has_cjk(term)) else 1.0
        weights[term] = weights.get(term, 0.0) + w
    return weights


def top_k(scores: dict[int, float], k: int) -> list[tuple[int, float]]:
    """分數高到低取前 k 筆；同分時 doc 編號小的在前，結果可重現。"""
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


# ---- 檢索器 ----


def _check_unique_ids(chunks: Sequence[Chunk]) -> list[Chunk]:
    ids = [c.chunk_id for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("chunk_id 重複，索引無法對應回唯一條文")
    return list(chunks)


def _to_hits(chunks: Sequence[Chunk], scores: dict[int, float], k: int) -> list[Hit]:
    return [
        Hit(chunk_id=chunks[i].chunk_id, score=s, rank=r, chunk=chunks[i])
        for r, (i, s) in enumerate(top_k(scores, k), start=1)
    ]


def _tokenize_query(
    query: str, tokenizer: Tokenizer, query_expander: QueryExpander | None
) -> list[str]:
    if query_expander is not None:
        query = query_expander(query)
    return tokenizer(query)


class BM25Retriever:
    """用同一份 chunks 建索引並帶出 Hit.chunk，保證兩者版本一致。
    索引內容由 doc_text 決定（預設只用 chunk.text）。
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        tokenizer: Tokenizer = bigram_tokenize,
        k1: float = K1,
        b: float = B,
        query_expander: QueryExpander | None = None,
        index: InvertedIndex | None = None,
        doc_text: DocText = text_only,
        *,
        unigram_weight: float = 1.0,
    ) -> None:
        """query_expander：查詢斷詞前先改寫（例如口語詞擴展），只作用在查詢端。
        doc_text：每條 chunk 拿哪些文字建索引，預設只用條文內容。
        index：已用同一個 tokenizer 對同一份 chunks 建好的索引（從檔案載入時用），
        沒給就現場建。
        unigram_weight：查詢端單字漢字權重（預設 1.0，與標準 BM25 等價）。
        """
        if unigram_weight < 0:
            raise ValueError("unigram_weight 必須 >= 0")
        self.chunks = _check_unique_ids(chunks)
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.query_expander = query_expander
        self.doc_text = doc_text
        self.unigram_weight = unigram_weight
        if index is None:
            index = build_index([tokenizer(doc_text(c)) for c in self.chunks])
        elif index.n_docs != len(self.chunks):
            raise ValueError("索引的文件數和 chunks 不一致")
        self.index = index

    def query_tokens(self, query: str) -> list[str]:
        return _tokenize_query(query, self.tokenizer, self.query_expander)

    def score_tokens(self, tokens: list[str]) -> dict[int, float]:
        if self.unigram_weight == 1.0:
            return score(self.index, tokens, self.k1, self.b)
        term_weights = weighted_query_terms(tokens, unigram_weight=self.unigram_weight)
        return score_weighted(self.index, term_weights, self.k1, self.b)

    def rank(self, query: str, k: int = 10) -> list[Hit]:
        """只回傳至少命中一個查詢詞的條文，所以可能少於 k 筆（③ 判斷拒答會用到）。"""
        return self._rank_tokens(self.query_tokens(query), k)

    def _rank_tokens(self, tokens: list[str], k: int) -> list[Hit]:
        if k < 1:
            raise ValueError("k 必須 >= 1")
        return _to_hits(self.chunks, self.score_tokens(tokens), k)

    def query_terms(self, query: str) -> list[QueryTerm]:
        """查詢實際拿去算分的詞，照第一次出現的順序去重。

        source 的判斷：原始查詢（不經 query_expander）斷詞就有的詞算 query，其餘算 synonym。
        """
        return self._query_terms(query, self.query_tokens(query))

    def _query_terms(self, query: str, tokens: list[str]) -> list[QueryTerm]:
        """tokens 必須是 query_tokens(query) 的結果；只給 _search() 用，省掉重複斷詞。"""
        original = set(self.tokenizer(query))
        n_docs = self.index.n_docs
        terms = []
        for term, count in Counter(tokens).items():  # Counter 保留第一次出現的順序
            df = len(self.index.postings.get(term, ()))
            source = "query" if term in original else "synonym"
            terms.append(
                QueryTerm(
                    term=term,
                    source=source,
                    kind=term_kind(term),
                    count=count,
                    df=df,
                    idf=idf(n_docs, df),
                )
            )
        return terms

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        start = time.perf_counter()
        return self._search(query, k, start)

    def _search(self, query: str, k: int, start: float) -> RetrievalResult:
        """search() 與模組層 search() 共用；start 由呼叫端量，模組層要把載入索引算進去。"""
        tokens = self.query_tokens(query)
        hits = self._rank_tokens(tokens, k)
        terms = self._query_terms(query, tokens)
        latency_ms = (time.perf_counter() - start) * 1000
        return RetrievalResult(
            query=query, retriever="bm25", hits=hits, query_terms=terms, latency_ms=latency_ms
        )


def term_kind(term: str) -> Literal["char", "bigram", "lexicon", "ascii"]:
    """依詞的形狀分類。斷詞只會產生這四種：英數一段、漢字單字、相鄰兩字、三字以上的校務詞。"""
    if term.isascii():
        return "ascii"
    if len(term) == 1:
        return "char"
    if len(term) == 2:
        return "bigram"
    return "lexicon"


RetrieverLabel = Literal["bm25", "dense", "hybrid"]


def _result(
    query: str, hits: list[Hit], start: float, retriever: RetrieverLabel = "bm25"
) -> RetrievalResult:
    # schemas.RetrievalResult.retriever 僅定義 bm25/dense/hybrid；詞法變體均屬 bm25 類
    latency_ms = (time.perf_counter() - start) * 1000
    return RetrievalResult(query=query, retriever=retriever, hits=hits, latency_ms=latency_ms)


# ---- 項級 MaxP 與 RRF 融合（消融變體）----


def split_paragraphs(text: str) -> list[str]:
    """依換行切出條文內的各項；過濾空白行，全空時保留原文。"""
    paras = [line.strip() for line in text.split("\n") if line.strip()]
    return paras or [text]


class ParagraphMaxPRetriever:
    """項級 MaxP 檢索器：依換行拆項建子索引，查詢時對同一 chunk_id 取最高項分數。

    不改動原 Chunk；回傳的 Hit.chunk_id 與 Hit.chunk 皆為原本的條文。
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        tokenizer: Tokenizer = bigram_tokenize,
        k1: float = K1,
        b: float = B,
        query_expander: QueryExpander | None = None,
        doc_text: DocText = chapter_and_text,
    ) -> None:
        self.chunks = _check_unique_ids(chunks)
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.query_expander = query_expander
        self.doc_text = doc_text
        para_tokens: list[list[str]] = []
        self._para_to_parent: list[int] = []
        for parent_idx, chunk in enumerate(self.chunks):
            for para in split_paragraphs(chunk.text):
                sub = chunk.model_copy(update={"text": para})
                para_tokens.append(tokenizer(doc_text(sub)))
                self._para_to_parent.append(parent_idx)
        self.index = build_index(para_tokens)

    def query_tokens(self, query: str) -> list[str]:
        return _tokenize_query(query, self.tokenizer, self.query_expander)

    def rank(self, query: str, k: int = 10) -> list[Hit]:
        if k < 1:
            raise ValueError("k 必須 >= 1")
        para_scores = score(self.index, self.query_tokens(query), self.k1, self.b)
        parent_scores: dict[int, float] = {}
        for para_id, s in para_scores.items():
            parent_id = self._para_to_parent[para_id]
            parent_scores[parent_id] = (
                max(s, parent_scores[parent_id]) if parent_id in parent_scores else s
            )
        return _to_hits(self.chunks, parent_scores, k)

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        start = time.perf_counter()
        return _result(query, self.rank(query, k), start)


def rrf_fuse(rankings: Sequence[Sequence[Hit]], *, k_rrf: int = 60, k: int = 10) -> list[Hit]:
    """Reciprocal Rank Fusion：合併多組排名，分數為 Σ 1 / (k_rrf + rank)。"""
    if k < 1:
        raise ValueError("k 必須 >= 1")
    if k_rrf < 0:
        raise ValueError("k_rrf 必須 >= 0")
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for hit in ranking:
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k_rrf + hit.rank)
            chunks_by_id.setdefault(hit.chunk_id, hit.chunk)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
    return [
        Hit(chunk_id=cid, score=s, rank=r, chunk=chunks_by_id[cid])
        for r, (cid, s) in enumerate(ordered, start=1)
    ]


class _Ranker(Protocol):
    def rank(self, query: str, k: int = 10) -> list[Hit]: ...


class RRFRetriever:
    """以 RRF 融合多個子檢索器的排名（例如整條檢索 ＋ 項級 MaxP）。

    pool_k：融合前向每個子檢索器取的候選筆數下限（實際取 max(pool_k, k)）。
    retriever：結果標成哪一類；BM25 和向量融合時用 "hybrid"。
    """

    def __init__(
        self,
        retrievers: Sequence[_Ranker],
        *,
        k_rrf: int = 60,
        pool_k: int = 50,
        retriever: RetrieverLabel = "bm25",
    ) -> None:
        if not retrievers:
            raise ValueError("retrievers 不可為空")
        if k_rrf < 0:
            raise ValueError("k_rrf 必須 >= 0")
        if pool_k < 1:
            raise ValueError("pool_k 必須 >= 1")
        self.retrievers = list(retrievers)
        self.k_rrf = k_rrf
        self.pool_k = pool_k
        self.retriever = retriever

    def rank(self, query: str, k: int = 10) -> list[Hit]:
        if k < 1:
            raise ValueError("k 必須 >= 1")
        fetch_k = max(self.pool_k, k)
        rankings = [r.rank(query, fetch_k) for r in self.retrievers]
        return rrf_fuse(rankings, k_rrf=self.k_rrf, k=k)

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        start = time.perf_counter()
        return _result(query, self.rank(query, k), start, self.retriever)


# ---- 分欄計分 BM25F（消融變體）----

FieldExtractor = Callable[[Chunk], str]


def default_field_extractors(
    expansions: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, FieldExtractor]:
    """BM25F 欄位抽取器：預設 title、chapter、text 三欄，有問法時加入 exp 欄。"""
    extractors: dict[str, FieldExtractor] = {
        "title": lambda c: c.doc_title,
        "chapter": lambda c: c.chapter or "",
        "text": text_only,
    }
    if expansions is not None:
        extractors["exp"] = lambda c: " ".join(expansions.get(c.chunk_id, ()))
    return extractors


class BM25FRetriever:
    """Robertson BM25F 分欄計分檢索器。

    各欄位獨立斷詞與長度正規化，加權相加為偽詞頻 tf_tilde 後再統一套用一次 k1 飽和度與 IDF，
    避免同一個詞出現在多個欄位時分數線性膨脹。
    weights 缺鍵時預設 1.0，b_map 缺鍵時預設使用 b（預設 B）；出現不在 fields 的鍵會丟 ValueError。
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        fields: Mapping[str, FieldExtractor],
        tokenizer: Tokenizer = bigram_tokenize,
        *,
        weights: Mapping[str, float] | None = None,
        b_map: Mapping[str, float] | None = None,
        k1: float = K1,
        b: float = B,
        query_expander: QueryExpander | None = None,
    ) -> None:
        if not fields:
            raise ValueError("fields 不可為空")
        if weights:
            unknown = sorted(set(weights) - set(fields))
            if unknown:
                raise ValueError(f"weights 含有未知欄位：{', '.join(unknown)}")
        if b_map:
            unknown = sorted(set(b_map) - set(fields))
            if unknown:
                raise ValueError(f"b_map 含有未知欄位：{', '.join(unknown)}")
        self.chunks = _check_unique_ids(chunks)
        self.field_names = tuple(fields)
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.query_expander = query_expander
        self.weights = {name: (weights.get(name, 1.0) if weights else 1.0) for name in fields}
        self.b_map = {name: (b_map.get(name, b) if b_map else b) for name in fields}

        self.field_indices: dict[str, InvertedIndex] = {}
        doc_term_sets: list[set[str]] = [set() for _ in self.chunks]
        for name, extract in fields.items():
            docs_tokens = [tokenizer(extract(c)) for c in self.chunks]
            self.field_indices[name] = build_index(docs_tokens)
            for doc_id, tokens in enumerate(docs_tokens):
                doc_term_sets[doc_id].update(tokens)

        df_counts: Counter[str] = Counter()
        for terms in doc_term_sets:
            df_counts.update(terms)
        self.df = dict(df_counts)

    def query_tokens(self, query: str) -> list[str]:
        return _tokenize_query(query, self.tokenizer, self.query_expander)

    def rank(self, query: str, k: int = 10) -> list[Hit]:
        if k < 1:
            raise ValueError("k 必須 >= 1")
        n_docs = len(self.chunks)
        scores: dict[int, float] = {}
        avgdls = {name: idx.avgdl for name, idx in self.field_indices.items()}
        for term in self.query_tokens(query):
            term_df = self.df.get(term)
            if not term_df:
                continue
            tf_tilde: dict[int, float] = {}
            for name in self.field_names:
                weight = self.weights[name]
                avgdl = avgdls[name]
                if weight == 0.0 or avgdl == 0.0:
                    continue
                index = self.field_indices[name]
                posting = index.postings.get(term)
                if not posting:
                    continue
                bf = self.b_map[name]
                doc_lens = index.doc_lens
                for doc_id, tf in posting:
                    norm = 1.0 - bf + bf * doc_lens[doc_id] / avgdl
                    tf_tilde[doc_id] = tf_tilde.get(doc_id, 0.0) + weight * tf / norm
            w = idf(n_docs, term_df)
            for doc_id, tf_t in tf_tilde.items():
                scores[doc_id] = scores.get(doc_id, 0.0) + w * tf_t * (self.k1 + 1) / (
                    tf_t + self.k1
                )
        return _to_hits(self.chunks, scores, k)

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        start = time.perf_counter()
        return _result(query, self.rank(query, k), start)


# ---- 偽相關回饋 PRF（消融變體）----


class PRFRetriever:
    """偽相關回饋（Pseudo-Relevance Feedback，RM3 風格）。

    第一輪取前 top_docs 筆文件，依 tf · idf · 第一輪文件分數挑出前 fb_terms 個詞
    （不排除原查詢詞，強化共現詞）；原查詢詞與回饋詞各自除以最大值正規化後，
    以 alpha（原查詢）與 1 - alpha（回饋詞）加權合併重檢。

    注意：第二輪只保留原查詢詞至少命中一次的條文（避免離題問題因回饋詞而不拒答）。
    """

    def __init__(
        self,
        base: BM25Retriever,
        *,
        top_docs: int = 3,
        fb_terms: int = 8,
        alpha: float = 0.75,
    ) -> None:
        if top_docs < 1:
            raise ValueError("top_docs 必須 >= 1")
        if fb_terms < 1:
            raise ValueError("fb_terms 必須 >= 1")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha 必須介於 0 與 1 之間")
        self.base = base
        self.top_docs = top_docs
        self.fb_terms = fb_terms
        self.alpha = alpha

    def expand_terms(self, query: str) -> dict[str, float]:
        """回傳合併原查詢詞與 top_docs 回饋詞後的詞權重字典，不改變原查詢詞。"""
        tokens = self.base.query_tokens(query)
        q_counts = Counter(tokens)
        if not q_counts:
            return {}
        max_q = max(q_counts.values())
        mixed = {term: self.alpha * (cnt / max_q) for term, cnt in q_counts.items()}

        first_scores = self.base.score_tokens(tokens)
        n_docs = self.base.index.n_docs
        fb: Counter[str] = Counter()
        for doc_id, doc_score in top_k(first_scores, self.top_docs):
            doc_tokens = self.base.tokenizer(self.base.doc_text(self.base.chunks[doc_id]))
            for term, tf in Counter(doc_tokens).items():
                posting = self.base.index.postings.get(term)
                if posting:
                    fb[term] += tf * idf(n_docs, len(posting)) * doc_score
        if fb and self.alpha < 1.0:
            top_fb = fb.most_common(self.fb_terms)
            max_fb = top_fb[0][1]
            for term, weight in top_fb:
                mixed[term] = mixed.get(term, 0.0) + (1.0 - self.alpha) * (weight / max_fb)
        return mixed

    def rank(self, query: str, k: int = 10) -> list[Hit]:
        if k < 1:
            raise ValueError("k 必須 >= 1")
        tokens = self.base.query_tokens(query)
        orig_scores = self.base.score_tokens(tokens)
        if not orig_scores:
            return []
        scores = score_weighted(
            self.base.index, self.expand_terms(query), self.base.k1, self.base.b
        )
        filtered = {doc_id: s for doc_id, s in scores.items() if doc_id in orig_scores}
        return _to_hits(self.base.chunks, filtered, k)

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        start = time.perf_counter()
        return _result(query, self.rank(query, k), start)


# ---- 同文折疊（消融變體）----


class FoldRetriever:
    """同文折疊檢索器（降到尾端）：依 Chunk.text 逐字相等分組。

    每組最高分代表留原位，其餘同文條文移至候選池內所有非折疊條文之後並維持原分數順序。
    pool_k：折疊前向 base 取的候選筆數下限（實際取 max(pool_k, k)）。
    輸出依 rank 排序，score 保留原檢索分數、不保證遞減。
    """

    def __init__(
        self,
        base: BM25Retriever,
        *,
        pool_k: int = 50,
    ) -> None:
        if pool_k < 1:
            raise ValueError("pool_k 必須 >= 1")
        self.base = base
        self.pool_k = pool_k
        # 預先依 Chunk.text 逐字分組：chunk_id → 組編號
        text_to_group: dict[str, int] = {}
        self.chunk_group: dict[str, int] = {}
        for chunk in base.chunks:
            gid = text_to_group.setdefault(chunk.text, len(text_to_group))
            self.chunk_group[chunk.chunk_id] = gid

    def rank(self, query: str, k: int = 10) -> list[Hit]:
        if k < 1:
            raise ValueError("k 必須 >= 1")
        pool = self.base.rank(query, max(self.pool_k, k))
        kept: list[Hit] = []
        demoted: list[Hit] = []
        seen_groups: set[int] = set()
        for hit in pool:
            gid = self.chunk_group[hit.chunk_id]
            if gid not in seen_groups:
                seen_groups.add(gid)
                kept.append(hit)
            else:
                demoted.append(hit)
        ordered = (kept + demoted)[:k]
        return [
            Hit(chunk_id=h.chunk_id, score=h.score, rank=r, chunk=h.chunk)
            for r, h in enumerate(ordered, start=1)
        ]

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        start = time.perf_counter()
        return _result(query, self.rank(query, k), start)


# ---- 對外 search() ----

_default: BM25Retriever | None = None


def set_retriever(retriever: BM25Retriever | None) -> None:
    """換掉 search() 用的檢索器（測試、baseline 評估用）；傳 None 代表下次重新載入。"""
    global _default
    _default = retriever


def _get_retriever() -> BM25Retriever:
    """預設檢索器：bigram ＋ 校務詞庫 ＋ 口語擴展 ＋ doc2query 問法（見 presets.py）。
    index/ 下有建好且和目前 chunks、詞庫、問法一致的索引就直接載入，否則現場建。
    問法檔和 chunks 對不上時記一筆 warning：缺少或過期問法的條文只索引篇章名＋條文，分數會悄悄變差。
    """
    global _default
    if _default is None:
        from regrag.retrieval.presets import DEFAULT_EXPANSIONS, load_or_build  # 避免循環 import

        path = os.environ.get(CHUNKS_ENV)
        chunks = load_chunks(path) if path else load_chunks()
        expansions = os.environ.get(EXPANSIONS_ENV, DEFAULT_EXPANSIONS)
        _default = load_or_build(
            "bm25", chunks, os.environ.get(INDEX_ENV, DEFAULT_INDEX_DIR), expansions=expansions
        )
        for problem in coverage_problems(chunks, load_expansion_records(expansions)):
            logger.warning("doc2query 問法和 chunks 對不上：%s（請重跑 doc2query 問法）", problem)
    return _default


def search(query: str, k: int = 10) -> RetrievalResult:
    """對外介面。第一次呼叫才載入 chunks、建索引，時間算進 latency_ms（見 schemas）。"""
    start = time.perf_counter()
    return _get_retriever()._search(query, k, start)
