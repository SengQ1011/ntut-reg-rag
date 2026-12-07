"""② 斷詞、倒排索引、BM25 與 search()。全部自己寫，不依賴外部檢索套件。

斷詞只產生建索引／查詢用的詞，不會改動 Chunk.text。
- bigram_tokenize：正式用。漢字切成單字 + 相鄰兩字（unigram + bigram），不需詞典。
- char_tokenize：baseline，漢字只切單字。
英文字母、數字各自連續一段當一個詞（"toeic550" → toeic、550）。

BM25（Okapi）：
score(D, Q) = Σ_{q ∈ Q} idf(q) · tf(q,D)·(k1+1) / (tf(q,D) + k1·(1 − b + b·|D|/avgdl))
IDF 用 ln((N − df + 0.5)/(df + 0.5) + 1)：恆為正，不會像課本 Robertson IDF
在 df > N/2 時變負數而需要另設下限。查詢詞重複出現時每次都算。
"""

import math
import os
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from regrag.ingest import load_chunks
from regrag.schemas import Chunk, Hit, QueryTerm, RetrievalResult

K1 = 1.5
# b：長度正規化強度（0 = 不管長度，1 = 完全依長度打折）。校規裡真正回答問題的條文通常比平均長，
# b 太高會讓這些長條文吃虧，所以調低長度懲罰。依 dev set 掃描 b 與 k1：不論 k1，b 越低越好且
# 趨勢連續，取 0.3（避開掃描下限 0.2）。具體數字見 PR #29，dev set 改版後會變，不寫在這裡。
B = 0.3
# 指定 chunks 檔的環境變數；沒設就用 load_chunks() 的預設路徑（data/chunks.jsonl）
CHUNKS_ENV = "REGRAG_CHUNKS"
# 建好的索引放哪個資料夾（scripts/build_index.py 寫入；不進 repo）
INDEX_ENV = "REGRAG_INDEX_DIR"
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


def top_k(scores: dict[int, float], k: int) -> list[tuple[int, float]]:
    """分數高到低取前 k 筆；同分時 doc 編號小的在前，結果可重現。"""
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


# ---- 檢索器 ----


class BM25Retriever:
    """用同一份 chunks 建索引並帶出 Hit.chunk，保證兩者版本一致。
    索引內容由 doc_text 決定（預設只用 chunk.text）；doc_title 一律不進索引。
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
    ) -> None:
        """query_expander：查詢斷詞前先改寫（例如口語詞擴展），只作用在查詢端。
        doc_text：每條 chunk 拿哪些文字建索引，預設只用條文內容。
        index：已用同一個 tokenizer 對同一份 chunks 建好的索引（從檔案載入時用），
        沒給就現場建。
        """
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("chunk_id 重複，索引無法對應回唯一條文")
        self.chunks = list(chunks)
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.query_expander = query_expander
        self.doc_text = doc_text
        if index is None:
            index = build_index([tokenizer(doc_text(c)) for c in self.chunks])
        elif index.n_docs != len(self.chunks):
            raise ValueError("索引的文件數和 chunks 不一致")
        self.index = index

    def query_tokens(self, query: str) -> list[str]:
        if self.query_expander is not None:
            query = self.query_expander(query)
        return self.tokenizer(query)

    def rank(self, query: str, k: int = 10) -> list[Hit]:
        """只回傳至少命中一個查詢詞的條文，所以可能少於 k 筆（③ 判斷拒答會用到）。"""
        return self._rank_tokens(self.query_tokens(query), k)

    def _rank_tokens(self, tokens: list[str], k: int) -> list[Hit]:
        if k < 1:
            raise ValueError("k 必須 >= 1")
        scores = score(self.index, tokens, self.k1, self.b)
        return [
            Hit(chunk_id=self.chunks[i].chunk_id, score=s, rank=r, chunk=self.chunks[i])
            for r, (i, s) in enumerate(top_k(scores, k), start=1)
        ]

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


# ---- 對外 search() ----

_default: BM25Retriever | None = None


def set_retriever(retriever: BM25Retriever | None) -> None:
    """換掉 search() 用的檢索器（測試、baseline 評估用）；傳 None 代表下次重新載入。"""
    global _default
    _default = retriever


def _get_retriever() -> BM25Retriever:
    """預設檢索器：bigram ＋ 校務詞庫 ＋ 口語擴展（見 presets.py）。
    index/ 下有建好且和目前 chunks、詞庫一致的索引就直接載入，否則現場建。
    """
    global _default
    if _default is None:
        from regrag.retrieval.presets import load_or_build  # 避免循環 import

        path = os.environ.get(CHUNKS_ENV)
        chunks = load_chunks(path) if path else load_chunks()
        _default = load_or_build("bm25", chunks, os.environ.get(INDEX_ENV, DEFAULT_INDEX_DIR))
    return _default


def search(query: str, k: int = 10) -> RetrievalResult:
    """對外介面。第一次呼叫才載入 chunks、建索引，時間算進 latency_ms（見 schemas）。"""
    start = time.perf_counter()
    return _get_retriever()._search(query, k, start)
