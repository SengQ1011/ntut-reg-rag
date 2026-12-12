"""② 檢索。對外提供 search，以及篩選後重排用的 rerank_result、rerank_enabled。

斷詞、倒排索引、BM25 必須自己寫。
"""

from regrag.retrieval.bm25 import search
from regrag.retrieval.rerank import rerank_enabled, rerank_result

__all__ = ["rerank_enabled", "rerank_result", "search"]
