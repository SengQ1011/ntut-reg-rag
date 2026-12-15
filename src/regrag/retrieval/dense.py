"""② 向量檢索：用 embedding 模型把條文和查詢編成向量，依 cosine 相似度排序。

模型列在 DENSE_MODELS（bge-m3、Qwen3-Embedding-0.6B、harrier-oss-v1-0.6b），各自照模型卡的
取向量方式與查詢前綴。消融變體 dense*（見 presets）用這裡的 DenseRetriever；search() 不受影響。
條文只有幾百條，直接用 numpy 算全部內積，結果和 FAISS 的 IndexFlatIP 相同。
"""

import hashlib
import sys
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from regrag.retrieval.rerank import rerank_doc_text
from regrag.schemas import Chunk, Hit, RetrievalResult

# 最長的條文（含篇名、篇章名）約 1300 字，2048 token 不會截到
DEFAULT_DENSE_MAX_LENGTH = 2048
# 向量快取的格式；編碼方式（正規化等）改了就要加 1，舊快取才會失效
CACHE_FORMAT = 2
# Qwen3-Embedding 與 harrier 模型卡的檢索指令範例，照抄不改
RETRIEVAL_TASK = "Given a web search query, retrieve relevant passages that answer the query"

# 收一批文字，回傳 (筆數, 維度) 的向量；不必先正規化
DenseEncoder = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class DenseModelSpec:
    """一個 embedding 模型的用法，照它的模型卡。"""

    key: str  # 設定名稱與快取檔名用的短名
    repo: str  # HuggingFace repo id
    pooling: Literal["cls", "last"]  # 取 [CLS]，或取最後一個非 padding 的 token
    # 查詢的格式，{query} 換成查詢；條文一律不加前綴
    query_template: str
    cuda_dtype: Literal["fp16", "bf16"]

    def format_query(self, query: str) -> str:
        return self.query_template.replace("{query}", query)


DENSE_MODELS: dict[str, DenseModelSpec] = {
    spec.key: spec
    for spec in (
        DenseModelSpec("bge-m3", "BAAI/bge-m3", "cls", "{query}", "fp16"),
        DenseModelSpec(
            "qwen3",
            "Qwen/Qwen3-Embedding-0.6B",
            "last",
            f"Instruct: {RETRIEVAL_TASK}\nQuery:{{query}}",
            "bf16",
        ),
        DenseModelSpec(
            "harrier",
            "microsoft/harrier-oss-v1-0.6b",
            "last",
            f"Instruct: {RETRIEVAL_TASK}\nQuery: {{query}}",
            "bf16",
        ),
    )
}
DEFAULT_DENSE_MODEL = "bge-m3"


def dense_doc_text(chunk: Chunk) -> str:
    """送去編碼的條文文字：篇名＋篇章名＋條文，和重排送給模型的一樣（不修改 chunk.text）。"""
    return rerank_doc_text(chunk)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """每列除以自己的長度；全 0 的列維持 0，不會變成 NaN。"""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def _as_matrix(vectors: np.ndarray, rows: int) -> np.ndarray:
    m = np.asarray(vectors, dtype=np.float32)
    if m.ndim != 2 or m.shape[0] != rows:
        raise ValueError(f"向量形狀 {m.shape} 和條文數 {rows} 對不上，應為 ({rows}, 維度)")
    return m


class DenseRetriever:
    """把條文向量放在記憶體，查詢時算 cosine，取最高的 k 條。

    doc_vectors 沒給時在建構時編碼全部條文；給了（例如讀快取）就不再編碼。
    format_query：查詢送去編碼前的格式（例如加指令前綴）；條文不經過它。
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        encoder: DenseEncoder,
        *,
        doc_vectors: np.ndarray | None = None,
        format_query: Callable[[str], str] | None = None,
    ) -> None:
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("chunk_id 重複，向量無法對應回唯一條文")
        self.chunks = list(chunks)
        self.encoder = encoder
        self.format_query = format_query or (lambda q: q)
        if doc_vectors is None:
            doc_vectors = encoder([dense_doc_text(c) for c in self.chunks])
        self.doc_vectors = normalize_rows(_as_matrix(doc_vectors, len(self.chunks)))

    def scores(self, query: str) -> np.ndarray:
        q = normalize_rows(_as_matrix(self.encoder([self.format_query(query)]), 1))[0]
        if q.shape[0] != self.doc_vectors.shape[1]:
            dims = self.doc_vectors.shape[1]
            raise ValueError(f"查詢向量維度 {q.shape[0]} 和條文向量維度 {dims} 不同")
        return self.doc_vectors @ q

    def rank(self, query: str, k: int = 10) -> list[Hit]:
        if k < 1:
            raise ValueError(f"k 必須 >= 1，收到 {k}")
        scores = self.scores(query)
        # 穩定排序：同分時照條文原本的順序
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            Hit(
                chunk_id=self.chunks[i].chunk_id,
                score=float(scores[i]),
                rank=r,
                chunk=self.chunks[i],
            )
            for r, i in enumerate(order, start=1)
        ]

    def search(self, query: str, k: int = 10) -> RetrievalResult:
        start = time.perf_counter()
        hits = self.rank(query, k)
        return RetrievalResult(
            query=query,
            retriever="dense",
            hits=hits,
            latency_ms=(time.perf_counter() - start) * 1000,
        )


# ---- 向量快取 ----


def dense_model_key(spec: DenseModelSpec, max_length: int) -> str:
    """快取用的模型識別：模型、取向量方式、截斷長度任一個變了，快取就失效。

    查詢前綴不影響條文向量，所以不算進來。
    """
    return f"{spec.repo}|{spec.pooling}|max_length={max_length}|format={CACHE_FORMAT}"


def _cache_fingerprint(chunks: Sequence[Chunk], model_key: str) -> str:
    h = hashlib.sha256(model_key.encode("utf-8"))
    for c in chunks:
        h.update(b"\0" + c.chunk_id.encode("utf-8") + b"\0" + dense_doc_text(c).encode("utf-8"))
    return h.hexdigest()


def _read_cache(path: Path, fingerprint: str, rows: int) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["fingerprint"]) != fingerprint:
                return None
            vectors = data["vectors"]
    # 空檔是 EOFError，寫到一半的檔案是 BadZipFile
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    if vectors.ndim != 2 or vectors.shape[0] != rows:
        return None
    return vectors


def encode_with_cache(
    chunks: Sequence[Chunk], encoder: DenseEncoder, path: str | Path, *, model_key: str
) -> np.ndarray:
    """條文和模型都沒變就讀快取，否則重新編碼並寫回。檔案壞掉也當作沒有快取。"""
    path = Path(path)
    fp = _cache_fingerprint(chunks, model_key)
    cached = _read_cache(path, fp, len(chunks))
    if cached is not None:
        return cached
    vectors = _as_matrix(encoder([dense_doc_text(c) for c in chunks]), len(chunks))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, fingerprint=np.array(fp), vectors=vectors)
    tmp.replace(path)  # 先寫暫存檔再改名，中途中斷也不會留下半個檔案
    return vectors


# ---- 載入模型 ----


def last_token_index(attention_mask: np.ndarray) -> np.ndarray:
    """每列最後一個非 padding token 的位置；左邊或右邊補 padding 都適用。"""
    mask = np.asarray(attention_mask)
    width = mask.shape[1]
    # 從右往左找第一個 1
    return width - 1 - np.argmax(mask[:, ::-1] != 0, axis=1)


def make_dense_encoder(
    spec: DenseModelSpec,
    *,
    max_length: int = DEFAULT_DENSE_MAX_LENGTH,
    batch_size: int = 8,
    device: str = "auto",
) -> DenseEncoder:
    """載入 spec 的模型，回傳編碼函式：照 spec.pooling 取向量並 L2 正規化。

    device="auto" 時有 CUDA 用 spec.cuda_dtype，沒有就用 CPU fp32；載入時印出實際裝置與精度。
    """
    if max_length < 1:
        raise ValueError(f"max_length 必須 >= 1，收到 {max_length}")
    if batch_size < 1:
        raise ValueError(f"batch_size 必須 >= 1，收到 {batch_size}")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"不支援的 device：{device!r}（可用：auto、cpu、cuda）")

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "向量檢索需要安裝選用套件（和重排同一組），請執行 `uv sync --extra rerank` "
            "或 `uv run --extra rerank ...`"
        ) from exc

    cuda_ok = torch.cuda.is_available()
    if device == "cuda" and not cuda_ok:
        raise RuntimeError("指定 device='cuda'，但目前環境找不到可用 CUDA")
    resolved = ("cuda" if cuda_ok else "cpu") if device == "auto" else device
    dtype_name = spec.cuda_dtype if resolved == "cuda" else "fp32"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
    print(f"dense: model={spec.repo} device={resolved} dtype={dtype_name}", file=sys.stderr)

    # 取最後一個 token 的模型照模型卡用左邊 padding
    padding_side = "left" if spec.pooling == "last" else "right"
    tokenizer = AutoTokenizer.from_pretrained(spec.repo, padding_side=padding_side)
    model = AutoModel.from_pretrained(spec.repo).to(dtype=dtype, device=resolved)
    model.eval()

    @torch.inference_mode()
    def _encode(texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, model.config.hidden_size), dtype=np.float32)
        # 依長度分批，少補 padding
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[np.ndarray | None] = [None] * len(texts)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            enc = tokenizer(
                [texts[i] for i in idx],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            hidden = model(**{k: v.to(resolved) for k, v in enc.items()}).last_hidden_state
            if spec.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                pos = torch.as_tensor(last_token_index(enc["attention_mask"].numpy()))
                pooled = hidden[torch.arange(len(idx)), pos.to(resolved)]
            vecs = torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy()
            for row, i in enumerate(idx):
                out[i] = vecs[row]
        return np.stack(out).astype(np.float32)  # type: ignore[arg-type]

    return _encode
