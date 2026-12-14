"""② 檢索器設定與索引存取。

設定（preset）：
- bm25：正式版。bigram ＋ 校務詞庫 ＋ 口語查詢擴展 ＋ 查詢時拿掉問句用語，
  索引含篇章名（chapter）與 ① 的 doc2query 問法（data/expansions.jsonl，見 ADR 0004）。
  search() 預設用這個。
- bm25-noexp：bm25 不加問法，也就是 #29 的正式版。消融實驗的比較基準，各變體都以它為底。
- baseline：kickoff 規定的對照組。漢字單字切分、不加詞庫、只索引條文內容。
- bm25-exp（問法都沒過期時等同 bm25；它不略過過期問法）、bm25-title、bm25-exp-title、
  bm25-maxp、bm25-rrf、bm25f、bm25f-exp、bm25f-exp-rrf、bm25-prf、bm25-unigram、bm25-fold：
  消融實驗變體。列在 ABLATION_NAMES，不在 PRESET_NAMES 裡，
  build_index.py 與 run_retrieval.py 的預設不受影響。
- bm25-exp-rerank、bm25-exp-rerank-rrf：重排消融變體，列在 RERANK_VARIANTS，底層是 bm25-exp，
  需另外指定（不進 PRESET_NAMES 或預設 ABLATION_NAMES）。device="auto" 又沒有 CUDA 時
  build() 改建 bm25-exp，實際使用的設定用 resolve_rerank() 查。
- dense、dense-qwen3、dense-harrier 與各自的 bm25-exp-dense*-rrf：向量檢索消融變體，
  列在 DENSE_VARIANTS，需另外指定。dense* 只用向量（dense 是 bge-m3，其他見 dense.DENSE_MODELS）；
  bm25-exp-dense*-rrf 用 RRF 融合 bm25-exp 與同一個模型的向量。
  兩者都和 bm25-exp 比較。沒有 CUDA 時用 CPU 編碼，不退回 BM25。

索引存成 JSON（index/{preset}.json），附「指紋」：索引用的文字（條文＋篇章名）、詞庫內容、
斷詞設定與斷詞版本（bm25.TOKENIZER_VERSION）、k1、b
任何一項變了，指紋就不同，load_or_build() 會改為現場重建，不會讀到過期的索引。
變體加入的法規名稱與問法也是索引用的文字，一樣算進指紋。
"""

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from regrag.ingest import load_expansions, load_query_lookup
from regrag.retrieval import bm25 as _bm25
from regrag.retrieval.bm25 import (
    K1,
    B,
    BM25FRetriever,
    BM25Retriever,
    DocText,
    FoldRetriever,
    InvertedIndex,
    ParagraphMaxPRetriever,
    PRFRetriever,
    QueryExpander,
    RRFRetriever,
    Tokenizer,
    bigram_tokenize,
    chapter_and_text,
    char_tokenize,
    default_field_extractors,
    make_doc_text,
    text_only,
)
from regrag.retrieval.dense import (
    DEFAULT_DENSE_MAX_LENGTH,
    DEFAULT_DENSE_MODEL,
    DENSE_MODELS,
    DenseEncoder,
    DenseRetriever,
    dense_model_key,
    encode_with_cache,
    make_dense_encoder,
)
from regrag.retrieval.lexicon import (
    DEFAULT_PATH,
    load_lexicon,
    make_query_rewriter,
    make_tokenizer,
)
from regrag.retrieval.rerank import (
    DEFAULT_RERANK_TOP_N,
    DEFAULT_RRF_K,
    RerankRetriever,
    RerankScorer,
    cuda_available,
    make_cross_encoder_scorer,
)
from regrag.schemas import Chunk

INDEX_FORMAT = 1
DEFAULT_EXPANSIONS = "data/expansions.jsonl"

PRESET_NAMES = ("bm25", "baseline")
# 變體名稱 → (索引加 doc_title, 索引加問法)
_VARIANTS = {
    "bm25-exp": (False, True),
    "bm25-title": (True, False),
    "bm25-exp-title": (True, True),
}
_EXTRA_VARIANTS = (
    "bm25-maxp",
    "bm25-rrf",
    "bm25f",
    "bm25f-exp",
    "bm25f-exp-rrf",
    "bm25-prf",
    "bm25-unigram",
    "bm25-fold",
)
# 重排變體需額外指定，不放進預設清單
RERANK_VARIANTS = ("bm25-exp-rerank", "bm25-exp-rerank-rrf")
# 重排的底層設定，沒有 CUDA 時也退回這個
RERANK_BASE = "bm25-exp"


# 向量檢索變體需額外指定，不放進預設清單；底層 BM25 和比較基準都是 DENSE_BASE
# 名稱 → (模型短名, 是否和 BM25 融合)。預設模型 bge-m3 的名稱不帶模型名
def _dense_variant_models() -> dict[str, tuple[str, bool]]:
    variants: dict[str, tuple[str, bool]] = {}
    for model in DENSE_MODELS:
        tag = "dense" if model == DEFAULT_DENSE_MODEL else f"dense-{model}"
        variants[tag] = (model, False)
        variants[f"bm25-exp-{tag}-rrf"] = (model, True)
    return variants


_DENSE_VARIANT_MODELS = _dense_variant_models()
DENSE_VARIANTS = tuple(_DENSE_VARIANT_MODELS)
DENSE_BASE = "bm25-exp"
EXPANSION_VARIANTS = frozenset(
    {
        "bm25-exp",
        "bm25-exp-title",
        "bm25f-exp",
        "bm25f-exp-rrf",
        *(name for name, (_, hybrid) in _DENSE_VARIANT_MODELS.items() if hybrid),
        *RERANK_VARIANTS,
    }
)
_BM25F_VARIANTS = frozenset({"bm25f", "bm25f-exp", "bm25f-exp-rrf"})
_NON_INDEXABLE = frozenset((*_EXTRA_VARIANTS, *RERANK_VARIANTS, *DENSE_VARIANTS))
# 消融實驗的預設設定（不含需要載入模型的重排變體）；第一個是比較基準
ABLATION_NAMES = ("bm25-noexp", *_VARIANTS, *_EXTRA_VARIANTS)

Retriever = (
    BM25Retriever
    | ParagraphMaxPRetriever
    | RRFRetriever
    | BM25FRetriever
    | PRFRetriever
    | FoldRetriever
    | RerankRetriever
    | DenseRetriever
)


def _validate_bm25f_fields(
    name: str, weights: Mapping[str, float] | None, b_map: Mapping[str, float] | None
) -> None:
    valid = {"title", "chapter", "text"} | ({"exp"} if name in EXPANSION_VARIANTS else set())
    for label, mapping in (("weights", weights), ("b_map", b_map)):
        if mapping:
            unknown = sorted(set(mapping) - valid)
            if unknown:
                raise ValueError(f"{name} 的 {label} 含有未知欄位：{', '.join(unknown)}")


@dataclass(frozen=True)
class Preset:
    name: str
    tokenizer: Tokenizer
    query_expander: QueryExpander | None
    doc_text: DocText
    # 影響索引內容的設定，寫進指紋（函式本身無法比較，所以用文字描述＋詞庫原文）
    signature: str


def make_preset(
    name: str,
    userdict: str | Path = DEFAULT_PATH,
    expansions: str | Path = DEFAULT_EXPANSIONS,
    *,
    weights: Mapping[str, float] | None = None,
    b_map: Mapping[str, float] | None = None,
) -> Preset:
    """expansions 只有 bm25 與含問法的變體會讀；檔案不存在時丟 FileNotFoundError。
    bm25 遇到 expansions 裡沒有、或條文修訂後 text_hash 對不上的條文，只索引篇章名＋條文。
    weights 與 b_map 僅 bm25f 系列變體使用；含未知欄位鍵名時丟 ValueError。
    """
    if name in _VARIANTS:
        title, use_expansions = _VARIANTS[name]
        base = make_preset("bm25-noexp", userdict)
        queries = load_expansions(expansions) if use_expansions else None
        doc_text = make_doc_text(title=title, expansions=queries)
        sig = f"{base.signature}+{name}"
        return Preset(name, base.tokenizer, base.query_expander, doc_text, sig)
    if name in (
        "bm25-maxp",
        "bm25-rrf",
        "bm25-prf",
        "bm25-unigram",
        "bm25-fold",
    ):
        base = make_preset("bm25-noexp", userdict)
        return Preset(
            name, base.tokenizer, base.query_expander, base.doc_text, f"{base.signature}+{name}"
        )
    if name in _BM25F_VARIANTS:
        _validate_bm25f_fields(name, weights, b_map)
        base = make_preset("bm25-noexp", userdict)
        queries = load_expansions(expansions) if name in EXPANSION_VARIANTS else None
        doc_text = make_doc_text(title=True, expansions=queries)
        w_sig = (
            json.dumps(dict(sorted(weights.items())), ensure_ascii=False) if weights else "default"
        )
        b_sig = json.dumps(dict(sorted(b_map.items())), ensure_ascii=False) if b_map else "default"
        sig = f"{base.signature}+{name}:w={w_sig}:b={b_sig}"
        return Preset(name, base.tokenizer, base.query_expander, doc_text, sig)
    if name == "baseline":
        return Preset("baseline", char_tokenize, None, text_only, "char")
    if name in ("bm25", "bm25-noexp"):
        path = Path(userdict)
        lexicon = load_lexicon(path)
        sig = "bigram+userdict+chapter:" + hashlib.sha256(path.read_bytes()).hexdigest()
        tokenizer = make_tokenizer(lexicon, bigram_tokenize)
        rewriter = make_query_rewriter(lexicon)
        if name == "bm25-noexp":
            return Preset(name, tokenizer, rewriter, chapter_and_text, sig)
        # 問法內容由指紋逐條雜湊 doc_text 涵蓋，signature 只標記有加問法
        # 用 load_query_lookup：條文修訂後 text_hash 對不上的問法不加，退回篇章名＋條文
        doc_text = make_doc_text(expansions=load_query_lookup(expansions))
        return Preset(name, tokenizer, rewriter, doc_text, f"{sig}+exp")
    names = dict.fromkeys((*PRESET_NAMES, *ABLATION_NAMES))
    raise ValueError(f"未知的 preset：{name}（可用：{', '.join(names)}）")


def fingerprint(preset: Preset, chunks: Sequence[Chunk], k1: float, b: float) -> str:
    h = hashlib.sha256()
    # 斷詞版本用 _bm25.TOKENIZER_VERSION 在呼叫當下讀取（測試可以 monkeypatch）
    head = [INDEX_FORMAT, _bm25.TOKENIZER_VERSION, preset.signature, k1, b]
    h.update(json.dumps(head, ensure_ascii=False).encode())
    for c in chunks:
        h.update(json.dumps([c.chunk_id, preset.doc_text(c)], ensure_ascii=False).encode())
    return h.hexdigest()


def resolve_rerank(name: str, device: str = "auto") -> str:
    """回傳實際會使用的設定名稱。

    重排變體在 device="auto" 且沒有 CUDA 時退回 RERANK_BASE；明確指定 device 或其他設定照原名回傳。
    """
    if name in RERANK_VARIANTS and device == "auto" and not cuda_available():
        return RERANK_BASE
    return name


def build(
    name: str,
    chunks: Sequence[Chunk],
    k1: float = K1,
    b: float = B,
    *,
    expansions: str | Path = DEFAULT_EXPANSIONS,
    weights: Mapping[str, float] | None = None,
    b_map: Mapping[str, float] | None = None,
    scorer: RerankScorer | None = None,
    rerank_top_n: int = DEFAULT_RERANK_TOP_N,
    device: str = "auto",
    encoder: DenseEncoder | None = None,
    dense_cache_dir: str | Path | None = None,
) -> Retriever:
    """依設定名稱建立檢索器。

    重排變體沒有傳入 scorer 時依 resolve_rerank() 決定要不要重排；退回時不載入模型，
    並在 stderr 印出實際使用的設定。
    向量變體沒有傳入 encoder 時載入對應的模型；給了 dense_cache_dir 就把條文向量存在
    dense_cache_path() 指的檔案，條文和模型沒變時直接讀。
    """
    if name in DENSE_VARIANTS:
        return _build_dense(name, chunks, k1, b, expansions, encoder, dense_cache_dir, device)
    if name in RERANK_VARIANTS:
        base_ret = build(RERANK_BASE, chunks, k1, b, expansions=expansions)
        if scorer is None and (resolved := resolve_rerank(name, device)) != name:
            print(
                f"rerank: 沒有可用的 CUDA（或未安裝 rerank extra），{name} 改用 {resolved}",
                file=sys.stderr,
            )
            return base_ret
        active_scorer = scorer if scorer is not None else make_cross_encoder_scorer(device=device)
        rrf_k = DEFAULT_RRF_K if name == "bm25-exp-rerank-rrf" else None
        return RerankRetriever(
            base_ret,
            active_scorer,
            top_n=rerank_top_n,
            rrf_k=rrf_k,
        )
    if name in _BM25F_VARIANTS:
        _validate_bm25f_fields(name, weights, b_map)
        base = make_preset("bm25-noexp")
        queries = load_expansions(expansions) if name in EXPANSION_VARIANTS else None
        bm25f = BM25FRetriever(
            chunks,
            default_field_extractors(queries),
            base.tokenizer,
            weights=weights,
            b_map=b_map,
            k1=k1,
            b=b,
            query_expander=base.query_expander,
        )
        if name == "bm25f-exp-rrf":
            # 項級那一路只看條文本身（chapter + text），避免每項重複帶入整條問法稀釋項次分辨力
            para = ParagraphMaxPRetriever(
                chunks,
                base.tokenizer,
                k1,
                b,
                query_expander=base.query_expander,
                doc_text=chapter_and_text,
            )
            return RRFRetriever([bm25f, para])
        return bm25f
    p = make_preset(name, expansions=expansions, weights=weights, b_map=b_map)
    if name == "bm25-maxp":
        return ParagraphMaxPRetriever(
            chunks, p.tokenizer, k1, b, query_expander=p.query_expander, doc_text=p.doc_text
        )
    if name == "bm25-rrf":
        art = BM25Retriever(
            chunks, p.tokenizer, k1, b, query_expander=p.query_expander, doc_text=p.doc_text
        )
        para = ParagraphMaxPRetriever(
            chunks, p.tokenizer, k1, b, query_expander=p.query_expander, doc_text=p.doc_text
        )
        return RRFRetriever([art, para])
    if name == "bm25-prf":
        base_ret = BM25Retriever(
            chunks, p.tokenizer, k1, b, query_expander=p.query_expander, doc_text=p.doc_text
        )
        return PRFRetriever(base_ret)
    if name == "bm25-unigram":
        return BM25Retriever(
            chunks,
            p.tokenizer,
            k1,
            b,
            query_expander=p.query_expander,
            doc_text=p.doc_text,
            unigram_weight=0.25,
        )
    if name == "bm25-fold":
        base_ret = BM25Retriever(
            chunks, p.tokenizer, k1, b, query_expander=p.query_expander, doc_text=p.doc_text
        )
        return FoldRetriever(base_ret)
    return BM25Retriever(
        chunks, p.tokenizer, k1, b, query_expander=p.query_expander, doc_text=p.doc_text
    )


def dense_variant_model(name: str) -> str:
    """向量變體用的模型短名（dense.DENSE_MODELS 的 key）。"""
    if name not in _DENSE_VARIANT_MODELS:
        raise ValueError(f"{name} 不是向量變體（可用：{', '.join(DENSE_VARIANTS)}）")
    return _DENSE_VARIANT_MODELS[name][0]


def dense_cache_path(cache_dir: str | Path, model: str) -> Path:
    return Path(cache_dir) / f"dense-{model}.npz"


def _build_dense(
    name: str,
    chunks: Sequence[Chunk],
    k1: float,
    b: float,
    expansions: str | Path,
    encoder: DenseEncoder | None,
    cache_dir: str | Path | None,
    device: str,
) -> DenseRetriever | RRFRetriever:
    model, hybrid = _DENSE_VARIANT_MODELS[name]
    spec = DENSE_MODELS[model]
    if encoder is None:
        encoder = make_dense_encoder(spec, device=device)
    vectors = None
    if cache_dir is not None:
        key = dense_model_key(spec, DEFAULT_DENSE_MAX_LENGTH)
        path = dense_cache_path(cache_dir, model)
        vectors = encode_with_cache(chunks, encoder, path, model_key=key)
    dense = DenseRetriever(chunks, encoder, doc_vectors=vectors, format_query=spec.format_query)
    if not hybrid:
        return dense
    lexical = build(DENSE_BASE, chunks, k1, b, expansions=expansions)
    return RRFRetriever([lexical, dense], retriever="hybrid")


def index_path(index_dir: str | Path, name: str) -> Path:
    return Path(index_dir) / f"{name}.json"


def _require_indexable(name: str) -> None:
    if name in _NON_INDEXABLE:
        raise ValueError(f"{name} 屬消融變體，不支援索引存檔")


def save_index(
    name: str,
    chunks: Sequence[Chunk],
    index_dir: str | Path,
    k1: float = K1,
    b: float = B,
    *,
    expansions: str | Path = DEFAULT_EXPANSIONS,
) -> Path:
    """依 preset 名稱自己建索引再存檔。不收外部傳入的檢索器，
    避免把 A 設定建的索引存成 B 設定的檔名（指紋只看名稱，對不出來）。
    """
    _require_indexable(name)
    p = make_preset(name, expansions=expansions)  # 只建一次，問法檔只讀一次
    retriever = _plain_retriever(p, chunks, k1, b)
    data = {
        "format": INDEX_FORMAT,
        "preset": name,
        "fingerprint": fingerprint(p, retriever.chunks, k1, b),
        "chunk_ids": [c.chunk_id for c in retriever.chunks],
        "doc_lens": retriever.index.doc_lens,
        "postings": retriever.index.postings,
    }
    path = index_path(index_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # 先寫暫存檔再改名，中途中斷也不會留下半個檔案
    return path


def load_index(
    name: str,
    chunks: Sequence[Chunk],
    index_dir: str | Path,
    k1: float = K1,
    b: float = B,
    *,
    expansions: str | Path = DEFAULT_EXPANSIONS,
) -> InvertedIndex | None:
    """指紋相符才回傳索引；檔案不存在、不是 JSON、欄位不對或過期都回傳 None（由呼叫端重建）。"""
    return _load_index(make_preset(name, expansions=expansions), chunks, index_dir, k1, b)


def _load_index(
    p: Preset, chunks: Sequence[Chunk], index_dir: str | Path, k1: float, b: float
) -> InvertedIndex | None:
    path = index_path(index_dir, p.name)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("fingerprint") != fingerprint(p, chunks, k1, b):
        return None
    try:
        postings = {t: [(int(d), int(tf)) for d, tf in p] for t, p in data["postings"].items()}
        doc_lens = [int(n) for n in data["doc_lens"]]
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    if len(doc_lens) != len(chunks):
        return None
    return InvertedIndex(postings=postings, doc_lens=doc_lens)


def load_or_build(
    name: str,
    chunks: Sequence[Chunk],
    index_dir: str | Path | None = None,
    k1: float = K1,
    b: float = B,
    *,
    expansions: str | Path = DEFAULT_EXPANSIONS,
) -> BM25Retriever:
    _require_indexable(name)
    p = make_preset(name, expansions=expansions)  # 只建一次，問法檔只讀一次
    index = _load_index(p, chunks, index_dir, k1, b) if index_dir is not None else None
    return _plain_retriever(p, chunks, k1, b, index=index)


def _plain_retriever(
    p: Preset,
    chunks: Sequence[Chunk],
    k1: float,
    b: float,
    index: InvertedIndex | None = None,
) -> BM25Retriever:
    """可存索引的設定（bm25、bm25-noexp、baseline 與 _VARIANTS）都是單純的 BM25Retriever。"""
    return BM25Retriever(
        chunks,
        p.tokenizer,
        k1,
        b,
        query_expander=p.query_expander,
        index=index,
        doc_text=p.doc_text,
    )
