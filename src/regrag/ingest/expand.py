"""doc2query 問法擴展：組 prompt、解析 LLM 回應、讀寫 expansions.jsonl。

本模組不呼叫 LLM（避免 pytest 連網或依賴外部服務）；實際呼叫寫在 scripts/gen_queries.py。
"""

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from regrag.schemas import Chunk

PROMPT_VERSION = "v1"
MIN_QUERIES = 3
MAX_QUERIES = 5


@dataclass(frozen=True)
class ExpansionRecord:
    """單條問法紀錄，附帶產生時的條文 hash 與 prompt 版本。"""

    queries: list[str]
    text_hash: str | None = None
    prompt_version: str | None = None


def chunk_text_hash(chunk: Chunk) -> str:
    """計算條文本文的短 sha256，供檢查條文修訂後問法是否過期。"""
    return hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:16]


_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_PROMPT_TEMPLATE = """\
你是國立臺北科技大學的學生。請閱讀下面這條校規條文，\
想出 {min_queries} 到 {max_queries} 個學生實際可能會問的問題。

要求：
1. 用學生平常講話的口吻（口語、生活化），不要直接照抄條文裡的正式法律用詞。
2. 如果條文有標註「篇章」或「適用對象」（例如大學部、碩士班、進修部、五專部、特定入學年度），
   請在問題中自然帶出對象，讓不同篇的相似條文能被區分。
3. 問題必須能由這條條文回答，不要捏造條文沒寫的條件。
4. 只輸出一個 JSON 物件，不要輸出其他文字，格式如下：
{{"queries": ["問題一", "問題二", "問題三"]}}

法規：{doc_title}
條號：{article_no}
{meta_lines}條文內容：
{text}"""


def build_prompt(chunk: Chunk) -> str:
    """依條文與所屬法規／篇章組出 doc2query prompt。"""
    meta: list[str] = []
    if chunk.chapter:
        meta.append(f"篇章：{chunk.chapter}")
    if chunk.applies_to:
        meta.append(f"適用對象：{chunk.applies_to}")
    meta_lines = "\n".join(meta) + ("\n" if meta else "")
    return _PROMPT_TEMPLATE.format(
        min_queries=MIN_QUERIES,
        max_queries=MAX_QUERIES,
        doc_title=chunk.doc_title,
        article_no=chunk.article_no,
        meta_lines=meta_lines,
        text=chunk.text,
    )


def _require_str_list(value: object) -> list[str]:
    """確認 value 是字串陣列並原樣回傳，否則丟 ValueError。"""
    if not isinstance(value, list) or not all(isinstance(q, str) for q in value):
        raise ValueError("'queries' 必須是字串陣列")
    return value


def parse_queries(raw: str, *, min_queries: int = 1, max_queries: int = 5) -> list[str]:
    """解析 LLM 回傳的 JSON 字串，回傳去重後的問法清單。"""
    cleaned = _CODE_FENCE_RE.sub("", raw.strip())
    if not cleaned:
        raise ValueError("LLM 回應為空")
    try:
        data = json.loads(cleaned)
    except ValueError as exc:
        raise ValueError(f"LLM 回應不是合法 JSON：{exc}") from exc
    if not isinstance(data, dict) or "queries" not in data:
        raise ValueError("LLM 回應缺少 'queries' 欄位")
    seen: set[str] = set()
    queries: list[str] = []
    for item in _require_str_list(data["queries"]):
        q = item.strip()
        if q and q not in seen:
            seen.add(q)
            queries.append(q)
    if len(queries) < min_queries:
        raise ValueError(f"有效問法數量不足（至少 {min_queries} 個，實得 {len(queries)} 個）")
    return queries[:max_queries]


def write_expansions(
    records: Iterable[tuple[str, list[str]] | Mapping[str, object]],
    path: str | Path,
) -> Path:
    """將問法寫成 JSONL，每行格式：{"chunk_id": "...", "queries": ["...", ...]}。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    lines: list[str] = []
    for rec in records:
        if isinstance(rec, Mapping):
            chunk_id = str(rec["chunk_id"])
            queries = rec["queries"]
            row: dict[str, object] = {"chunk_id": chunk_id, "queries": _require_str_list(queries)}
            if rec.get("text_hash") is not None:
                row["text_hash"] = str(rec["text_hash"])
            if rec.get("prompt_version") is not None:
                row["prompt_version"] = str(rec["prompt_version"])
        else:
            chunk_id, queries = rec
            row = {"chunk_id": chunk_id, "queries": _require_str_list(queries)}
        lines.append(json.dumps(row, ensure_ascii=False))
    text = "\n".join(lines) + ("\n" if lines else "")
    # 固定輸出 LF，各平台產生的位元組才一致
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    tmp_path.replace(out_path)
    return out_path


def load_expansion_records(path: str | Path) -> dict[str, ExpansionRecord]:
    """讀取 expansions.jsonl，保留 text_hash 與 prompt_version 等中繼欄位。"""
    in_path = Path(path)
    result: dict[str, ExpansionRecord] = {}
    for no, line in enumerate(in_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{in_path}:{no} 不是合法 JSON：{exc}") from exc
        if not isinstance(obj, dict) or "chunk_id" not in obj or "queries" not in obj:
            raise ValueError(f"{in_path}:{no} 格式錯誤，需包含 chunk_id 與 queries")
        cid = obj["chunk_id"]
        if not isinstance(cid, str):
            raise ValueError(f"{in_path}:{no} 'chunk_id' 必須是字串")
        if cid in result:
            raise ValueError(f"{in_path}:{no} 重複的 chunk_id：{cid}")
        try:
            queries = _require_str_list(obj["queries"])
        except ValueError as exc:
            raise ValueError(f"{in_path}:{no} {exc}") from exc
        th = obj.get("text_hash")
        pv = obj.get("prompt_version")
        result[cid] = ExpansionRecord(
            queries=queries,
            text_hash=th if isinstance(th, str) else None,
            prompt_version=pv if isinstance(pv, str) else None,
        )
    return result


def load_expansions(path: str | Path) -> dict[str, list[str]]:
    """讀取 expansions.jsonl，回傳 {chunk_id: queries}。檔案不存在時丟 FileNotFoundError。"""
    return {cid: rec.queries for cid, rec in load_expansion_records(path).items()}


def load_query_lookup(path: str | Path) -> Callable[[Chunk], list[str]]:
    """讀 expansions.jsonl，回傳「條文 → 問法」的查詢函式，給檢索建索引用。

    條文修訂後（text_hash 和現在的條文不符）回傳空串列，不用舊條文的問法；
    沒有紀錄的條文也回傳空串列。沒記 text_hash 的舊紀錄照用。
    檔案不存在時丟 FileNotFoundError。
    """
    records = load_expansion_records(path)

    def lookup(chunk: Chunk) -> list[str]:
        rec = records.get(chunk.chunk_id)
        if rec is None or (rec.text_hash is not None and rec.text_hash != chunk_text_hash(chunk)):
            return []
        return list(rec.queries)

    return lookup


def coverage_problems(
    chunks: Sequence[Chunk],
    expansions: Mapping[str, list[str] | ExpansionRecord],
    *,
    prompt_version: str = PROMPT_VERSION,
) -> list[str]:
    """問法檔和 chunks 對不上的地方，一類一句；空串列代表一一對應且都沒過期。

    缺問法或條文已變更的條文，正式版 bm25 只索引篇章名＋條文；prompt 版本不符只代表可以重產。
    """
    ids = {c.chunk_id for c in chunks}
    problems: list[str] = []
    if missing := sorted(ids - expansions.keys()):
        problems.append(f"缺少問法 {len(missing)} 條（例如 {missing[0]}）")
    if unknown := sorted(expansions.keys() - ids):
        problems.append(f"不在 chunks 的問法 {len(unknown)} 條（例如 {unknown[0]}）")
    stale_text = [
        c.chunk_id
        for c in chunks
        if isinstance(rec := expansions.get(c.chunk_id), ExpansionRecord)
        and rec.text_hash is not None
        and rec.text_hash != chunk_text_hash(c)
    ]
    if stale_text:
        problems.append(f"條文內容已變更 {len(stale_text)} 條（例如 {stale_text[0]}）")
    stale_prompt = [
        c.chunk_id
        for c in chunks
        if isinstance(rec := expansions.get(c.chunk_id), ExpansionRecord)
        and rec.prompt_version is not None
        and rec.prompt_version != prompt_version
    ]
    if stale_prompt:
        problems.append(f"prompt 版本不符 {len(stale_prompt)} 條（例如 {stale_prompt[0]}）")
    return problems


def _is_fresh(chunk: Chunk, entry: list[str] | ExpansionRecord, prompt_version: str) -> bool:
    """沒記錄的欄位（舊檔）視為相符，與 check_coverage 的判斷一致；有記錄才比對。"""
    if not isinstance(entry, ExpansionRecord):
        return True
    if entry.text_hash is not None and entry.text_hash != chunk_text_hash(chunk):
        return False
    return entry.prompt_version is None or entry.prompt_version == prompt_version


def select_todo(
    chunks: Sequence[Chunk],
    existing: Mapping[str, list[str] | ExpansionRecord],
    *,
    limit: int = 0,
    resume: bool = True,
    prompt_version: str = PROMPT_VERSION,
) -> list[Chunk]:
    """挑出本次要產生問法的條文。

    resume 為 True 時，僅略過 existing 中已有且 text_hash／prompt_version 皆相符的條文；
    limit 大於 0 時最多回傳 limit 條。
    """
    todo = [
        c
        for c in chunks
        if not (
            resume and c.chunk_id in existing and _is_fresh(c, existing[c.chunk_id], prompt_version)
        )
    ]
    return todo[:limit] if limit > 0 else todo


def record_to_dict(chunk: Chunk, entry: list[str] | ExpansionRecord) -> dict[str, object]:
    """將問法紀錄轉為可寫入 JSONL 的 dict。"""
    if isinstance(entry, ExpansionRecord):
        row: dict[str, object] = {"chunk_id": chunk.chunk_id, "queries": entry.queries}
        if entry.text_hash is not None:
            row["text_hash"] = entry.text_hash
        if entry.prompt_version is not None:
            row["prompt_version"] = entry.prompt_version
        return row
    return {"chunk_id": chunk.chunk_id, "queries": entry}


def fill_expansions(
    chunks: Sequence[Chunk],
    existing: Mapping[str, list[str] | ExpansionRecord],
    todo: Sequence[Chunk],
    generate: Callable[[Chunk], list[str]],
    path: str | Path,
    *,
    flush_every: int = 20,
    on_flush: Callable[[int], None] | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> int:
    """逐條產生問法並與 existing 合併寫檔，回傳寫出的行數。

    輸出依 chunks 的順序；todo 為空時不寫檔。
    existing 含不在 chunks 內的 chunk_id 時丟出 ValueError，避免誤覆寫不同資料集的檔案。
    每 flush_every 條寫一次檔並以已完成數呼叫 on_flush。
    generate 丟出例外或被中斷時，先寫出已完成的部分再往外丟。
    """
    chunk_ids = {c.chunk_id for c in chunks}
    extra = [cid for cid in existing if cid not in chunk_ids]
    if extra:
        raise ValueError(
            f"existing 有 {len(extra)} 筆不在 chunks 裡（例如 {extra[0]}），"
            "請檢查 --chunks 與 --out 是否配對"
        )
    if not todo:
        return sum(1 for c in chunks if c.chunk_id in existing)

    results: dict[str, list[str] | ExpansionRecord] = dict(existing)

    def flush() -> int:
        rows = [record_to_dict(c, results[c.chunk_id]) for c in chunks if c.chunk_id in results]
        write_expansions(rows, path)
        return len(rows)

    try:
        for done, chunk in enumerate(todo, start=1):
            results[chunk.chunk_id] = ExpansionRecord(
                queries=generate(chunk),
                text_hash=chunk_text_hash(chunk),
                prompt_version=prompt_version,
            )
            if done % flush_every == 0 or done == len(todo):
                flush()
                if on_flush is not None:
                    on_flush(done)
    finally:
        written = flush()
    return written
