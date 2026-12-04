"""統計條文之間的重複內容，輸出 Markdown 報告給 ② 評估去重、給 ④ 檢查 qrels。

用法（在 repo 根目錄執行）：
  uv run python scripts/dup_report.py
  uv run python scripts/dup_report.py --qrels eval/dev.qrels

報告預設寫到 .cache/dup-report.md（不進 git），開頭記錄日期與 chunks.jsonl 的 sha256。
chunks.jsonl 或 qrels 改版後重跑，和舊報告比對總數與「qrels 部分標註」一節。
加 --qrels 時另列兩份清單：同組標了兩條以上的題目（給 ② 評估同文折疊），
以及只標部分的題目（給 ④ 檢查）。後者只是候選：題目指定學制時，只標其中一條是正確的。

只讀 chunks，不刪改資料。比對前去掉所有空白，PDF 排版換行不影響結果。
"""

import argparse
import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import date
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

from regrag.evaluation.run_eval import Qrels, load_qrels
from regrag.ingest import load_chunks
from regrag.schemas import Chunk

MIN_SENTENCE_LEN = 15
SIMILAR_THRESHOLD = 0.9
DELEGATING_PHRASES = ("另訂之", "另定之")
LOOSE_DELEGATING_PHRASES = ("另訂", "另定")
TOP_SENTENCES = 5
TOP_PAIRS = 20

_SPACE_RE = re.compile(r"\s+")

DuplicateSentences = list[tuple[str, list[str]]]
SimilarPairs = list[tuple[str, str, float]]


def _bare(text: str) -> str:
    return _SPACE_RE.sub("", text)


def split_sentences(text: str) -> list[str]:
    """依「。」切句並去掉所有空白，回傳非空句子。"""
    return [s for s in (_bare(part) for part in text.split("。")) if s]


def find_duplicate_sentences(
    chunks: Iterable[Chunk], min_len: int = MIN_SENTENCE_LEN
) -> DuplicateSentences:
    """找出出現在兩條以上不同 chunk 的長句。

    回傳 (句子, chunk_id 清單)，依涉及條數由多到少排序，同數依句子首次出現的順序。
    """
    owners: dict[str, list[str]] = {}
    for chunk in chunks:
        for sentence in split_sentences(chunk.text):
            if len(sentence) < min_len:
                continue
            ids = owners.setdefault(sentence, [])
            if chunk.chunk_id not in ids:
                ids.append(chunk.chunk_id)
    dups = [(s, ids) for s, ids in owners.items() if len(ids) >= 2]
    # sorted 是穩定排序，同數時保留首次出現的順序
    return sorted(dups, key=lambda item: -len(item[1]))


def count_chunk_pairs(dups: DuplicateSentences) -> int:
    """計算共用至少一個重複句的 chunk 對數，不分順序。"""
    pairs = {tuple(sorted(p)) for _, ids in dups for p in combinations(ids, 2)}
    return len(pairs)


def _different_section(a: Chunk, b: Chunk) -> bool:
    return a.doc_id != b.doc_id or a.chapter != b.chapter


def _similarity(a: str, b: str, threshold: float) -> float | None:
    """回傳 a 與 b 的相似度；確定低於 threshold 時提早回傳 None。"""
    if 2 * min(len(a), len(b)) / (len(a) + len(b)) < threshold:
        return None
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    if matcher.real_quick_ratio() < threshold or matcher.quick_ratio() < threshold:
        return None
    ratio = matcher.ratio()
    return ratio if ratio >= threshold else None


def find_similar_pairs(
    chunks: Sequence[Chunk], threshold: float = SIMILAR_THRESHOLD
) -> SimilarPairs:
    """列出不同法規或不同篇章之間相似度達 threshold 的條文對。

    相似度為去空白後的 SequenceMatcher.ratio。每對依 chunks 原順序排前後，
    整體依相似度由高到低、再依 chunks 原順序排序。
    """
    bare = [_bare(c.text) for c in chunks]
    found: list[tuple[float, int, int]] = []
    for i, j in combinations(range(len(chunks)), 2):
        if not bare[i] or not bare[j] or not _different_section(chunks[i], chunks[j]):
            continue
        ratio = _similarity(bare[i], bare[j], threshold)
        if ratio is not None:
            found.append((ratio, i, j))
    found.sort(key=lambda f: (-f[0], f[1], f[2]))
    return [(chunks[i].chunk_id, chunks[j].chunk_id, ratio) for ratio, i, j in found]


def find_delegating_chunks(
    chunks: Iterable[Chunk], phrases: Sequence[str] = DELEGATING_PHRASES
) -> list[str]:
    """回傳 text 含任一 phrases 的 chunk_id，依 chunks 原順序。"""
    return [c.chunk_id for c in chunks if any(p in _bare(c.text) for p in phrases)]


def identical_groups(chunks: Sequence[Chunk], pairs: SimilarPairs | None = None) -> list[list[str]]:
    """把不同法規或篇章之間文字完全相同的條文分組，回傳 2 條以上的組。

    pairs 為 find_similar_pairs 的結果；不給時重新計算。組內依 chunks 原順序。
    """
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b, ratio in find_similar_pairs(chunks) if pairs is None else pairs:
        if ratio == 1.0:
            parent[root(a)] = root(b)
    groups: dict[str, list[str]] = defaultdict(list)
    for c in chunks:
        if c.chunk_id in parent:
            groups[root(c.chunk_id)].append(c.chunk_id)
    return list(groups.values())


def _labeled(groups: list[list[str]], qrels: Qrels) -> list[tuple[str, list[str], list[str]]]:
    """回傳 (qid, 標了的, 沒標的)，只含至少標到一條的組。"""
    found: list[tuple[str, list[str], list[str]]] = []
    for group in groups:
        for qid in sorted(qrels):
            labeled = [cid for cid in group if cid in qrels[qid]]
            if labeled:
                found.append((qid, labeled, [cid for cid in group if cid not in qrels[qid]]))
    return found


def partial_labels(groups: list[list[str]], qrels: Qrels) -> list[str]:
    """列出只標到相同條文組其中幾條的題目，供 ④ 判斷是否漏標。"""
    return [
        f"- {qid}：標了 {', '.join(labeled)}，沒標 {', '.join(missing)}"
        for qid, labeled, missing in _labeled(groups, qrels)
        if missing
    ]


def multi_labels(groups: list[list[str]], qrels: Qrels) -> list[str]:
    """列出同一組相同條文標了兩條以上的題目。同文折疊會讓這些題目的 Recall 下降。"""
    return [
        f"- {qid}：標了 {', '.join(labeled)}（整組 {len(labeled) + len(missing)} 條）"
        for qid, labeled, missing in _labeled(groups, qrels)
        if len(labeled) >= 2
    ]


def render_report(
    chunks: Sequence[Chunk],
    source: str = "",
    qrels: Qrels | None = None,
    qrels_source: str = "",
) -> str:
    """產生重複內容統計報告的 Markdown 全文。

    source 寫在開頭的產生方式。有 qrels 時加上兩份 qrels 清單，qrels_source 寫在段落標題。
    """
    dups = find_duplicate_sentences(chunks)
    dup_chunks = {cid for _, ids in dups for cid in ids}
    pairs = find_similar_pairs(chunks)
    exact = sum(1 for _, _, ratio in pairs if ratio == 1.0)
    delegating = find_delegating_chunks(chunks)
    loose = find_delegating_chunks(chunks, LOOSE_DELEGATING_PHRASES)
    by_id = {c.chunk_id: c for c in chunks}
    doc_count = len({c.doc_id for c in chunks})
    pct = round(SIMILAR_THRESHOLD * 100)

    lines = [
        "# 重複內容統計報告",
        "",
        f"> 產生方式：{source}",
        "",
        f"- 總條文數：{len(chunks)} 條（{doc_count} 份法規）",
        f"- 重複長句數（≥ {MIN_SENTENCE_LEN} 字）：{len(dups)} 句，"
        f"涉及 {len(dup_chunks)} 條、{count_chunk_pairs(dups)} 對 chunk",
        f"- 跨篇／跨法規相似度 ≥ {pct}% 條文對：{len(pairs)} 對"
        f"（完全相同 {exact} 對、高度相似 {len(pairs) - exact} 對）",
        f"- 含「另訂之」「另定之」條文：{len(delegating)} 條"
        f"（只比對「另訂」「另定」時 {len(loose)} 條）",
        "",
        "## 給 ② 的提醒",
        "",
    ]
    groups = identical_groups(chunks, pairs) if qrels is not None else []
    if qrels is None:
        lines.append(
            "- 加上 `--qrels` 重跑，才會列出把多條相同條文都標為相關的題目。"
            "② 評估去重或同文折疊時要看這些題目。"
        )
    else:
        lines.append("同一組相同條文標了兩條以上的題目。同文折疊會讓這些題目的 Recall 下降：")
        lines.append("")
        lines += multi_labels(groups, qrels) or ["- 沒有發現"]
    lines += [
        "",
        f"## 重複最多的 {TOP_SENTENCES} 組長句",
        "",
    ]
    for no, (sentence, ids) in enumerate(dups[:TOP_SENTENCES], start=1):
        lines.append(f"{no}. （{len(ids)} 條）`{sentence}`")
        lines.append(f"   - chunk_id：{', '.join(ids)}")
    lines += [
        "",
        f"## 跨篇／跨法規相似度 ≥ {pct}% 條文對（前 {TOP_PAIRS} 對）",
        "",
        "| 條文 A | 條文 B | 相似度 |",
        "|---|---|---|",
    ]
    lines += [f"| `{a}` | `{b}` | {ratio:.1%} |" for a, b, ratio in pairs[:TOP_PAIRS]]
    lines += ["", "## 含「另訂之」「另定之」條文", ""]
    for cid in delegating:
        chunk = by_id[cid]
        lines.append(f"- `{cid}`（{chunk.doc_title} {chunk.article_no}）")
    if qrels is not None:
        lines += ["", f"## qrels 部分標註（{qrels_source}）", ""]
        lines += partial_labels(groups, qrels) or ["- 沒有發現"]
    return "\n".join(lines) + "\n"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def main(argv: list[str] | None = None) -> int:
    """命令列入口：讀 chunks，寫出報告。"""
    argp = argparse.ArgumentParser(description="產生重複內容統計報告")
    argp.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    argp.add_argument("--out", type=Path, default=Path(".cache/dup-report.md"))
    argp.add_argument(
        "--qrels", type=Path, help="另外列出相同條文組的標註情形：標了兩條以上、只標部分"
    )
    args = argp.parse_args(argv)

    chunks = load_chunks(args.chunks)
    command = "uv run python scripts/dup_report.py"
    qrels = None
    qrels_source = ""
    if args.qrels is not None:
        qrels = load_qrels(args.qrels)
        command += f" --qrels {args.qrels.as_posix()}"
        qrels_source = f"`{args.qrels.as_posix()}` sha256 `{_digest(args.qrels)}`"
    source = (
        f"`{command}`。日期 {date.today()}，"
        f"`{args.chunks.as_posix()}` sha256 `{_digest(args.chunks)}`。"
    )
    report = render_report(chunks, source, qrels, qrels_source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # 固定輸出 LF，各平台產生的位元組才一致
    args.out.write_text(report, encoding="utf-8", newline="\n")
    print(f"已寫出 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
