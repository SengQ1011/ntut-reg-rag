"""④ 引用驗證（#27）：拿 LLM 回答的 citations 對 dev set 的 qrels，算引用對不對。

用法（在 repo 根目錄，要先開好 Ollama 或設好 Gemini key）：
  uv run python -m regrag.evaluation.citation_eval                 # 跑整個 dev set
  uv run python -m regrag.evaluation.citation_eval --backend gemini
  uv run python -m regrag.evaluation.citation_eval --answers eval/runs/citation-....answers.jsonl
    （不呼叫 LLM，重算已存的回答）

會呼叫 LLM，所以不放進 pytest；pytest 只測下面的計算函式。
不可以拿 eval/holdout.* 跑（holdout 不能用來調系統）。

輸出到 --out-dir（預設 eval/runs/），檔名含日期與模型：
- citation-{日期}-{模型}.answers.jsonl：每題的原始 Answer（或錯誤），之後可用 --answers 重算
  （跑的過程中逐題寫進 citation-{日期}-{backend}.partial.jsonl，跑完才改名；
  中途中斷時可以用 --answers 讀 .partial 檔，算已跑完的題目）
- citation-{日期}-{模型}.md：總表與逐題表
- 同名檔已存在時檔名加 -2、-3…，不覆蓋之前的回答

指標（只看前 k 條檢索結果與 LLM 的引用）：
- 引用精確率：可答題被引用的條文中，qrels 分數 >= 1 的比例（所有引用合併計算）
- 引到關鍵條文：可答題中，至少引用一條 2 分條文的題數比例
- 每題歸類：引到關鍵條文／LLM 漏引（前 k 條有 2 分條文但沒引）／
  檢索沒找到（前 k 條沒有 2 分條文，不論 LLM 有沒有拒答）／誤拒（前 k 條有 2 分條文，LLM 卻拒答）
- 引用精確率的對照：同一批題目前 k 條檢索結果裡 qrels >= 1 的比例，等於從前 k 條隨便挑的期望精確率
- 拒答：無解題被拒答的比例；可答題被拒答的比例（不分原因）
- LLM 逾時、輸出解析失敗等例外記成「錯誤」，不算拒答，也不計入上面的分母

嚴格與寬鬆兩種算法：嚴格只認 qrels 裡的 chunk_id；寬鬆把同一部法規（同 doc_id）裡
內文一字不差（去掉空白後相同）的條文視為同一條，取組內最高分。不同法規的相同條文
（例如「本要點經教務會議通過後實施」）不算同一條，引到別部法規就是引錯。
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from regrag.evaluation import load_queries
from regrag.evaluation.request_log import parse_answer
from regrag.evaluation.run_eval import MAX_GRADE, load_qrels
from regrag.ingest import load_chunks
from regrag.schemas import Answer, Chunk, DevQuery

Grades = dict[str, int]  # chunk_id → qrels 分數（1 或 2）
AnswerFn = Callable[[str], Answer]

_SPACE_RE = re.compile(r"\s+")
_NOTE_MAX = 120  # 逐題表備註欄最多幾個字
HOLDOUT_QID_PREFIX = "holdout-"

# 每題歸類
KEY_CITED = "引到關鍵條文"
LLM_MISS = "LLM 漏引"
RETRIEVAL_MISS = "檢索沒找到"
WRONG_REFUSAL = "誤拒"
CORRECT_REFUSAL = "正確拒答"
NOT_REFUSED = "沒拒答"
ERROR = "錯誤"


# ---------- 同文條文 ----------


def same_text_groups(chunks: Iterable[Chunk]) -> dict[str, frozenset[str]]:
    """chunk_id → 同一部法規（同 doc_id）裡內文一字不差的 chunk_id，含自己。

    「一字不差」指去掉所有空白後相同。
    """
    by_text: dict[tuple[str, str], set[str]] = defaultdict(set)
    for c in chunks:
        by_text[(c.doc_id, _SPACE_RE.sub("", c.text))].add(c.chunk_id)
    return {cid: frozenset(ids) for ids in by_text.values() for cid in ids}


def lenient_grades(grades: Mapping[str, int], groups: Mapping[str, frozenset[str]]) -> Grades:
    """寬鬆算法：已標條文的同文副本也給同樣的分數；同組有不同分數時取最高。"""
    out: Grades = {}
    for cid, grade in grades.items():
        for other in groups.get(cid, frozenset({cid})):
            out[other] = max(out.get(other, 0), grade)
    return out


# ---------- 每題 ----------


@dataclass(frozen=True)
class QueryCheck:
    qid: str
    qtype: str
    answerable: bool
    refused: bool = False
    refusal_reason: str | None = None
    cited: tuple[str, ...] = ()
    cited_relevant: int = 0  # 引用中 qrels >= 1 的條數
    key_cited: bool = False  # 至少引用一條 2 分條文
    key_in_topk: bool = False  # 前 k 條檢索結果裡有 2 分條文
    topk: int = 0  # 前 k 條檢索結果的條數
    topk_relevant: int = 0  # 其中 qrels >= 1 的條數
    error: str | None = None

    @property
    def outcome(self) -> str:
        if self.error is not None:
            return ERROR
        if not self.answerable:
            return CORRECT_REFUSAL if self.refused else NOT_REFUSED
        if not self.key_in_topk:  # 前 k 條就沒有 2 分條文，拒答也是檢索的問題
            return RETRIEVAL_MISS
        if self.refused:
            return WRONG_REFUSAL
        return KEY_CITED if self.key_cited else LLM_MISS


def check_answer(query: DevQuery, answer: Answer, grades: Mapping[str, int]) -> QueryCheck:
    """對一題的回答算引用指標。grades 是這題的 qrels（嚴格或寬鬆版）。"""
    cited = tuple(c.chunk_id for c in answer.citations)
    topk = [h.chunk_id for h in answer.retrieval.hits]
    return QueryCheck(
        qid=query.qid,
        qtype=query.qtype,
        answerable=query.answerable,
        refused=answer.refused,
        refusal_reason=answer.refusal_reason,
        cited=cited,
        cited_relevant=sum(1 for c in cited if grades.get(c, 0) >= 1),
        key_cited=any(grades.get(c, 0) == MAX_GRADE for c in cited),
        key_in_topk=any(grades.get(c, 0) == MAX_GRADE for c in topk),
        topk=len(topk),
        topk_relevant=sum(1 for c in topk if grades.get(c, 0) >= 1),
    )


def error_check(query: DevQuery, error: str) -> QueryCheck:
    return QueryCheck(qid=query.qid, qtype=query.qtype, answerable=query.answerable, error=error)


# ---------- 總表 ----------


@dataclass(frozen=True)
class Summary:
    answerable: int  # 可答題數（不含錯誤）
    unanswerable: int  # 無解題數（不含錯誤）
    errors: int
    citations: int  # 可答且有回答的題目，引用總條數
    citations_relevant: int
    topk: int  # 同一批題目（可答且有回答）前 k 條的總條數
    topk_relevant: int
    answerable_refused: int  # 可答題被拒答的題數（不分原因）
    outcomes: Mapping[str, int]

    def rate(self, num: int, den: int) -> float | None:
        return num / den if den else None

    @property
    def citation_precision(self) -> float | None:
        return self.rate(self.citations_relevant, self.citations)

    @property
    def topk_precision(self) -> float | None:
        """引用精確率的對照：從前 k 條隨便挑一條，是相關條文的機率。"""
        return self.rate(self.topk_relevant, self.topk)

    @property
    def key_cited_rate(self) -> float | None:
        return self.rate(self.outcomes.get(KEY_CITED, 0), self.answerable)

    @property
    def llm_miss_rate(self) -> float | None:
        """前 k 條有 2 分條文、也有回答的題目裡，LLM 沒引到的比例。"""
        hit = self.outcomes.get(KEY_CITED, 0) + self.outcomes.get(LLM_MISS, 0)
        return self.rate(self.outcomes.get(LLM_MISS, 0), hit)

    @property
    def refusal_rate(self) -> float | None:
        return self.rate(self.outcomes.get(CORRECT_REFUSAL, 0), self.unanswerable)

    @property
    def wrong_refusal_rate(self) -> float | None:
        return self.rate(self.answerable_refused, self.answerable)


def summarize(checks: Sequence[QueryCheck]) -> Summary:
    ok = [c for c in checks if c.error is None]
    answered = [c for c in ok if c.answerable and not c.refused]
    return Summary(
        answerable=sum(1 for c in ok if c.answerable),
        unanswerable=sum(1 for c in ok if not c.answerable),
        errors=len(checks) - len(ok),
        citations=sum(len(c.cited) for c in answered),
        citations_relevant=sum(c.cited_relevant for c in answered),
        topk=sum(c.topk for c in answered),
        topk_relevant=sum(c.topk_relevant for c in answered),
        answerable_refused=sum(1 for c in ok if c.answerable and c.refused),
        outcomes=Counter(c.outcome for c in checks),
    )


# ---------- 跑 dev set ----------


@dataclass(frozen=True)
class Collected:
    query: DevQuery
    answer: Answer | None
    error: str | None = None


def collect(
    queries: Sequence[DevQuery],
    answer_fn: AnswerFn,
    progress: Callable[[str], None] = lambda _: None,
    on_item: Callable[[Collected], None] = lambda _: None,
) -> list[Collected]:
    """逐題呼叫 answer_fn。例外記成錯誤（不是拒答），繼續跑下一題。

    on_item 每題跑完就呼叫一次（例如馬上寫檔），中途被中斷時已跑完的題目不會遺失。
    """
    out: list[Collected] = []
    for i, q in enumerate(queries, start=1):
        progress(f"[{i}/{len(queries)}] {q.qid}")
        try:
            item = Collected(q, answer_fn(q.query))
        except Exception as exc:  # noqa: BLE001 — 任何失敗都要記下來，不能中斷整批
            item = Collected(q, None, f"{type(exc).__name__}: {exc}")
        on_item(item)
        out.append(item)
    return out


def check_all(
    collected: Sequence[Collected],
    qrels: Mapping[str, Mapping[str, int]],
    groups: Mapping[str, frozenset[str]] | None = None,
) -> list[QueryCheck]:
    """groups 為 None 時用嚴格算法，給同文分組時用寬鬆算法。"""
    checks: list[QueryCheck] = []
    for item in collected:
        if item.answer is None:
            checks.append(error_check(item.query, item.error or "沒有回答"))
            continue
        grades = dict(qrels.get(item.query.qid, {}))
        if groups is not None:
            grades = lenient_grades(grades, groups)
        checks.append(check_answer(item.query, item.answer, grades))
    return checks


def answer_line(item: Collected) -> str:
    """回答檔的一行（不含換行）：有回答存 Answer，失敗存錯誤訊息。"""
    row: dict[str, object] = {"qid": item.query.qid}
    if item.answer is not None:
        row["answer"] = item.answer.model_dump(mode="json")
    else:
        row["error"] = item.error
    return json.dumps(row, ensure_ascii=False)


def dump_answers(collected: Sequence[Collected], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for item in collected:
            f.write(answer_line(item) + "\n")


def load_answers(path: Path, queries: Sequence[DevQuery]) -> list[Collected]:
    """讀 dump_answers 存的檔；舊檔的拒答缺 refusal_reason 時照 #35 的規則補。"""
    by_qid = {q.qid: q for q in queries}
    out: list[Collected] = []
    seen: set[str] = set()
    for no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        item = _answer_item(line, by_qid, f"{path}:{no}")
        if item.query.qid in seen:
            raise ValueError(f"{path}:{no} 的 {item.query.qid} 重複出現")
        seen.add(item.query.qid)
        out.append(item)
    return out


def _answer_item(line: str, by_qid: Mapping[str, DevQuery], where: str) -> Collected:
    """回答檔的一行轉成 Collected；任何格式問題都丟帶檔名與行號（where）的 ValueError。"""
    try:
        row = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{where} 不是合法的 JSON：{exc}") from exc
    if not isinstance(row, dict) or not isinstance(row.get("qid"), str):
        raise ValueError(f"{where} 缺少 qid")
    q = by_qid.get(row["qid"])
    if q is None:
        raise ValueError(f"{where} 的 {row['qid']} 不在題目檔裡")
    if "answer" not in row:
        return Collected(q, None, row.get("error") or "沒有回答")
    try:
        answer, _ = parse_answer(row["answer"])
    except ValueError as exc:  # pydantic.ValidationError 是 ValueError 的子類別
        raise ValueError(f"{where} 的 answer 不合合約：{exc}") from exc
    return Collected(q, answer)


# ---------- 報告 ----------


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _cell(text: str) -> str:
    """放進 markdown 表格的一格：換行改空白、| 跳脫，太長截斷。"""
    flat = " ".join(text.split())
    if len(flat) > _NOTE_MAX:
        flat = flat[: _NOTE_MAX - 1] + "…"
    return flat.replace("|", "\\|")


def render_report(
    strict: Sequence[QueryCheck],
    lenient: Sequence[QueryCheck],
    *,
    title: str,
    meta: Mapping[str, str],
) -> str:
    s, w = summarize(strict), summarize(lenient)
    lines = [f"# {title}", ""]
    lines += [f"- {k}：{v}" for k, v in meta.items()]
    lines += [
        "",
        "## 總表",
        "",
        "| 指標 | 嚴格 | 寬鬆 | 分母 |",
        "|---|---:|---:|---|",
        f"| 引用精確率 | {_pct(s.citation_precision)} | {_pct(w.citation_precision)} "
        f"| 可答且有回答的題目，引用共 {s.citations} 條 |",
        f"| （對照）前 k 條的相關比例 | {_pct(s.topk_precision)} | {_pct(w.topk_precision)} "
        f"| 同一批題目的前 k 條，共 {s.topk} 條 |",
        f"| 引到關鍵條文 | {_pct(s.key_cited_rate)} | {_pct(w.key_cited_rate)} "
        f"| 可答題 {s.answerable} 題 |",
        f"| LLM 漏引 | {_pct(s.llm_miss_rate)} | {_pct(w.llm_miss_rate)} "
        "| 前 k 條有 2 分條文、也有回答的題目 |",
        f"| 無解題拒答 | {_pct(s.refusal_rate)} | — | 無解題 {s.unanswerable} 題 |",
        f"| 可答題被拒答 | {_pct(s.wrong_refusal_rate)} | — | 可答題 {s.answerable} 題 |",
        "",
        "每題歸類（題數，嚴格／寬鬆）：",
        "",
        "| 歸類 | 嚴格 | 寬鬆 |",
        "|---|---:|---:|",
    ]
    for name in (KEY_CITED, LLM_MISS, RETRIEVAL_MISS, WRONG_REFUSAL, CORRECT_REFUSAL):
        lines.append(f"| {name} | {s.outcomes.get(name, 0)} | {w.outcomes.get(name, 0)} |")
    lines.append(f"| {NOT_REFUSED} | {s.outcomes.get(NOT_REFUSED, 0)} | — |")
    lines.append(f"| {ERROR} | {s.errors} | — |")
    lines += [
        "",
        "## 逐題",
        "",
        "| 題號 | 題型 | 歸類（嚴格） | 歸類（寬鬆） | 引用數 "
        "| 引用正確（嚴格／寬鬆） | 拒答原因／錯誤 |",
        "|---|---|---|---|---:|---|---|",
    ]
    for a, b in zip(strict, lenient, strict=True):
        note = _cell(a.error or a.refusal_reason or "")
        lines.append(
            f"| {a.qid} | {a.qtype} | {a.outcome} | {b.outcome} | {len(a.cited)} "
            f"| {a.cited_relevant}／{b.cited_relevant} | {note} |"
        )
    lines += [
        "",
        "## 限制",
        "",
        "- 這些數字只代表 LLM 引用和人工標註一致的程度，不能證明回答真的是根據那條寫的。",
        "- 無解題題數很少，拒答率的樣本很小。",
        "- 產品沒有固定 LLM 的 temperature，同一題重跑結果可能不同。",
        "",
    ]
    return "\n".join(lines)


def _slug(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z.-]+", "-", text).strip("-") or "unknown"


def free_stem(out_dir: Path, stem: str, suffixes: Sequence[str]) -> str:
    """回傳 out_dir 裡還沒被用過的檔名主幹：stem、stem-2、stem-3…（每個 suffix 都不存在才算）。"""
    candidate, n = stem, 1
    while any((out_dir / f"{candidate}{s}").exists() for s in suffixes):
        n += 1
        candidate = f"{stem}-{n}"
    return candidate


def holdout_problem(paths: Iterable[str | Path | None], queries: Sequence[DevQuery]) -> str | None:
    """有用到 holdout 時回傳原因，沒有就回傳 None。看檔名，也看題號（防改名的副本）。"""
    for p in paths:
        if p is not None and "holdout" in Path(p).name:
            return f"{Path(p).name} 是 holdout"
    hits = [q.qid for q in queries if q.qid.startswith(HOLDOUT_QID_PREFIX)]
    if hits:
        return f"題目裡有 holdout 的題號（{hits[0]} 等 {len(hits)} 題）"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="引用驗證：LLM 的引用對 dev qrels")
    ap.add_argument("--queries", default="eval/dev.jsonl")
    ap.add_argument("--qrels", default="eval/dev.qrels")
    ap.add_argument("--chunks", default="data/chunks.jsonl", help="寬鬆算法找同文條文用")
    ap.add_argument("--k", type=int, default=5, help="answer() 的 k，預設和網頁一樣是 5")
    ap.add_argument("--backend", choices=("ollama", "gemini"), default="ollama")
    ap.add_argument("--answers", type=Path, help="重算已存的 .answers.jsonl，不呼叫 LLM")
    ap.add_argument("--out-dir", type=Path, default=Path("eval/runs"))
    args = ap.parse_args(argv)

    if problem := holdout_problem((args.queries, args.qrels, args.answers), []):
        ap.error(f"不可以拿 holdout 跑引用驗證（holdout 不能用來調系統）：{problem}")

    queries = load_queries(args.queries)
    if problem := holdout_problem((), queries):
        ap.error(f"不可以拿 holdout 跑引用驗證（holdout 不能用來調系統）：{problem}")
    qrels = load_qrels(args.qrels)
    groups = same_text_groups(load_chunks(args.chunks))

    if args.answers is not None:
        collected = load_answers(args.answers, queries)
        stem = args.answers.name.removesuffix(".answers.jsonl").removesuffix(".jsonl")
    else:
        from regrag.llm import answer  # 只有真的要跑時才載入 ③

        def answer_fn(q: str) -> Answer:
            return answer(q, k=args.k, backend=args.backend)

        # 每題跑完就寫進 .partial 檔；中途中斷時可以用 --answers 讀這個檔算已跑完的題目
        args.out_dir.mkdir(parents=True, exist_ok=True)
        partial_stem = free_stem(
            args.out_dir, f"citation-{date.today():%Y-%m-%d}-{args.backend}", [".partial.jsonl"]
        )
        partial = args.out_dir / f"{partial_stem}.partial.jsonl"
        with partial.open("w", encoding="utf-8", newline="\n") as f:

            def save(item: Collected) -> None:
                f.write(answer_line(item) + "\n")
                f.flush()

            collected = collect(
                queries, answer_fn, lambda m: print(m, file=sys.stderr, flush=True), save
            )
        models = {c.answer.model for c in collected if c.answer is not None}
        model = ",".join(sorted(models)) or args.backend
        stem = free_stem(
            args.out_dir,
            f"citation-{date.today():%Y-%m-%d}-{_slug(model)}",
            [".answers.jsonl", ".md"],
        )
        partial.replace(args.out_dir / f"{stem}.answers.jsonl")

    models = sorted({c.answer.model for c in collected if c.answer is not None})
    meta = {
        "題目": f"{args.queries}（{len(queries)} 題）",
        "有結果的題數": str(len(collected)),
        "qrels": str(args.qrels),
        "模型": "、".join(models) or "—",
        "k": str(args.k) if args.answers is None else "依存檔的檢索結果",
        "回答檔": f"{stem}.answers.jsonl",
    }
    report = render_report(
        check_all(collected, qrels),
        check_all(collected, qrels, groups),
        title=f"引用驗證 {stem}",
        meta=meta,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{stem}.md"
    out.write_text(report, encoding="utf-8", newline="\n")
    print(report)
    print(f"報告 → {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
