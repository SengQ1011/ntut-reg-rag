"""④ 引用驗證（regrag.evaluation.citation_eval）。只用假資料與假的 answer 函式，不呼叫 LLM。

fixtures：dev.jsonl 有 dev-001（可答）與 dev-002（無解）；
dev.qrels 只有 dev-001 → fake-xueze#art1（2 分）。
測試另外造一條和 fake-xueze#art1 內文相同（只差空白）的副本 fake-xueze#art9，用來測寬鬆算法。
"""

import json
from pathlib import Path

import pytest

from regrag.evaluation import citation_eval as ce
from regrag.evaluation import load_queries
from regrag.schemas import Answer, Chunk, Citation, DevQuery, RetrievalResult

FIX = Path(__file__).parent / "fixtures"
CLI = [
    "--queries",
    str(FIX / "dev.jsonl"),
    "--qrels",
    str(FIX / "dev.qrels"),
    "--chunks",
    str(FIX / "chunks.jsonl"),
]


@pytest.fixture
def queries() -> dict[str, DevQuery]:
    return {q.qid: q for q in load_queries(FIX / "dev.jsonl")}


@pytest.fixture
def chunks(fake_chunks: list[Chunk]) -> dict[str, Chunk]:
    xueze, xuanke = fake_chunks
    copy = xueze.model_copy(update={"chunk_id": "fake-xueze#art9", "text": f" {xueze.text}\n"})
    return {c.chunk_id: c for c in (xueze, xuanke, copy)}


def _answer(
    retrieval: RetrievalResult, cited: list[Chunk], refused: bool = False, model: str = "fake"
) -> Answer:
    return Answer(
        query=retrieval.query,
        answer="查無相關規定。" if refused else "回答",
        citations=[
            Citation(
                chunk_id=c.chunk_id,
                doc_title=c.doc_title,
                article_no=c.article_no,
                source_url=c.source_url,
            )
            for c in cited
        ],
        refused=refused,
        refusal_reason=("llm_refused" if retrieval.hits else "no_hits") if refused else None,
        model=model,
        retrieval=retrieval,
        latency_ms=1.0,
    )


# ---------- 同文條文 ----------


def test_same_text_groups_ignore_whitespace(chunks):
    groups = ce.same_text_groups(chunks.values())
    assert groups["fake-xueze#art1"] == {"fake-xueze#art1", "fake-xueze#art9"}
    assert groups["fake-xueze#art9"] == groups["fake-xueze#art1"]
    assert groups["fake-xuanke#art3"] == {"fake-xuanke#art3"}


def test_lenient_grades_copy_and_take_max(chunks):
    groups = ce.same_text_groups(chunks.values())
    assert ce.lenient_grades({"fake-xueze#art1": 2}, groups) == {
        "fake-xueze#art1": 2,
        "fake-xueze#art9": 2,
    }
    # 同組標了不同分數時，兩條都取最高
    both = ce.lenient_grades({"fake-xueze#art1": 1, "fake-xueze#art9": 2}, groups)
    assert both == {"fake-xueze#art1": 2, "fake-xueze#art9": 2}
    # 不在 chunks 裡的 id 照原樣保留
    assert ce.lenient_grades({"fake-x#art1": 1}, groups) == {"fake-x#art1": 1}


# ---------- 每題歸類 ----------


def test_outcomes_for_answerable(queries, chunks, make_retrieval):
    q = queries["dev-001"]
    key, other = chunks["fake-xueze#art1"], chunks["fake-xuanke#art3"]
    grades = {"fake-xueze#art1": 2}
    both = make_retrieval(q.query, [key, other])
    only_other = make_retrieval(q.query, [other])

    cited_key = ce.check_answer(q, _answer(both, [key, other]), grades)
    assert cited_key.outcome == ce.KEY_CITED
    assert (cited_key.cited_relevant, cited_key.key_cited, cited_key.key_in_topk) == (1, True, True)

    assert ce.check_answer(q, _answer(both, [other]), grades).outcome == ce.LLM_MISS
    assert ce.check_answer(q, _answer(only_other, [other]), grades).outcome == ce.RETRIEVAL_MISS
    assert ce.check_answer(q, _answer(both, [], refused=True), grades).outcome == ce.WRONG_REFUSAL
    # 前 k 條沒有 2 分條文時拒答，算檢索的問題，不算 LLM 誤拒
    assert ce.check_answer(q, _answer(only_other, [], refused=True), grades).outcome == (
        ce.RETRIEVAL_MISS
    )


def test_outcomes_for_unanswerable(queries, chunks, make_retrieval, empty_retrieval):
    q = queries["dev-002"]
    refused = ce.check_answer(q, _answer(empty_retrieval, [], refused=True), {})
    assert refused.outcome == ce.CORRECT_REFUSAL
    assert refused.refusal_reason == "no_hits"
    hits = make_retrieval(q.query, [chunks["fake-xuanke#art3"]])
    answered = ce.check_answer(q, _answer(hits, [chunks["fake-xuanke#art3"]]), {})
    assert answered.outcome == ce.NOT_REFUSED


def test_strict_vs_lenient_when_llm_cites_copy(queries, chunks, make_retrieval):
    """LLM 引了沒標的同文副本：嚴格算錯，寬鬆算對。"""
    q = queries["dev-001"]
    copy = chunks["fake-xueze#art9"]
    collected = [ce.Collected(q, _answer(make_retrieval(q.query, [copy]), [copy]))]
    qrels = {"dev-001": {"fake-xueze#art1": 2}}
    strict = ce.check_all(collected, qrels)
    lenient = ce.check_all(collected, qrels, ce.same_text_groups(chunks.values()))
    assert (strict[0].outcome, strict[0].cited_relevant) == (ce.RETRIEVAL_MISS, 0)
    assert (lenient[0].outcome, lenient[0].cited_relevant) == (ce.KEY_CITED, 1)


# ---------- 總表 ----------


def test_summarize_rates(queries, chunks, make_retrieval, empty_retrieval):
    a, u = queries["dev-001"], queries["dev-002"]
    key, other = chunks["fake-xueze#art1"], chunks["fake-xuanke#art3"]
    both = make_retrieval(a.query, [key, other])
    checks = [
        ce.check_answer(a, _answer(both, [key, other]), {"fake-xueze#art1": 2}),  # 引用 1/2 對
        ce.check_answer(a, _answer(both, [other]), {"fake-xueze#art1": 2}),  # LLM 漏引，0/1
        ce.check_answer(a, _answer(both, [], refused=True), {"fake-xueze#art1": 2}),  # 誤拒
        ce.check_answer(u, _answer(empty_retrieval, [], refused=True), {}),  # 正確拒答
        ce.error_check(a, "TimeoutError: 逾時"),  # 錯誤不進任何分母
    ]
    s = ce.summarize(checks)
    assert (s.answerable, s.unanswerable, s.errors) == (3, 1, 1)
    assert (s.citations, s.citations_relevant) == (3, 1)
    assert s.citation_precision == pytest.approx(1 / 3)
    assert s.key_cited_rate == pytest.approx(1 / 3)
    assert s.llm_miss_rate == pytest.approx(1 / 2)
    assert s.refusal_rate == 1.0
    assert s.wrong_refusal_rate == pytest.approx(1 / 3)


def test_summarize_empty_denominators_are_none(queries):
    s = ce.summarize([ce.error_check(queries["dev-001"], "boom")])
    assert s.citation_precision is None
    assert s.key_cited_rate is None
    assert s.llm_miss_rate is None
    assert s.refusal_rate is None


# ---------- 跑 dev set ----------


def test_collect_records_errors_and_continues(queries, retrieval):
    def answer_fn(query: str) -> Answer:
        if query == queries["dev-001"].query:
            raise TimeoutError("LLM 逾時")
        return _answer(retrieval, [], refused=True)

    got = ce.collect(list(queries.values()), answer_fn)
    assert got[0].answer is None and got[0].error == "TimeoutError: LLM 逾時"
    assert got[1].answer is not None and got[1].answer.refused
    # 例外記成錯誤，不是拒答
    checks = ce.check_all(got, {})
    assert [c.outcome for c in checks] == [ce.ERROR, ce.CORRECT_REFUSAL]


def test_dump_and_load_answers_roundtrip(tmp_path, queries, retrieval, fake_chunks):
    items = [
        ce.Collected(queries["dev-001"], _answer(retrieval, fake_chunks[:1])),
        ce.Collected(queries["dev-002"], None, "TimeoutError: x"),
    ]
    path = tmp_path / "x.answers.jsonl"
    ce.dump_answers(items, path)
    assert ce.load_answers(path, list(queries.values())) == items


def test_load_answers_fills_old_refusal_reason(tmp_path, queries, empty_retrieval):
    """#31 之前存的拒答沒有 refusal_reason，照 #35 的規則補。"""
    old = _answer(empty_retrieval, [], refused=True).model_dump(mode="json")
    del old["refusal_reason"]
    path = tmp_path / "old.answers.jsonl"
    path.write_text(json.dumps({"qid": "dev-002", "answer": old}) + "\n", encoding="utf-8")
    [item] = ce.load_answers(path, list(queries.values()))
    assert item.answer is not None and item.answer.refusal_reason == "no_hits"


def test_load_answers_rejects_unknown_qid(tmp_path, queries):
    path = tmp_path / "bad.answers.jsonl"
    path.write_text('{"qid": "dev-999", "error": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="dev-999"):
        ce.load_answers(path, list(queries.values()))


# ---------- CLI ----------


def test_cli_refuses_holdout(tmp_path):
    with pytest.raises(SystemExit):
        ce.main(["--queries", "eval/holdout.jsonl", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        ce.main([*CLI, "--qrels", "eval/holdout.qrels", "--out-dir", str(tmp_path)])


def test_cli_runs_with_fake_answer(tmp_path, monkeypatch, fake_chunks, make_retrieval, capsys):
    import regrag.llm

    def fake_answer(query: str, k: int = 5, backend: str = "ollama") -> Answer:
        if "養貓" in query:
            return _answer(make_retrieval(query, []), [], refused=True, model="fake:1b")
        return _answer(make_retrieval(query, fake_chunks), fake_chunks[:1], model="fake:1b")

    monkeypatch.setattr(regrag.llm, "answer", fake_answer)
    assert ce.main([*CLI, "--out-dir", str(tmp_path)]) == 0

    [answers] = tmp_path.glob("citation-*-fake-1b.answers.jsonl")
    report = answers.with_name(answers.name.replace(".answers.jsonl", ".md"))
    text = report.read_text(encoding="utf-8")
    assert "| 引用精確率 | 100.0% | 100.0% |" in text
    assert "| 無解題拒答 | 100.0% |" in text
    assert "| dev-001 | colloquial | 引到關鍵條文 | 引到關鍵條文 | 1 | 1／1 |  |" in text
    assert "| dev-002 | unanswerable | 正確拒答 | 正確拒答 | 0 | 0／0 | no_hits |" in text
    assert "引用驗證" in capsys.readouterr().out

    # 用 --answers 重算，不呼叫 LLM，結果相同
    monkeypatch.setattr(regrag.llm, "answer", None)
    out2 = tmp_path / "again"
    assert ce.main([*CLI, "--answers", str(answers), "--out-dir", str(out2)]) == 0
    again = (out2 / report.name).read_text(encoding="utf-8")
    assert again.split("## 總表")[1] == text.split("## 總表")[1]


def test_cli_keeps_partial_answers_when_interrupted(
    tmp_path, monkeypatch, fake_chunks, make_retrieval
):
    """跑到一半被中斷（例如 Ctrl+C），已跑完的題目留在 .partial 檔，可以用 --answers 算。"""
    import regrag.llm

    def fake_answer(query: str, k: int = 5, backend: str = "ollama") -> Answer:
        if "養貓" in query:
            raise KeyboardInterrupt
        return _answer(make_retrieval(query, fake_chunks), fake_chunks[:1], model="fake:1b")

    monkeypatch.setattr(regrag.llm, "answer", fake_answer)
    with pytest.raises(KeyboardInterrupt):
        ce.main([*CLI, "--out-dir", str(tmp_path)])
    [partial] = tmp_path.glob("citation-*-ollama.partial.jsonl")
    assert [json.loads(line)["qid"] for line in partial.read_text("utf-8").splitlines()] == [
        "dev-001"
    ]

    out = tmp_path / "report"
    assert ce.main([*CLI, "--answers", str(partial), "--out-dir", str(out)]) == 0
    [report] = out.glob("*.md")
    assert report.name.endswith(".partial.md")
    assert "- 有結果的題數：1" in report.read_text(encoding="utf-8")


def test_collect_calls_on_item_for_each_question(queries, retrieval):
    seen: list[str] = []
    ce.collect(
        list(queries.values()),
        lambda q: _answer(retrieval, [], refused=True),
        on_item=lambda item: seen.append(item.query.qid),
    )
    assert seen == ["dev-001", "dev-002"]


def test_topk_baseline_and_refusal_rate_count_all_refusals(queries, chunks, make_retrieval):
    """對照組：前 k 條裡相關的比例；可答題被拒答率不分原因（含檢索沒找到的拒答）。"""
    a = queries["dev-001"]
    key, other = chunks["fake-xueze#art1"], chunks["fake-xuanke#art3"]
    grades = {"fake-xueze#art1": 2}
    checks = [
        ce.check_answer(a, _answer(make_retrieval(a.query, [key, other]), [key]), grades),
        ce.check_answer(a, _answer(make_retrieval(a.query, [other]), [], refused=True), grades),
    ]
    s = ce.summarize(checks)
    # 只算有回答的那題：前 k 條 2 條、相關 1 條；LLM 引的 1 條是對的
    assert (s.topk, s.topk_relevant) == (2, 1)
    assert s.topk_precision == 0.5
    assert s.citation_precision == 1.0
    assert s.wrong_refusal_rate == 0.5
    assert s.outcomes[ce.RETRIEVAL_MISS] == 1


# ---------- 審查後補的測試 ----------


def test_same_text_groups_keep_regulations_apart(chunks):
    """不同法規（doc_id 不同）的相同條文不算同一條。"""
    xueze = chunks["fake-xueze#art1"]
    other_reg = xueze.model_copy(update={"chunk_id": "fake-xuanke#art99", "doc_id": "fake-xuanke"})
    groups = ce.same_text_groups([*chunks.values(), other_reg])
    assert groups["fake-xueze#art1"] == {"fake-xueze#art1", "fake-xueze#art9"}
    assert groups["fake-xuanke#art99"] == {"fake-xuanke#art99"}


def test_report_note_stays_in_one_cell(queries):
    q = queries["dev-001"]
    check = ce.error_check(q, "ValidationError: 2 errors\nanswer | 欄位錯誤\n" + "長" * 500)
    report = ce.render_report([check], [check], title="t", meta={})
    [row] = [line for line in report.splitlines() if line.startswith("| dev-001 ")]
    assert "ValidationError: 2 errors answer \\| 欄位錯誤" in row
    assert row.endswith("… |")
    assert len(row) < 300


def test_cell_escapes_and_truncates():
    assert ce._cell("a\r\nb | c") == "a b \\| c"
    assert ce._cell("") == ""
    long = ce._cell("x" * 500)
    assert len(long) == ce._NOTE_MAX and long.endswith("…")


def test_free_stem_skips_existing(tmp_path):
    assert ce.free_stem(tmp_path, "s", [".a", ".b"]) == "s"
    (tmp_path / "s.b").write_text("", encoding="utf-8")
    (tmp_path / "s-2.a").write_text("", encoding="utf-8")
    assert ce.free_stem(tmp_path, "s", [".a", ".b"]) == "s-3"


def test_cli_second_run_does_not_overwrite(tmp_path, monkeypatch, fake_chunks, make_retrieval):
    """同一天重跑：中斷留下的 .partial 和跑完的回答檔都不會被覆蓋。"""
    import regrag.llm

    interrupt = True

    def fake_answer(query: str, k: int = 5, backend: str = "ollama") -> Answer:
        if interrupt and "養貓" in query:
            raise KeyboardInterrupt
        return _answer(make_retrieval(query, fake_chunks), fake_chunks[:1], model="fake:1b")

    monkeypatch.setattr(regrag.llm, "answer", fake_answer)
    with pytest.raises(KeyboardInterrupt):
        ce.main([*CLI, "--out-dir", str(tmp_path)])
    [partial] = tmp_path.glob("*.partial.jsonl")
    saved = partial.read_text(encoding="utf-8")

    interrupt = False
    assert ce.main([*CLI, "--out-dir", str(tmp_path)]) == 0
    assert ce.main([*CLI, "--out-dir", str(tmp_path)]) == 0
    assert partial.read_text(encoding="utf-8") == saved
    answers = {p.name.split("-fake-1b")[1] for p in tmp_path.glob("*.answers.jsonl")}
    assert answers == {".answers.jsonl", "-2.answers.jsonl"}


def test_load_answers_bad_line_reports_file_and_line(tmp_path, queries):
    path = tmp_path / "cut.partial.jsonl"
    path.write_text('{"qid": "dev-001", "error": "x"}\n{"qid": "dev-00', encoding="utf-8")
    with pytest.raises(ValueError, match=r"cut\.partial\.jsonl:2 不是合法的 JSON"):
        ce.load_answers(path, list(queries.values()))


def test_load_answers_invalid_answer_reports_file_and_line(tmp_path, queries):
    path = tmp_path / "bad.answers.jsonl"
    path.write_text('{"qid": "dev-001", "answer": {"refused": false}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.answers\.jsonl:1 的 answer 不合合約"):
        ce.load_answers(path, list(queries.values()))


def test_load_answers_rejects_duplicate_qid(tmp_path, queries):
    path = tmp_path / "dup.answers.jsonl"
    line = '{"qid": "dev-001", "error": "x"}\n'
    path.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match=r"dup\.answers\.jsonl:2 的 dev-001 重複"):
        ce.load_answers(path, list(queries.values()))


def test_cli_refuses_holdout_answers_and_renamed_copy(tmp_path):
    with pytest.raises(SystemExit):
        ce.main([*CLI, "--answers", "eval/runs/holdout.answers.jsonl", "--out-dir", str(tmp_path)])
    # 改了檔名的 holdout 副本：看題號擋
    lines = (FIX / "dev.jsonl").read_text(encoding="utf-8").splitlines()
    renamed = tmp_path / "q.jsonl"
    renamed.write_text(
        "\n".join(line.replace('"dev-', '"holdout-') for line in lines) + "\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit):
        ce.main([*CLI, "--queries", str(renamed), "--out-dir", str(tmp_path)])


def test_holdout_problem_ok_for_dev(queries):
    paths = ["eval/dev.jsonl", "eval/dev.qrels", None]
    assert ce.holdout_problem(paths, list(queries.values())) is None
