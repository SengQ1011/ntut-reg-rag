"""tests/test_expand.py：測試 doc2query 問法擴展的 prompt 組裝、解析與 JSONL 讀寫。"""

import importlib.util
import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
from google.genai.errors import APIError

from regrag.ingest import load_expansions as ingest_load_expansions
from regrag.ingest.expand import (
    PROMPT_VERSION,
    build_prompt,
    chunk_text_hash,
    coverage_problems,
    fill_expansions,
    load_expansion_records,
    load_expansions,
    load_query_lookup,
    parse_queries,
    select_todo,
    write_expansions,
)
from regrag.schemas import Chunk


def _fake_chunk(
    chunk_id: str = "fake-rules#art1",
    *,
    chapter: str | None = "第二篇 大學部 第四章 退學",
    applies_to: str | None = "112學年度起入學",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="fake-rules",
        doc_title="假設大學學則",
        article_no="第1條",
        text="學生學業成績連續兩學期不及格學分數達二分之一者，應令退學。",
        source_url="https://example.com/fake.pdf",
        office="教務處",
        amended_date=date(2025, 1, 1),
        applies_to=applies_to,
        raw_sha256="0" * 64,
        chapter=chapter,
    )


def test_build_prompt_includes_doc_title_chapter_and_applies_to() -> None:
    prompt = build_prompt(_fake_chunk())
    assert "假設大學學則" in prompt
    assert "第二篇 大學部 第四章 退學" in prompt
    assert "112學年度起入學" in prompt
    assert "第1條" in prompt
    assert "應令退學" in prompt


def test_build_prompt_omits_optional_fields_when_none() -> None:
    prompt = build_prompt(_fake_chunk(chapter=None, applies_to=None))
    assert "篇章：" not in prompt
    assert "適用對象：" not in prompt
    assert "假設大學學則" in prompt


def test_parse_queries_handles_json_and_code_fence() -> None:
    raw = (
        '```json\n{"queries": [" 被當一半會怎樣？ ", '
        '"連續兩學期不及格會退學嗎？", "被當一半會怎樣？", ""]}\n```'
    )
    queries = parse_queries(raw)
    assert queries == ["被當一半會怎樣？", "連續兩學期不及格會退學嗎？"]


def test_parse_queries_caps_at_max_queries() -> None:
    raw = json.dumps({"queries": [f"問題{i}" for i in range(1, 8)]}, ensure_ascii=False)
    assert parse_queries(raw, max_queries=5) == ["問題1", "問題2", "問題3", "問題4", "問題5"]


@pytest.mark.parametrize(
    "bad_raw",
    [
        "",
        "not json",
        '{"wrong_key": ["a"]}',
        '{"queries": "not a list"}',
        '{"queries": [123]}',
        '{"queries": ["   ", ""]}',
    ],
)
def test_parse_queries_rejects_invalid_payload(bad_raw: str) -> None:
    with pytest.raises(ValueError):
        parse_queries(bad_raw)


def test_write_and_load_expansions_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "expansions.jsonl"
    records = [
        ("fake-rules#art1", ["被當一半會怎樣？", "雙二一會退學嗎？"]),
        {"chunk_id": "fake-rules#art2", "queries": ["休學最長幾年？"]},
    ]
    written = write_expansions(records, out)
    assert written == out
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == {
        "chunk_id": "fake-rules#art1",
        "queries": ["被當一半會怎樣？", "雙二一會退學嗎？"],
    }
    assert load_expansions(out) == {
        "fake-rules#art1": ["被當一半會怎樣？", "雙二一會退學嗎？"],
        "fake-rules#art2": ["休學最長幾年？"],
    }


def test_load_expansions_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_expansions(tmp_path / "missing.jsonl")


def test_load_expansions_rejects_invalid_json_with_line_no(tmp_path: Path) -> None:
    path = tmp_path / "expansions.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expansions.jsonl:1"):
        load_expansions(path)


def test_load_expansions_rejects_non_string_chunk_id(tmp_path: Path) -> None:
    path = tmp_path / "expansions.jsonl"
    path.write_text(json.dumps({"chunk_id": 123, "queries": ["問題"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="expansions.jsonl:1 'chunk_id'"):
        load_expansions(path)


def test_load_expansions_exported_from_ingest_package(tmp_path: Path) -> None:
    out = write_expansions([("fake-rules#art1", ["問題一"])], tmp_path / "expansions.jsonl")
    assert ingest_load_expansions(out) == {"fake-rules#art1": ["問題一"]}


def test_load_expansions_rejects_duplicate_chunk_id(tmp_path: Path) -> None:
    path = tmp_path / "expansions.jsonl"
    line = json.dumps({"chunk_id": "fake-rules#art1", "queries": ["問題"]})
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重複的 chunk_id"):
        load_expansions(path)


@pytest.mark.parametrize("bad_queries", ["abc", [123], None, {"a": 1}])
def test_load_expansions_rejects_non_string_list(tmp_path: Path, bad_queries: object) -> None:
    path = tmp_path / "expansions.jsonl"
    path.write_text(
        json.dumps({"chunk_id": "fake-rules#art1", "queries": bad_queries}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="expansions.jsonl:1"):
        load_expansions(path)


@pytest.mark.parametrize(
    "bad_record",
    [("fake-rules#art1", "abc"), {"chunk_id": "fake-rules#art1", "queries": "abc"}],
)
def test_write_expansions_rejects_non_string_list(tmp_path: Path, bad_record: object) -> None:
    out = tmp_path / "expansions.jsonl"
    with pytest.raises(ValueError, match="字串陣列"):
        write_expansions([bad_record], out)
    assert not out.exists()


def test_write_expansions_uses_lf(tmp_path: Path) -> None:
    out = write_expansions([("fake-rules#art1", ["問題"])], tmp_path / "expansions.jsonl")
    assert b"\r\n" not in out.read_bytes()


def _fake_chunks(n: int) -> list[Chunk]:
    return [_fake_chunk(f"fake-rules#art{i}") for i in range(1, n + 1)]


def _ids(chunks: list[Chunk]) -> list[str]:
    return [c.chunk_id for c in chunks]


def test_select_todo_applies_limit_to_uncached_chunks() -> None:
    chunks = _fake_chunks(5)
    todo = select_todo(chunks, {"fake-rules#art1": ["舊"]}, limit=2)
    assert _ids(todo) == ["fake-rules#art2", "fake-rules#art3"]


def test_select_todo_without_resume_includes_cached_chunks() -> None:
    chunks = _fake_chunks(3)
    todo = select_todo(chunks, {"fake-rules#art1": ["舊"]}, limit=2, resume=False)
    assert _ids(todo) == ["fake-rules#art1", "fake-rules#art2"]


def test_fill_expansions_keeps_cached_entries_outside_todo(tmp_path: Path) -> None:
    chunks = _fake_chunks(4)
    out = tmp_path / "expansions.jsonl"
    existing = {c.chunk_id: ["舊"] for c in chunks}
    written = fill_expansions(chunks, existing, chunks[:1], lambda _: ["新"], out)
    assert written == 4
    assert load_expansions(out) == {**existing, "fake-rules#art1": ["新"]}
    assert list(load_expansions(out)) == _ids(chunks)


def test_fill_expansions_skips_write_when_todo_is_empty(tmp_path: Path) -> None:
    chunks = _fake_chunks(2)
    out = tmp_path / "expansions.jsonl"
    existing = {c.chunk_id: ["舊"] for c in chunks}
    written = fill_expansions(chunks, existing, [], lambda _: ["新"], out)
    assert written == 2
    assert not out.exists()


def test_fill_expansions_rejects_existing_ids_outside_chunks(tmp_path: Path) -> None:
    chunks = _fake_chunks(2)
    out = write_expansions([("fake-other#art1", ["保留"])], tmp_path / "expansions.jsonl")
    with pytest.raises(ValueError, match="不在 chunks 裡"):
        fill_expansions(chunks, {"fake-other#art1": ["保留"]}, chunks, lambda _: ["新"], out)
    assert load_expansions(out) == {"fake-other#art1": ["保留"]}


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_fill_expansions_saves_progress_on_failure(
    tmp_path: Path, error: type[BaseException]
) -> None:
    chunks = _fake_chunks(5)
    out = tmp_path / "expansions.jsonl"

    def generate(chunk: Chunk) -> list[str]:
        if chunk.chunk_id == "fake-rules#art4":
            raise error("fake failure")
        return ["新"]

    with pytest.raises(error):
        fill_expansions(chunks, {}, chunks, generate, out, flush_every=20)
    assert list(load_expansions(out)) == _ids(chunks[:3])


def test_fill_expansions_reports_progress_every_flush(tmp_path: Path) -> None:
    chunks = _fake_chunks(5)
    seen: list[int] = []
    fill_expansions(
        chunks,
        {},
        chunks,
        lambda _: ["新"],
        tmp_path / "expansions.jsonl",
        flush_every=2,
        on_flush=seen.append,
    )
    assert seen == [2, 4, 5]


def _load_script() -> object:
    path = Path(__file__).resolve().parents[1] / "scripts" / "gen_queries.py"
    spec = importlib.util.spec_from_file_location("gen_queries_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_complete(replies: list[str]) -> Callable[[str], str]:
    it = iter(replies)
    return lambda _: next(it)


def test_generate_one_retries_until_valid_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    script = _load_script()
    monkeypatch.setattr(script.time, "sleep", sleeps.append)
    complete = _fake_complete(["bad", "still bad", '{"queries": ["問題1", "問題2", "問題3"]}'])
    assert script._generate_one(complete, "prompt", 2, retry_delay=0.5) == [
        "問題1",
        "問題2",
        "問題3",
    ]
    assert sleeps == [0.5, 1.0]


def test_main_rejects_negative_retry_delay(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load_script()
    monkeypatch.setattr("sys.argv", ["gen_queries.py", "--retry-delay", "-1"])
    with pytest.raises(SystemExit):
        script.main()
    assert "不可為負數" in capsys.readouterr().err


def test_main_creates_new_output_and_meta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = _fake_chunks(2)
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(c.model_dump_json() for c in chunks), encoding="utf-8")
    out = tmp_path / "new_expansions.jsonl"

    class FakeClient:
        model = "fake-new"

        def complete(self, prompt: str) -> str:
            return '{"queries": ["問題1", "問題2", "問題3"]}'

    script = _load_script()
    monkeypatch.setattr(script, "make_client", lambda _: FakeClient())
    monkeypatch.setattr(
        "sys.argv",
        ["gen_queries.py", "--chunks", str(chunks_path), "--out", str(out), "--retry-delay", "0"],
    )
    script.main()
    assert load_expansions(out) == {
        "fake-rules#art1": ["問題1", "問題2", "問題3"],
        "fake-rules#art2": ["問題1", "問題2", "問題3"],
    }
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert len(meta["runs"]) == 1
    run = meta["runs"][0]
    assert "timestamp" in run
    assert {k: v for k, v in run.items() if k != "timestamp"} == {
        "model": "fake-new",
        "prompt_version": PROMPT_VERSION,
        "generated": 2,
        "total": 2,
    }


def test_generate_one_rejects_fewer_than_three_queries() -> None:
    complete = _fake_complete(['{"queries": ["太少1", "太少2"]}'])
    with pytest.raises(RuntimeError, match="至少 3 個"):
        _load_script()._generate_one(complete, "prompt", 0, retry_delay=0.0)


def test_generate_one_raises_after_all_retries() -> None:
    complete = _fake_complete(["bad", "bad"])
    with pytest.raises(RuntimeError, match="連續 2 次"):
        _load_script()._generate_one(complete, "prompt", 1, retry_delay=0.0)


def test_main_with_limit_keeps_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks = _fake_chunks(3)
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(c.model_dump_json() for c in chunks), encoding="utf-8")
    out = write_expansions([(c.chunk_id, ["舊"]) for c in chunks], tmp_path / "expansions.jsonl")

    class FakeClient:
        model = "fake"

        def complete(self, prompt: str) -> str:
            return '{"queries": ["新1", "新2", "新3"]}'

    script = _load_script()
    monkeypatch.setattr(script, "make_client", lambda _: FakeClient())
    argv = ["gen_queries.py", "--chunks", str(chunks_path), "--out", str(out), "--limit", "1"]
    monkeypatch.setattr("sys.argv", [*argv, "--no-resume", "--retry-delay", "0"])
    script.main()
    assert load_expansions(out) == {
        "fake-rules#art1": ["新1", "新2", "新3"],
        "fake-rules#art2": ["舊"],
        "fake-rules#art3": ["舊"],
    }
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert len(meta["runs"]) == 1
    run = meta["runs"][0]
    assert {k: v for k, v in run.items() if k != "timestamp"} == {
        "model": "fake",
        "prompt_version": PROMPT_VERSION,
        "generated": 1,
        "total": 3,
    }


def test_generate_one_does_not_retry_permanent_error(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    script = _load_script()
    monkeypatch.setattr(script.time, "sleep", sleeps.append)

    def fail(_: str) -> str:
        raise RuntimeError("invalid model name")

    with pytest.raises(RuntimeError, match="invalid model name"):
        script._generate_one(fail, "prompt", 3, retry_delay=1.0)
    assert sleeps == []


def test_generate_one_retries_transient_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    script = _load_script()
    monkeypatch.setattr(script.time, "sleep", sleeps.append)
    calls = 0

    def flaky(_: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise APIError(429, {"error": {"message": "rate limited"}})
        return '{"queries": ["問題1", "問題2", "問題3"]}'

    assert script._generate_one(flaky, "prompt", 2, retry_delay=1.0) == ["問題1", "問題2", "問題3"]
    assert calls == 2
    assert sleeps == [1.0]


def test_generate_one_raises_permanent_api_error_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    script = _load_script()
    monkeypatch.setattr(script.time, "sleep", sleeps.append)
    calls = 0

    def bad_request(_: str) -> str:
        nonlocal calls
        calls += 1
        raise APIError(400, {"error": {"message": "API key not valid"}})

    with pytest.raises(APIError):
        script._generate_one(bad_request, "prompt", 3, retry_delay=1.0)
    assert calls == 1
    assert sleeps == []


def test_main_appends_meta_runs_across_executions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks = _fake_chunks(2)
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(c.model_dump_json() for c in chunks), encoding="utf-8")
    out = tmp_path / "expansions.jsonl"

    class FirstClient:
        model = "ollama-model"

        def complete(self, prompt: str) -> str:
            return '{"queries": ["舊1", "舊2", "舊3"]}'

    class SecondClient:
        model = "gemini-model"

        def complete(self, prompt: str) -> str:
            return '{"queries": ["新1", "新2", "新3"]}'

    script = _load_script()
    monkeypatch.setattr(script, "make_client", lambda _: FirstClient())
    monkeypatch.setattr(
        "sys.argv",
        [
            "gen_queries.py",
            "--chunks",
            str(chunks_path),
            "--out",
            str(out),
            "--limit",
            "1",
            "--retry-delay",
            "0",
        ],
    )
    script.main()

    monkeypatch.setattr(script, "make_client", lambda _: SecondClient())
    monkeypatch.setattr(
        "sys.argv",
        ["gen_queries.py", "--chunks", str(chunks_path), "--out", str(out), "--retry-delay", "0"],
    )
    script.main()

    runs = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))["runs"]
    assert [(r["model"], r["generated"], r["total"]) for r in runs] == [
        ("ollama-model", 1, 1),
        ("gemini-model", 1, 2),
    ]


def test_select_todo_detects_stale_text_hash_and_prompt_version(tmp_path: Path) -> None:
    chunks = _fake_chunks(3)
    out = tmp_path / "expansions.jsonl"
    write_expansions(
        [
            {
                "chunk_id": chunks[0].chunk_id,
                "queries": ["最新"],
                "text_hash": chunk_text_hash(chunks[0]),
                "prompt_version": PROMPT_VERSION,
            },
            {
                "chunk_id": chunks[1].chunk_id,
                "queries": ["條文已改"],
                "text_hash": "oldhash",
                "prompt_version": PROMPT_VERSION,
            },
            {
                "chunk_id": chunks[2].chunk_id,
                "queries": ["舊版prompt"],
                "text_hash": chunk_text_hash(chunks[2]),
                "prompt_version": "v0",
            },
        ],
        out,
    )
    records = load_expansion_records(out)
    assert _ids(select_todo(chunks, records)) == [chunks[1].chunk_id, chunks[2].chunk_id]

    fill_expansions(chunks, records, [chunks[1]], lambda _: ["新問法"], out)
    updated = load_expansion_records(out)
    assert updated[chunks[1].chunk_id].text_hash == chunk_text_hash(chunks[1])
    assert updated[chunks[1].chunk_id].prompt_version == PROMPT_VERSION


def test_select_todo_treats_records_without_metadata_as_fresh(tmp_path: Path) -> None:
    chunks = _fake_chunks(2)
    out = write_expansions([(c.chunk_id, ["舊"]) for c in chunks], tmp_path / "expansions.jsonl")
    records = load_expansion_records(out)
    assert records[chunks[0].chunk_id].text_hash is None
    assert select_todo(chunks, records) == []


def test_main_rejects_orphans_without_prune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    chunks = _fake_chunks(1)
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(c.model_dump_json() for c in chunks), encoding="utf-8")
    out = write_expansions([("fake-other#art1", ["保留"])], tmp_path / "expansions.jsonl")

    script = _load_script()
    monkeypatch.setattr(
        "sys.argv", ["gen_queries.py", "--chunks", str(chunks_path), "--out", str(out)]
    )
    with pytest.raises(SystemExit):
        script.main()
    assert "--prune" in capsys.readouterr().err
    assert load_expansions(out) == {"fake-other#art1": ["保留"]}


def test_main_prunes_orphans_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    chunks = _fake_chunks(1)
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(c.model_dump_json() for c in chunks), encoding="utf-8")
    out = write_expansions(
        [
            {
                "chunk_id": "fake-rules#art1",
                "queries": ["保留"],
                "text_hash": chunk_text_hash(chunks[0]),
                "prompt_version": PROMPT_VERSION,
            },
            ("fake-other#art9", ["孤兒"]),
        ],
        tmp_path / "expansions.jsonl",
    )

    class FakeClient:
        model = "fake"

        def complete(self, prompt: str) -> str:
            raise AssertionError("不應呼叫 LLM")

    script = _load_script()
    monkeypatch.setattr(script, "make_client", lambda _: FakeClient())
    monkeypatch.setattr(
        "sys.argv",
        ["gen_queries.py", "--chunks", str(chunks_path), "--out", str(out), "--prune"],
    )
    script.main()
    assert "移除 1 筆" in capsys.readouterr().err
    assert load_expansions(out) == {"fake-rules#art1": ["保留"]}


# ---- load_query_lookup：建索引用，過期問法不給 ----


def test_query_lookup_skips_stale_and_missing(tmp_path: Path) -> None:
    chunks = _fake_chunks(4)
    out = tmp_path / "expansions.jsonl"
    write_expansions(
        [
            {
                "chunk_id": chunks[0].chunk_id,
                "queries": ["最新"],
                "text_hash": chunk_text_hash(chunks[0]),
            },
            {"chunk_id": chunks[1].chunk_id, "queries": ["條文已改"], "text_hash": "oldhash"},
            {"chunk_id": chunks[2].chunk_id, "queries": ["舊檔沒有hash"]},
        ],
        out,
    )
    lookup = load_query_lookup(out)
    assert lookup(chunks[0]) == ["最新"]
    assert lookup(chunks[1]) == []  # 條文修訂過，不用舊問法
    assert lookup(chunks[2]) == ["舊檔沒有hash"]  # 沒記 hash 的舊紀錄照用
    assert lookup(chunks[3]) == []  # 沒有紀錄


def test_query_lookup_ignores_prompt_version(tmp_path: Path) -> None:
    # prompt 版本舊只代表可以重產，問法本身仍對應現在的條文，照用
    chunk = _fake_chunks(1)[0]
    out = tmp_path / "expansions.jsonl"
    write_expansions(
        [
            {
                "chunk_id": chunk.chunk_id,
                "queries": ["舊版prompt"],
                "text_hash": chunk_text_hash(chunk),
                "prompt_version": "v0",
            }
        ],
        out,
    )
    assert load_query_lookup(out)(chunk) == ["舊版prompt"]


def test_query_lookup_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_query_lookup(tmp_path / "missing.jsonl")


def test_coverage_problems_lists_each_kind(tmp_path: Path) -> None:
    chunks = _fake_chunks(4)
    out = tmp_path / "expansions.jsonl"
    write_expansions(
        [
            {"chunk_id": chunks[0].chunk_id, "queries": ["問"], "text_hash": "oldhash"},
            {
                "chunk_id": chunks[1].chunk_id,
                "queries": ["問"],
                "text_hash": chunk_text_hash(chunks[1]),
                "prompt_version": "v0",
            },
            {"chunk_id": chunks[2].chunk_id, "queries": ["問"]},
            {"chunk_id": "fake-none#art9", "queries": ["問"]},
        ],
        out,
    )
    problems = coverage_problems(chunks, load_expansion_records(out))
    assert len(problems) == 4
    assert problems[0].startswith("缺少問法 1 條")
    assert problems[1].startswith("不在 chunks 的問法 1 條")
    assert problems[2].startswith("條文內容已變更 1 條")
    assert problems[3].startswith("prompt 版本不符 1 條")
    assert coverage_problems(chunks[1:3], {c.chunk_id: ["問"] for c in chunks[1:3]}) == []
