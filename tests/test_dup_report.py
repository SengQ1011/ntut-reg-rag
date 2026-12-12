"""測試 scripts/dup_report.py 的句子切分、重複句、相似條文對、另訂條文、qrels 檢查與報告輸出。"""

import hashlib
import importlib.util
from datetime import date
from pathlib import Path

import pytest

from regrag.schemas import Chunk

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location("dup_report", ROOT / "scripts" / "dup_report.py")
assert _spec is not None and _spec.loader is not None
dup_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dup_report)

count_chunk_pairs = dup_report.count_chunk_pairs
find_delegating_chunks = dup_report.find_delegating_chunks
find_duplicate_sentences = dup_report.find_duplicate_sentences
find_similar_pairs = dup_report.find_similar_pairs
identical_groups = dup_report.identical_groups
partial_labels = dup_report.partial_labels
multi_labels = dup_report.multi_labels
main = dup_report.main
render_report = dup_report.render_report
split_sentences = dup_report.split_sentences

SHARED = "學生於修業期間應依規定繳納學雜費用並完成註冊手續"


def _chunk(
    chunk_id: str,
    text: str,
    *,
    doc_id: str = "fake-rules",
    chapter: str | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_title="假設大學學則",
        article_no="第1條",
        text=text,
        source_url="https://example.com/fake.pdf",
        office="教務處",
        amended_date=date(2025, 1, 1),
        applies_to=None,
        raw_sha256="0" * 64,
        chapter=chapter,
    )


def test_split_sentences_splits_on_period_and_removes_whitespace() -> None:
    text = "第一句 有空白。\n第二句\n換行。。最後一句沒有句號"
    assert split_sentences(text) == ["第一句有空白", "第二句換行", "最後一句沒有句號"]


def test_find_duplicate_sentences_requires_two_chunks_and_min_length() -> None:
    chunks = [
        _chunk("fake-rules#art1", f"{SHARED}。短句。"),
        _chunk("fake-rules#art2", f"其他內容不會重複出現在別條之中。{SHARED}。短句。"),
        _chunk("fake-rules#art3", f"{SHARED}。{SHARED}。"),
    ]
    assert find_duplicate_sentences(chunks, min_len=15) == [
        (SHARED, ["fake-rules#art1", "fake-rules#art2", "fake-rules#art3"])
    ]


def test_find_duplicate_sentences_ignores_repeat_within_one_chunk() -> None:
    chunks = [_chunk("fake-rules#art1", f"{SHARED}。{SHARED}。")]
    assert find_duplicate_sentences(chunks) == []


def test_find_duplicate_sentences_sorts_by_chunk_count() -> None:
    other = "本要點經教務會議通過後實施修正時亦同辦理"
    chunks = [
        _chunk("fake-rules#art1", f"{other}。"),
        _chunk("fake-rules#art2", f"{other}。{SHARED}。"),
        _chunk("fake-rules#art3", f"{SHARED}。"),
        _chunk("fake-rules#art4", f"{SHARED}。"),
    ]
    assert [s for s, _ in find_duplicate_sentences(chunks)] == [SHARED, other]


def test_count_chunk_pairs_counts_distinct_unordered_pairs() -> None:
    dups = [
        ("甲", ["fake-rules#art1", "fake-rules#art2", "fake-rules#art3"]),
        ("乙", ["fake-rules#art2", "fake-rules#art1"]),
    ]
    assert count_chunk_pairs(dups) == 3


def test_find_similar_pairs_only_compares_across_chapter_or_document() -> None:
    chunks = [
        _chunk("fake-rules#art1", SHARED, chapter="第一篇 大學部"),
        _chunk("fake-rules#art2", SHARED, chapter="第一篇 大學部"),
        _chunk("fake-rules#art3", SHARED, chapter="第二篇 進修部"),
        _chunk("fake-other#art1", SHARED, doc_id="fake-other"),
    ]
    pairs = find_similar_pairs(chunks)
    ids = [(a, b) for a, b, _ in pairs]
    assert ("fake-rules#art1", "fake-rules#art2") not in ids
    assert ("fake-rules#art1", "fake-rules#art3") in ids
    assert ("fake-rules#art1", "fake-other#art1") in ids
    assert len(pairs) == 5
    assert all(ratio == 1.0 for _, _, ratio in pairs)


def test_find_similar_pairs_applies_threshold_and_sorts_by_ratio() -> None:
    near = SHARED[:-1] + "序"
    far = "這一條和其他條文內容完全不一樣只是湊長度用的文字"
    chunks = [
        _chunk("fake-a#art1", SHARED, doc_id="fake-a"),
        _chunk("fake-b#art1", SHARED, doc_id="fake-b"),
        _chunk("fake-c#art1", near, doc_id="fake-c"),
        _chunk("fake-d#art1", far, doc_id="fake-d"),
    ]
    pairs = find_similar_pairs(chunks, threshold=0.9)
    assert pairs[0] == ("fake-a#art1", "fake-b#art1", 1.0)
    assert {(a, b) for a, b, _ in pairs} == {
        ("fake-a#art1", "fake-b#art1"),
        ("fake-a#art1", "fake-c#art1"),
        ("fake-b#art1", "fake-c#art1"),
    }
    assert all(0.9 <= ratio < 1.0 for _, _, ratio in pairs[1:])


def test_find_similar_pairs_keeps_source_order_within_and_across_pairs() -> None:
    chunks = [
        _chunk("fake-z#art55", SHARED, doc_id="fake-z"),
        _chunk("fake-a#art101", SHARED, doc_id="fake-a"),
        _chunk("fake-m#art9", SHARED, doc_id="fake-m"),
    ]
    assert [(a, b) for a, b, _ in find_similar_pairs(chunks)] == [
        ("fake-z#art55", "fake-a#art101"),
        ("fake-z#art55", "fake-m#art9"),
        ("fake-a#art101", "fake-m#art9"),
    ]


def test_find_similar_pairs_ignores_whitespace_differences() -> None:
    chunks = [
        _chunk("fake-a#art1", SHARED, doc_id="fake-a"),
        _chunk("fake-b#art1", SHARED[:10] + " \n" + SHARED[10:], doc_id="fake-b"),
    ]
    assert find_similar_pairs(chunks) == [("fake-a#art1", "fake-b#art1", 1.0)]


def test_find_delegating_chunks_matches_given_phrases() -> None:
    chunks = [
        _chunk("fake-rules#art1", "其辦法另訂之。"),
        _chunk("fake-rules#art2", "相關規定另定之。"),
        _chunk("fake-rules#art3", "依另訂規定辦理。"),
        _chunk("fake-rules#art4", "無關條文。"),
    ]
    assert find_delegating_chunks(chunks) == ["fake-rules#art1", "fake-rules#art2"]
    assert find_delegating_chunks(chunks, phrases=("另訂", "另定")) == [
        "fake-rules#art1",
        "fake-rules#art2",
        "fake-rules#art3",
    ]


def test_render_report_includes_counts_and_generic_reminder_without_qrels() -> None:
    chunks = [
        _chunk("fake-rules#art1", f"{SHARED}。其辦法另訂之。", chapter="第一篇 大學部"),
        _chunk("fake-rules#art2", f"{SHARED}。其辦法另訂之。", chapter="第二篇 進修部"),
        _chunk("fake-rules#art3", "依另訂規定辦理。"),
    ]
    report = render_report(chunks)
    assert "總條文數：3 條（1 份法規）" in report
    assert "重複長句數（≥ 15 字）：1 句，涉及 2 條、1 對 chunk" in report
    assert "完全相同 1 對" in report
    assert "含「另訂之」「另定之」條文：2 條（只比對「另訂」「另定」時 3 條）" in report
    assert "dev-" not in report
    assert "加上 `--qrels` 重跑" in report
    assert "qrels 部分標註" not in report
    assert "`fake-rules#art1`" in report


def _identical_chunks() -> list[Chunk]:
    return [
        _chunk("fake-rules#art1", SHARED, chapter="第一篇 大學部"),
        _chunk("fake-rules#art2", "不相關的條文內容寫在這裡湊滿長度", chapter="第一篇 大學部"),
        _chunk("fake-rules#art3", SHARED, chapter="第二篇 進修部"),
        _chunk("fake-other#art1", SHARED, doc_id="fake-other"),
    ]


def test_identical_groups_merges_pairs_in_source_order() -> None:
    assert identical_groups(_identical_chunks()) == [
        ["fake-rules#art1", "fake-rules#art3", "fake-other#art1"]
    ]


QRELS = {
    "fake-q1": {"fake-rules#art1": 2},
    "fake-q2": {"fake-rules#art1": 1, "fake-rules#art3": 1, "fake-other#art1": 1},
    "fake-q3": {"fake-rules#art2": 2},
    "fake-q4": {"fake-rules#art3": 1, "fake-other#art1": 2},
}


def test_identical_groups_reuses_given_pairs() -> None:
    chunks = _identical_chunks()
    pairs = [("fake-rules#art1", "fake-rules#art2", 1.0)]
    assert identical_groups(chunks, pairs) == [["fake-rules#art1", "fake-rules#art2"]]


def test_partial_labels_lists_groups_labeled_in_part() -> None:
    groups = identical_groups(_identical_chunks())
    assert partial_labels(groups, QRELS) == [
        "- fake-q1：標了 fake-rules#art1，沒標 fake-rules#art3, fake-other#art1",
        "- fake-q4：標了 fake-rules#art3, fake-other#art1，沒標 fake-rules#art1",
    ]


def test_multi_labels_lists_queries_labeling_two_or_more_in_a_group() -> None:
    groups = identical_groups(_identical_chunks())
    assert multi_labels(groups, QRELS) == [
        "- fake-q2：標了 fake-rules#art1, fake-rules#art3, fake-other#art1（整組 3 條）",
        "- fake-q4：標了 fake-rules#art3, fake-other#art1（整組 3 條）",
    ]


def test_render_report_with_qrels_lists_both_sections() -> None:
    report = render_report(_identical_chunks(), qrels=QRELS, qrels_source="`dev.qrels`")
    reminder = report.split("## 去重與同文折疊提醒")[1].split("## ")[0]
    assert "- fake-q2：標了" in reminder
    assert "加上 `--qrels` 重跑" not in report
    assert "## qrels 部分標註（`dev.qrels`）" in report
    assert "- fake-q1：標了 fake-rules#art1，沒標" in report


def _write_chunks(tmp_path: Path) -> Path:
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(c.model_dump_json() for c in _identical_chunks()), encoding="utf-8")
    return path


def test_main_writes_report_to_cache_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    chunks_path = _write_chunks(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["--chunks", str(chunks_path)]) == 0
    out = tmp_path / ".cache" / "dup-report.md"
    data = out.read_bytes()
    assert b"\r\n" not in data
    text = data.decode("utf-8")
    assert text.startswith("# 重複內容統計報告")
    assert "sha256 `" in text
    assert "qrels 部分標註" not in text
    assert "dup-report.md" in capsys.readouterr().out


def test_main_appends_qrels_check(tmp_path: Path) -> None:
    qrels_path = tmp_path / "dev.qrels"
    qrels_path.write_text("fake-q1 0 fake-rules#art1 2\n", encoding="utf-8")
    out = tmp_path / "report.md"
    args = ["--chunks", str(_write_chunks(tmp_path)), "--out", str(out), "--qrels", str(qrels_path)]
    assert main(args) == 0
    text = out.read_text(encoding="utf-8")
    assert "## qrels 部分標註" in text
    assert "--qrels" in text.splitlines()[2]
    digest = hashlib.sha256(qrels_path.read_bytes()).hexdigest()[:12]
    assert f"sha256 `{digest}`" in text.split("## qrels 部分標註")[1].splitlines()[0]
    assert "- fake-q1：標了 fake-rules#art1，沒標 fake-rules#art3, fake-other#art1" in text
