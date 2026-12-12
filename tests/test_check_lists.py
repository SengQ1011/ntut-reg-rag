"""scripts/check_lists.py：法規變動後提醒重新確認手寫清單。"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from regrag.schemas import Chunk

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_lists.py"
UNDERGRAD_LEAVE = "第二篇 大學部 第四章 請假、休學、復學、退學"
GRAD_LEAVE = "第四篇 研究所 第四章 請假、休學、復學、退學"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_lists_script", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _chunk(doc_id: str, n: int, text: str = "假條文。", chapter: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#art{n}",
        doc_id=doc_id,
        doc_title=f"（測試）{doc_id}",
        article_no=f"第{n}條",
        text=text,
        source_url=f"https://example.com/{doc_id}",
        office="教務處",
        amended_date=None,
        applies_to=None,
        raw_sha256="0000",
        chapter=chapter,
    )


BASE = (
    _chunk("fake-xueze", 1, chapter="第一篇 總則"),
    _chunk("fake-xueze", 35, "請假。", UNDERGRAD_LEAVE),
    _chunk("fake-xueze", 70, "研究生比照辦理。", GRAD_LEAVE),
    _chunk("fake-other", 1),
)


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = _load()
    monkeypatch.setattr(module, "REGULATIONS_DOC_ID", "fake-xueze")
    monkeypatch.setattr(module, "listed_ids", lambda: {"FAKE_LIST": ["fake-other"]})
    return module


def _write(path: Path, chunks: tuple[Chunk, ...]) -> Path:
    path.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")
    return path


def _run(script: ModuleType, tmp_path: Path, chunks: tuple[Chunk, ...], *extra: str) -> int:
    data = _write(tmp_path / "chunks.jsonl", chunks)
    return script.main(["--chunks", str(data), "--reviewed", str(tmp_path / "r.json"), *extra])


def test_snapshot_watches_only_leave_chapters_of_the_regulations(script: ModuleType) -> None:
    elsewhere = _chunk("fake-other", 9, chapter=UNDERGRAD_LEAVE)

    snapshot = script.take_snapshot((*BASE, elsewhere))

    assert sorted(snapshot["articles"]) == ["fake-xueze#art35", "fake-xueze#art70"]
    assert sorted(snapshot["docs"]) == ["fake-other", "fake-xueze"]


def test_snapshot_watches_borrowed_articles_outside_leave_chapters(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "BORROWED", {"fake-xueze#art1": frozenset({"研究所"})})

    assert "fake-xueze#art1" in script.take_snapshot(BASE)["articles"]


def test_snapshot_watches_referrers_outside_leave_chapters(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "REFERRERS", {"fake-xueze#art1": "研究所"})

    assert "fake-xueze#art1" in script.take_snapshot(BASE)["articles"]


def test_unchanged_data_passes(script: ModuleType, tmp_path: Path) -> None:
    assert _run(script, tmp_path, BASE, "--update") == 0

    assert _run(script, tmp_path, BASE) == 0


def test_change_outside_watched_chapters_passes(script: ModuleType, tmp_path: Path) -> None:
    _run(script, tmp_path, BASE, "--update")
    amended = (_chunk("fake-xueze", 1, "修過的總則。", "第一篇 總則"), *BASE[1:])

    assert _run(script, tmp_path, amended) == 0


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        ((*BASE, _chunk("fake-xueze", 36, chapter=UNDERGRAD_LEAVE)), "新增條文 fake-xueze#art36"),
        ((BASE[0], *BASE[2:]), "少了條文 fake-xueze#art35"),
        (
            (BASE[0], _chunk("fake-xueze", 35, "改了。", UNDERGRAD_LEAVE), *BASE[2:]),
            "內容改變 fake-xueze#art35",
        ),
        ((*BASE, _chunk("fake-new", 1)), "新收錄法規 fake-new"),
    ],
)
def test_relevant_change_fails_and_says_what(
    script: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    chunks: tuple[Chunk, ...],
    expected: str,
) -> None:
    _run(script, tmp_path, BASE, "--update")

    assert _run(script, tmp_path, chunks) == 1
    assert expected in capsys.readouterr().out


def test_removed_regulation_is_reported(
    script: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _run(script, tmp_path, BASE, "--update")

    assert _run(script, tmp_path, BASE[:3]) == 1
    out = capsys.readouterr().out
    assert "移除法規 fake-other" in out
    assert "FAKE_LIST 裡的 fake-other 找不到" in out


def test_update_accepts_the_new_state(script: ModuleType, tmp_path: Path) -> None:
    _run(script, tmp_path, BASE, "--update")
    grown = (*BASE, _chunk("fake-new", 1))

    assert _run(script, tmp_path, grown, "--update") == 0
    assert _run(script, tmp_path, grown) == 0


def test_update_cannot_accept_a_listed_id_that_is_gone(script: ModuleType, tmp_path: Path) -> None:
    assert _run(script, tmp_path, BASE[:3], "--update") == 1


def test_missing_reviewed_file_fails(
    script: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(script, tmp_path, BASE) == 1
    assert "--update" in capsys.readouterr().out


def test_reviewed_file_is_readable_json(script: ModuleType, tmp_path: Path) -> None:
    _run(script, tmp_path, BASE, "--update")

    saved = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))

    assert saved == script.take_snapshot(BASE)


def test_listed_ids_covers_the_hand_written_lists() -> None:
    lists = _load().listed_ids()

    assert sorted(lists) == ["BORROWED", "CONDITIONAL_DOCS", "DOC_PROGRAMS", "REFERRERS"]
    assert all(lists.values())


def test_default_paths_point_into_the_repo() -> None:
    script = _load()

    assert script.DEFAULT_REVIEWED.parent == SCRIPT.parent
    assert script.DEFAULT_CHUNKS.name == "chunks.jsonl"
