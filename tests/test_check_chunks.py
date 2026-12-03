"""測試 regrag.ingest.check_chunks 的逐條 text、漏切、雜湊、chunk_id、條號與篇章檢查。"""

import csv
import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from regrag.ingest import load_chunks
from regrag.ingest.build import V0_DOC_IDS, build_chunks
from regrag.ingest.check_chunks import (
    check_chapters,
    check_chunks,
    check_sequence,
    check_texts,
    load_mvp_doc_ids,
    main,
)
from regrag.ingest.parse_pdf import ParsedDocument

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fake_parser(pdf_path: str | Path) -> ParsedDocument:
    text = Path(pdf_path).read_text(encoding="utf-8")
    return ParsedDocument(text=text, raw_text=text, amended_date=date(2025, 6, 1), issues=[])


def _setup_fake_env(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    inv_path = tmp_path / "inventory.csv"
    man_path = tmp_path / "manifest.csv"
    raw_dir = tmp_path / "raw"
    chunks_path = tmp_path / "chunks.jsonl"

    reg_text = (FIXTURES_DIR / "fake-regulations.txt").read_text(encoding="utf-8")
    (raw_dir / "fake-regulations").mkdir(parents=True)
    snap = raw_dir / "fake-regulations" / "20261129.pdf"
    snap.write_text(reg_text, encoding="utf-8")
    snap_sha = hashlib.sha256(snap.read_bytes()).hexdigest()

    _write_csv(
        inv_path,
        [
            "doc_id",
            "title",
            "office",
            "url",
            "format",
            "amended_date",
            "applies_to",
            "est_articles",
            "priority",
            "notes",
            "aliases",
            "history_url",
        ],
        [
            {
                "doc_id": "fake-regulations",
                "title": "國立假設科技大學假想學則",
                "office": "教務處",
                "url": "https://example.edu.tw/fake-reg.pdf",
                "format": "pdf-text",
                "amended_date": "2025-06-01",
                "applies_to": "",
                "est_articles": "6",
                "priority": "MVP",
                "notes": "",
                "aliases": "",
                "history_url": "",
            }
        ],
    )
    _write_csv(
        man_path,
        ["doc_id", "kind", "url", "fetched_at", "sha256", "bytes", "http_status"],
        [
            {
                "doc_id": "fake-regulations",
                "kind": "main",
                "url": "https://example.edu.tw/fake-reg.pdf",
                "fetched_at": "2026-11-29T10:00:00+08:00",
                "sha256": snap_sha,
                "bytes": str(snap.stat().st_size),
                "http_status": "200",
            }
        ],
    )
    build_chunks(inv_path, man_path, raw_dir, chunks_path, parser=_fake_parser)
    return inv_path, man_path, raw_dir, chunks_path


def test_check_chunks_passes_with_deleted_article(tmp_path: Path) -> None:
    _, man_path, raw_dir, chunks_path = _setup_fake_env(tmp_path)
    # fake-regulations 第 4 條為「（刪除）」，應由程式自動列為已知缺號而通過
    assert (
        check_chunks(
            chunks_path,
            man_path,
            raw_dir,
            expected_doc_ids={"fake-regulations"},
            parser=_fake_parser,
        )
        == []
    )


def test_check_chunks_detects_missing_sub_last_doc_and_bad_sha(tmp_path: Path) -> None:
    _, man_path, raw_dir, chunks_path = _setup_fake_env(tmp_path)
    rows = [json.loads(ln) for ln in chunks_path.read_text(encoding="utf-8").splitlines()]
    # 刪掉支號（art3-1）與最後一條（art6），並把第一條的 raw_sha256 改錯
    rows = [
        r for r in rows if r["chunk_id"] not in {"fake-regulations#art3-1", "fake-regulations#art6"}
    ]
    rows[0]["raw_sha256"] = "deadbeef"
    chunks_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )

    errors = check_chunks(
        chunks_path,
        man_path,
        raw_dir,
        expected_doc_ids={"fake-regulations", "fake-missing-doc"},
        parser=_fake_parser,
    )
    assert any("缺少應輸出的法規：fake-missing-doc" in e for e in errors)
    assert any("raw_sha256 與快照檔不符" in e for e in errors)
    assert any("漏切條文 fake-regulations#art3-1, fake-regulations#art6" in e for e in errors)


def test_check_chunks_detects_modified_text_duplicate_id_and_missing_snapshot(
    tmp_path: Path,
) -> None:
    _, man_path, raw_dir, chunks_path = _setup_fake_env(tmp_path)
    lines = chunks_path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["text"] = "被竄改過的不存在條文內容。"
    mutated = [
        json.dumps(first, ensure_ascii=False),
        *lines[1:],
        json.dumps(first, ensure_ascii=False),
    ]
    chunks_path.write_text("\n".join(mutated) + "\n", encoding="utf-8")

    errors = check_chunks(chunks_path, man_path, raw_dir, parser=_fake_parser)
    assert any("不是解析後全文的子字串" in e for e in errors)
    assert any("chunk_id 重複" in e for e in errors)

    # 刪除快照檔時應報錯
    (raw_dir / "fake-regulations" / "20261129.pdf").unlink()
    missing_errors = check_chunks(chunks_path, man_path, raw_dir, parser=_fake_parser)
    assert any("找不到對應本地快照" in e for e in missing_errors)


def test_check_texts_detects_empty_swapped_truncated_and_lost_newline(tmp_path: Path) -> None:
    _, _, raw_dir, chunks_path = _setup_fake_env(tmp_path)
    parsed = _fake_parser(raw_dir / "fake-regulations" / "20261129.pdf")
    chunks = load_chunks(chunks_path)
    assert check_texts(parsed, chunks) == []

    def errors_with(index: int, text: str) -> list[str]:
        changed = list(chunks)
        changed[index] = chunks[index].model_copy(update={"text": text})
        return check_texts(parsed, changed)

    other = ["fake-regulations#art2: text 與接行前原文的同一條不符"]
    assert errors_with(1, "") == other
    assert errors_with(1, chunks[0].text) == other
    assert errors_with(1, chunks[1].text[:5]) == other
    assert errors_with(1, chunks[1].text.replace("\n", "")) == [
        "fake-regulations#art2: text 的換行或空白與解析結果不符"
    ]

    # 接行時漏字，解析結果與 chunk 同錯仍要由接行前原文抓到
    short = chunks[1].text[:-2]
    lossy = ParsedDocument(
        text=parsed.text.replace(chunks[1].text, short),
        raw_text=parsed.raw_text,
        amended_date=None,
        issues=[],
    )
    cut = [chunks[1].model_copy(update={"text": short})]
    assert check_texts(lossy, cut) == other


def test_check_chunks_detects_missing_and_stale_chapter(tmp_path: Path) -> None:
    _, man_path, raw_dir, chunks_path = _setup_fake_env(tmp_path)
    rows = [json.loads(ln) for ln in chunks_path.read_text(encoding="utf-8").splitlines()]
    # 漏抽第一條的篇名，並讓換篇後的末條沿用上一篇的章
    rows[0]["chapter"] = None
    rows[-1]["chapter"] = "第三篇 附則 第一章 入學與選課"
    chunks_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )

    errors = check_chunks(chunks_path, man_path, raw_dir, parser=_fake_parser)
    assert errors == [
        "fake-regulations#art1: chapter 應為「第一篇總則」，實際為「None」",
        "fake-regulations#art6: chapter 應為「第三篇附則」，實際為「第三篇附則第一章入學與選課」",
    ]


def test_check_chapters_ignores_inline_reference_and_handles_spaces_and_points(
    tmp_path: Path,
) -> None:
    _, _, _, chunks_path = _setup_fake_env(tmp_path)
    base = load_chunks(chunks_path)[0]
    second = base.model_copy(
        update={
            "text": "施行。",
            "chunk_id": "fake-regulations#art2",
            "article_no": "第二條",
            "chapter": "第二章 附則",
        }
    )
    first = base.model_copy(update={"text": "依\n第二條規定辦理。", "chapter": "第 一 章 總  則"})
    raw = "第 一 章 總 則\n第 一 條 依\n第二條規定辦理。\n第二章 附則\n第 二 條 施行。"
    assert check_chapters(raw, [first, second]) == []

    # 引用折行到行首且後面是空白，內文不符就不是標題
    wrapped = "第 一 章 總 則\n第 一 條 依\n第二條 及細則辦理。\n第二章 附則\n第 二 條 施行。"
    wrapped_first = first.model_copy(update={"text": "依\n第二條 及細則辦理。"})
    assert check_chapters(wrapped, [wrapped_first, second]) == []

    point = base.model_copy(
        update={"text": "本要點依法訂定。", "article_no": "第一點", "chapter": None}
    )
    assert check_chapters("一、本要點依法訂定。", [point]) == []
    assert check_chapters("沒有標題", [point]) == [
        "fake-regulations#art1: 原文找不到條標題，無法核對此條起的 chapter"
    ]


def test_check_sequence_detects_gaps_sub_gaps_and_nonzero_start() -> None:
    assert check_sequence("fake-doc", ["fake-doc#art1", "fake-doc#art3"], ["fake-doc#art2"]) == []
    assert check_sequence("fake-doc", ["fake-doc#art1", "fake-doc#art4"], []) == [
        "fake-doc: 條號跳號，缺少 2, 3"
    ]
    assert check_sequence("fake-doc", ["fake-doc#art1", "fake-doc#art2-1"], []) == [
        "fake-doc: 條號跳號，缺少 2"
    ]
    assert check_sequence("fake-doc", ["fake-doc#art1", "fake-doc#art1-2"], []) == [
        "fake-doc: 條號跳號，缺少 1-1"
    ]
    assert check_sequence("fake-doc", ["fake-doc#art2", "fake-doc#art3"], []) == [
        "fake-doc: 條號跳號，缺少 1"
    ]


def _write_priority_inventory(path: Path) -> None:
    _write_csv(
        path,
        ["doc_id", "priority"],
        [
            {"doc_id": "fake-regulations", "priority": "MVP"},
            {"doc_id": "fake-guidelines", "priority": "MVP"},
            {"doc_id": "fake-later", "priority": "later"},
            {"doc_id": "fake-skip", "priority": "skip"},
        ],
    )


def _run_main_with_empty_manifest(tmp_path: Path, *extra: str) -> int:
    """快照清單留空，讓 main 只走到齊全檢查而不解析 PDF。"""
    _, _, raw_dir, chunks_path = _setup_fake_env(tmp_path)
    inventory, manifest = tmp_path / "priority.csv", tmp_path / "empty-manifest.csv"
    _write_priority_inventory(inventory)
    _write_csv(manifest, ["doc_id", "kind", "url", "fetched_at", "sha256"], [])
    args = [
        "--chunks",
        str(chunks_path),
        "--manifest",
        str(manifest),
        "--raw-dir",
        str(raw_dir),
        "--inventory",
        str(inventory),
    ]
    return main([*args, *extra])


def test_load_mvp_doc_ids_only_takes_mvp(tmp_path: Path) -> None:
    inventory = tmp_path / "priority.csv"
    _write_priority_inventory(inventory)
    assert load_mvp_doc_ids(inventory) == {"fake-regulations", "fake-guidelines"}


def test_mvp_doc_ids_pass_when_every_mvp_doc_is_present(tmp_path: Path) -> None:
    inv_path, man_path, raw_dir, chunks_path = _setup_fake_env(tmp_path)
    expected = load_mvp_doc_ids(inv_path)
    assert check_chunks(chunks_path, man_path, raw_dir, expected, parser=_fake_parser) == []


def test_main_defaults_to_mvp_completeness(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_main_with_empty_manifest(tmp_path) == 1
    out = capsys.readouterr().out
    assert "缺少應輸出的法規：fake-guidelines\n" in out


def test_main_doc_ids_does_not_require_other_mvp_docs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_main_with_empty_manifest(tmp_path, "--doc-ids", "fake-regulations")
    assert "缺少應輸出的法規" not in capsys.readouterr().out


def test_main_v0_still_requires_only_v0_docs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_main_with_empty_manifest(tmp_path, "--v0") == 1
    out = capsys.readouterr().out
    assert f"缺少應輸出的法規：{', '.join(sorted(V0_DOC_IDS))}\n" in out
