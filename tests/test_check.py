"""測試 regrag.ingest.check 的原文子字串、漏切、雜湊、chunk_id 唯一性與條號連續檢查。"""

import csv
import hashlib
import json
from datetime import date
from pathlib import Path

from regrag.ingest.build import build_chunks
from regrag.ingest.check import check_chunks, check_sequence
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
