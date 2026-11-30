"""測試 regrag.ingest.build 的篩選、最新快照選擇、applies_to、問題紀錄與固定輸出。"""

import csv
import hashlib
from datetime import date
from pathlib import Path

from regrag.ingest import load_chunks
from regrag.ingest.build import build_chunks
from regrag.ingest.parse_pdf import ParsedDocument
from regrag.ingest.pdf_table import TableRow

FIXTURES_DIR = Path(__file__).parent / "fixtures"

INV_FIELDS = [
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
]
MAN_FIELDS = ["doc_id", "kind", "url", "fetched_at", "sha256", "bytes", "http_status"]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fake_parser(pdf_path: str | Path) -> ParsedDocument:
    text = Path(pdf_path).read_text(encoding="utf-8")
    return ParsedDocument(text=text, raw_text=text, amended_date=date(2025, 6, 1), issues=[])


def _inv_row(doc_id: str, **overrides: str) -> dict[str, str]:
    base = {
        "doc_id": doc_id,
        "title": f"假想法規 {doc_id}",
        "office": "教務處",
        "url": f"https://example.edu.tw/{doc_id}.pdf",
        "format": "pdf-text",
        "amended_date": "2025-06-01",
        "applies_to": "",
        "est_articles": "",
        "priority": "MVP",
        "notes": "",
        "aliases": "",
        "history_url": "",
    }
    base.update(overrides)
    return base


def test_build_chunks_filters_mvp_uses_latest_main_and_is_deterministic(tmp_path: Path) -> None:
    inv_path = tmp_path / "inventory.csv"
    man_path = tmp_path / "manifest.csv"
    raw_dir = tmp_path / "raw"

    reg_text = (FIXTURES_DIR / "fake-regulations.txt").read_text(encoding="utf-8")
    guide_text = (FIXTURES_DIR / "fake-guidelines.txt").read_text(encoding="utf-8")

    (raw_dir / "fake-regulations").mkdir(parents=True)
    (raw_dir / "fake-regulations" / "20261128.pdf").write_text("舊版內容", encoding="utf-8")
    (raw_dir / "fake-regulations" / "20261129.pdf").write_text(reg_text, encoding="utf-8")
    (raw_dir / "fake-guidelines").mkdir(parents=True)
    (raw_dir / "fake-guidelines" / "20261129.pdf").write_text(guide_text, encoding="utf-8")
    (raw_dir / "fake-later").mkdir(parents=True)
    (raw_dir / "fake-later" / "20261129.pdf").write_text(guide_text, encoding="utf-8")

    _write_csv(
        inv_path,
        INV_FIELDS,
        [
            _inv_row("fake-regulations", title="國立假設科技大學假想學則", est_articles="6"),
            _inv_row(
                "fake-guidelines",
                title="國立假設科技大學假想交換要點",
                applies_to="114學年度起入學",
                est_articles="3",
            ),
            _inv_row("fake-later", priority="later", est_articles="3"),
        ],
    )
    _write_csv(
        man_path,
        MAN_FIELDS,
        [
            {
                "doc_id": "fake-regulations",
                "kind": "main",
                "url": "https://example.edu.tw/fake-regulations.pdf",
                "fetched_at": "2026-11-28T10:00:00+08:00",
                "sha256": "oldsha",
                "bytes": "10",
                "http_status": "200",
            },
            {
                "doc_id": "fake-regulations",
                "kind": "main",
                "url": "https://example.edu.tw/fake-regulations.pdf",
                "fetched_at": "2026-11-29T10:00:00+08:00",
                "sha256": "newsha",
                "bytes": "100",
                "http_status": "200",
            },
            {
                "doc_id": "fake-regulations",
                "kind": "history",
                "url": "https://example.edu.tw/fake-regulations-hist.pdf",
                "fetched_at": "2026-11-30T10:00:00+08:00",
                "sha256": "histsha",
                "bytes": "50",
                "http_status": "200",
            },
            {
                "doc_id": "fake-guidelines",
                "kind": "main",
                "url": "https://example.edu.tw/fake-guidelines.pdf",
                "fetched_at": "2026-11-29T10:00:00+08:00",
                "sha256": "guidesha",
                "bytes": "100",
                "http_status": "200",
            },
            {
                "doc_id": "fake-later",
                "kind": "main",
                "url": "https://example.edu.tw/fake-later.pdf",
                "fetched_at": "2026-11-29T10:00:00+08:00",
                "sha256": "latersha",
                "bytes": "100",
                "http_status": "200",
            },
        ],
    )

    out1 = tmp_path / "out1.jsonl"
    out2 = tmp_path / "out2.jsonl"
    s1 = build_chunks(inv_path, man_path, raw_dir, out1, parser=_fake_parser)
    s2 = build_chunks(inv_path, man_path, raw_dir, out2, parser=_fake_parser)

    assert s1.chunk_count == 9
    assert s1.doc_counts == {"fake-regulations": (6, 1), "fake-guidelines": (3, 0)}
    assert s1.issues == []
    assert s2 == s1
    assert hashlib.sha256(out1.read_bytes()).hexdigest() == (
        hashlib.sha256(out2.read_bytes()).hexdigest()
    )

    chunks = load_chunks(out1)
    assert len(chunks) == 9
    assert all(c.doc_id != "fake-later" for c in chunks)
    assert chunks[0].raw_sha256 == "newsha"
    assert chunks[0].amended_date == date(2025, 6, 1)
    assert chunks[0].applies_to is None
    assert chunks[-1].applies_to == "114學年度起入學"
    assert [c.chapter for c in chunks] == [
        "第一篇 總則",
        "第一篇 總則",
        "第二篇 大學部 第一章 入學與選課",
        "第二篇 大學部 第一章 入學與選課",
        "第二篇 大學部 第一章 入學與選課",
        "第三篇 附則",
        None,
        None,
        None,
    ]
    assert '"chapter": null' in out1.read_text(encoding="utf-8")
    assert '"refs"' not in out1.read_text(encoding="utf-8")

    # doc_ids 篩選只輸出指定法規
    out_only = tmp_path / "only.jsonl"
    s_only = build_chunks(
        inv_path, man_path, raw_dir, out_only, doc_ids={"fake-guidelines"}, parser=_fake_parser
    )
    assert s_only.doc_counts == {"fake-guidelines": (3, 0)}
    assert len(load_chunks(out_only)) == 3


def test_build_chunks_records_issues_for_est_diff_table_cross_applies_and_missing(
    tmp_path: Path,
) -> None:
    inv_path = tmp_path / "inventory.csv"
    man_path = tmp_path / "manifest.csv"
    raw_dir = tmp_path / "raw"

    doc_text = (
        "第一條 收費如下：\n"
        "在學證明書 20 免費\n"
        "學生證補發 200\n"
        "歷年成績單 15\n"
        "第二條 第一條自 113 學年度入學者適用，修正時亦同。\n"
    )
    (raw_dir / "fake-issues").mkdir(parents=True)
    (raw_dir / "fake-issues" / "20261129.pdf").write_text(doc_text, encoding="utf-8")

    _write_csv(
        inv_path,
        INV_FIELDS,
        [
            _inv_row("fake-issues", est_articles="10"),
            _inv_row("fake-no-manifest"),
            _inv_row("fake-no-file"),
        ],
    )
    _write_csv(
        man_path,
        MAN_FIELDS,
        [
            {
                "doc_id": "fake-issues",
                "kind": "main",
                "url": "https://example.edu.tw/fake-issues.pdf",
                "fetched_at": "2026-11-29T10:00:00+08:00",
                "sha256": "sha1",
                "bytes": "100",
                "http_status": "200",
            },
            {
                "doc_id": "fake-no-file",
                "kind": "main",
                "url": "https://example.edu.tw/fake-no-file.pdf",
                "fetched_at": "2026-11-29T10:00:00+08:00",
                "sha256": "sha2",
                "bytes": "100",
                "http_status": "200",
            },
        ],
    )

    def parser_with_issue(pdf_path: str | Path) -> ParsedDocument:
        raw_text = Path(pdf_path).read_text(encoding="utf-8")
        # 模擬接行後表格黏成一行，確認表格偵測是以 raw_text 為準
        reflowed = (
            "第一條 收費如下：在學證明書 20 免費學生證補發 200歷年成績單 15\n"
            "第二條 第一條自 113 學年度入學者適用，修正時亦同。\n"
        )
        return ParsedDocument(
            text=reflowed,
            raw_text=raw_text,
            amended_date=date(2024, 5, 29),
            issues=["跨行連字號需人工確認：self- / directed"],
            # 後一列不在任何條文內，不可列入問題清單
            unmerged_rows=[TableRow(("學生證補發", "200")), TableRow(("附表", "999"))],
        )

    out = tmp_path / "out.jsonl"
    summary = build_chunks(inv_path, man_path, raw_dir, out, parser=parser_with_issue)

    assert summary.chunk_count == 2
    assert load_chunks(out)[0].amended_date == date(2024, 5, 29)
    assert any("跨行連字號" in msg for msg in summary.issues)
    assert any("差超過 20%" in msg for msg in summary.issues)
    assert any("fake-issues#art1: 條文疑似含表格內容" in msg for msg in summary.issues)
    assert any("附則跨條指定適用學年度" in msg for msg in summary.issues)
    unmerged = [msg for msg in summary.issues if "未能依框線還原" in msg]
    assert unmerged == ["fake-issues#art1: 1 列表格未能依框線還原"]
    assert any("fake-no-manifest: manifest.csv 找不到" in msg for msg in summary.issues)
    assert any("fake-no-file: 找不到本地快照檔" in msg for msg in summary.issues)
