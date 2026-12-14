"""讀 data/manifest.csv：每部法規最新的法規本文快照。"""

import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

# 盤點表的 format 對應法規本文應有的副檔名
MAIN_EXT = {"html": "html", "pdf-text": "pdf", "pdf-scan": "pdf"}


@dataclass(frozen=True)
class SnapshotRecord:
    """單份法規最新的主要快照紀錄。"""

    doc_id: str  # 法規代碼
    url: str  # 原始下載連結
    fetched_at: str  # ISO 擷取時間
    sha256: str  # 原始檔 SHA-256
    path: Path  # 本地快照檔案路徑


def snapshot_path(raw_dir: Path, doc_id: str, day: date, ext: str, n: int | None = None) -> Path:
    """回傳快照路徑；n 是沿革連結的順序，法規本文傳 None。"""
    prefix = "" if n is None else "history-"
    suffix = "" if n is None else f"-{n}"
    return raw_dir / doc_id / f"{prefix}{day:%Y%m%d}{suffix}.{ext}"


def load_latest_main_snapshots(
    manifest_path: str | Path = "data/manifest.csv",
    raw_dir: str | Path = "data/raw",
    formats: dict[str, str] | None = None,
) -> dict[str, SnapshotRecord]:
    """讀取 manifest.csv，為每個 doc_id 選出 kind=main 且 fetched_at 最新的快照。

    manifest 只會往後加列，同一部法規重抓過會有多列，這裡只留最新那次。
    raw_dir 與 formats 只用來算 path；只要抓取日期時用預設值即可。
    檔案不存在時丟 FileNotFoundError。
    """
    latest: dict[str, SnapshotRecord] = {}
    with open(manifest_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("kind") != "main":
                continue
            doc_id = row["doc_id"]
            fetched_at = row["fetched_at"]
            if doc_id in latest and fetched_at <= latest[doc_id].fetched_at:
                continue
            day = datetime.fromisoformat(fetched_at).date()
            fmt = (formats or {}).get(doc_id, "")
            ext = MAIN_EXT.get(fmt) or (
                "html" if row["url"].lower().endswith((".html", ".htm", ".php")) else "pdf"
            )
            latest[doc_id] = SnapshotRecord(
                doc_id=doc_id,
                url=row["url"],
                fetched_at=fetched_at,
                sha256=row["sha256"],
                path=snapshot_path(Path(raw_dir), doc_id, day, ext),
            )
    return latest
