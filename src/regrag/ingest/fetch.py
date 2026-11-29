"""下載盤點表中的法規，存成快照並寫入 manifest。

用法：uv run python -m regrag.ingest.fetch [--only DOC_ID ...]
"""

import argparse
import csv
import hashlib
import http.client
import os
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

TAIPEI = timezone(timedelta(hours=8))
USER_AGENT = "regulation-inventory/0.1"
DELAY_SECONDS = 1.1
# 單一回應的大小上限
MAX_BYTES = 50 * 1024 * 1024
MANIFEST_FIELDS = ("doc_id", "kind", "url", "fetched_at", "sha256", "bytes", "http_status")
# 下載順序，不在表內的 priority 不下載
PRIORITY_ORDER = {"MVP": 0, "later": 1}
# 盤點表的 format 對應法規本文應有的副檔名
MAIN_EXT = {"html": "html", "pdf-text": "pdf", "pdf-scan": "pdf"}


@dataclass(frozen=True)
class Response:
    """一次請求的結果。"""

    status: int
    content_type: str
    body: bytes


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """不跟隨跳轉，讓 3xx 以 HTTPError 回報。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """一律回傳 None，表示不發出下一個請求。"""
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def http_get(url: str) -> Response:
    """發出一次 GET；非 2xx 或超過 MAX_BYTES 丟 OSError，內容不完整丟 HTTPException。"""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with OPENER.open(request, timeout=60) as reply:
        body = reply.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise OSError(f"回應超過 {MAX_BYTES} bytes")
        # 指定長度的 read 遇到提早斷線不會丟錯，剩餘長度不為 0 表示內容不完整
        if reply.length:
            raise http.client.IncompleteRead(body, reply.length)
        return Response(reply.status, reply.headers.get("Content-Type", ""), body)


def detect_ext(content_type: str, body: bytes) -> str | None:
    """回傳 "pdf" 或 "html"；空檔、其他類型或內容不是 PDF 時回傳 None。"""
    mime = content_type.split(";")[0].strip().lower()
    if mime == "application/pdf" and body.startswith(b"%PDF-"):
        return "pdf"
    if mime == "text/html" and body:
        return "html"
    return None


def snapshot_path(raw_dir: Path, doc_id: str, day: date, ext: str, n: int | None = None) -> Path:
    """回傳快照路徑；n 是沿革連結的順序，法規本文傳 None。"""
    prefix = "" if n is None else "history-"
    suffix = "" if n is None else f"-{n}"
    return raw_dir / doc_id / f"{prefix}{day:%Y%m%d}{suffix}.{ext}"


def record_snapshot(
    target: Path,
    manifest: Path,
    doc_id: str,
    kind: str,
    url: str,
    body: bytes,
    fetched_at: datetime,
    status: int,
) -> bool:
    """寫快照並在 manifest 加一列；目標檔已存在時不動任何檔案，回傳 False。"""
    if target.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "doc_id": doc_id,
        "kind": kind,
        "url": url,
        "fetched_at": fetched_at.isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(body).hexdigest(),
        "bytes": len(body),
        "http_status": status,
    }
    size = manifest.stat().st_size if manifest.exists() else None
    try:
        target.write_bytes(body)
        _append_row(manifest, row)
    except BaseException:
        # 殘檔或沒有 manifest 列的快照會讓下次執行誤判為已下載
        target.unlink(missing_ok=True)
        _restore_manifest(manifest, size)
        raise
    return True


def _restore_manifest(manifest: Path, size: int | None) -> None:
    """把 manifest 還原成寫入前的長度；size 是 None 表示原本不存在。"""
    if size is None:
        manifest.unlink(missing_ok=True)
    elif manifest.stat().st_size > size:
        os.truncate(manifest, size)


def _append_row(manifest: Path, row: dict) -> None:
    is_new = not manifest.exists() or manifest.stat().st_size == 0
    with open(manifest, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def select_rows(rows: list[dict], only: list[str] | None = None) -> list[dict]:
    """回傳要下載的列，MVP 在前；only 含不存在或不下載的 doc_id 時丟 ValueError。"""
    selected = [r for r in rows if r["priority"] in PRIORITY_ORDER]
    if only:
        unknown = set(only) - {r["doc_id"] for r in selected}
        if unknown:
            raise ValueError(f"不在下載範圍：{', '.join(sorted(unknown))}")
        selected = [r for r in selected if r["doc_id"] in only]
    return sorted(selected, key=lambda r: PRIORITY_ORDER[r["priority"]])


def _targets(row: dict) -> list[tuple[str, int | None]]:
    """回傳該法規要抓的 (網址, 沿革順序)，本文的順序是 None。"""
    history = [url.strip() for url in row["history_url"].split(";") if url.strip()]
    return [(row["url"], None), *((url, n) for n, url in enumerate(history, start=1))]


def download(
    rows: list[dict],
    raw_dir: Path,
    manifest: Path,
    get: Callable[[str], Response],
    sleep: Callable[[float], None],
    now: Callable[[], datetime],
) -> list[tuple[str, str, str]]:
    """逐一下載，回傳失敗的 (doc_id, 網址, 原因)；當天已有快照的不發出請求。"""
    failures = []
    for row in rows:
        doc_id = row["doc_id"]
        for url, n in _targets(row):
            if n is None:
                expected = MAIN_EXT.get(row["format"])
                if expected is None:
                    failures.append((doc_id, url, f"不支援的格式 {row['format']}"))
                    continue
                allowed = (expected,)
            else:
                # 沿革檔的類型要看回應才知道
                allowed = ("pdf", "html")
            # 每個目標只取一次時間，跨午夜時檢查和存檔仍是同一個日期
            fetched_at = now()
            day = fetched_at.date()
            if any(snapshot_path(raw_dir, doc_id, day, e, n).exists() for e in allowed):
                continue
            sleep(DELAY_SECONDS)
            try:
                response = get(url)
            except (OSError, ValueError, http.client.HTTPException) as error:
                failures.append((doc_id, url, str(error)))
                continue
            ext = detect_ext(response.content_type, response.body)
            if response.status != 200 or ext not in allowed:
                reason = (
                    f"status={response.status}, content_type={response.content_type!r}, "
                    f"bytes={len(response.body)}"
                )
                failures.append((doc_id, url, reason))
                continue
            saved = record_snapshot(
                snapshot_path(raw_dir, doc_id, day, ext, n),
                manifest,
                doc_id,
                "main" if n is None else "history",
                url,
                response.body,
                fetched_at,
                response.status,
            )
            if not saved:
                failures.append((doc_id, url, "快照已存在，下載內容未儲存"))
    return failures


def main(argv: list[str] | None = None) -> int:
    """讀盤點表並下載；有任何一份失敗時回傳 1。"""
    parser = argparse.ArgumentParser(description="下載法規快照")
    parser.add_argument("--inventory", type=Path, default=Path("data/inventory.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--only", nargs="+", metavar="DOC_ID", help="只下載指定的法規")
    args = parser.parse_args(argv)

    with open(args.inventory, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    try:
        rows = select_rows(rows, args.only)
    except ValueError as error:
        parser.error(str(error))
    failures = download(
        rows,
        raw_dir=args.raw,
        manifest=args.manifest,
        get=http_get,
        sleep=time.sleep,
        now=lambda: datetime.now(TAIPEI),
    )
    for doc_id, url, reason in failures:
        print(f"{doc_id} {url}：{reason}")
    print(f"處理 {len(rows)} 份，失敗 {len(failures)} 個網址")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
