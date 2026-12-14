"""RequestLog：每個請求寫一行 JSON，按日期分檔。"""

import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from regrag.api.request_log import RequestLog

TPE = timezone(timedelta(hours=8))


def _clock(*times: datetime):
    it = iter(times)
    return lambda: next(it)


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_writes_one_json_line_per_record(tmp_path: Path) -> None:
    t = datetime(2026, 11, 30, 14, 5, 6, 789000, tzinfo=TPE)
    log = RequestLog(tmp_path / "logs", now=_clock(t, t))

    log.write({"type": "ask", "query": "休學最多可以休幾年？"})
    log.write({"type": "feedback", "rating": "up"})

    path = tmp_path / "logs" / "requests-2026-11-30.jsonl"
    assert _lines(path) == [
        {"ts": "2026-11-30T14:05:06.789+08:00", "type": "ask", "query": "休學最多可以休幾年？"},
        {"ts": "2026-11-30T14:05:06.789+08:00", "type": "feedback", "rating": "up"},
    ]
    # 中文直接寫，不轉成 \uXXXX，方便人和 AI 直接 grep
    assert "休學" in path.read_text(encoding="utf-8")


def test_splits_files_by_local_date(tmp_path: Path) -> None:
    before = datetime(2026, 11, 30, 23, 59, 59, tzinfo=TPE)
    after = datetime(2026, 12, 1, 0, 0, 1, tzinfo=TPE)
    log = RequestLog(tmp_path, now=_clock(before, after))

    log.write({"n": 1})
    log.write({"n": 2})

    assert [r["n"] for r in _lines(tmp_path / "requests-2026-11-30.jsonl")] == [1]
    assert [r["n"] for r in _lines(tmp_path / "requests-2026-12-01.jsonl")] == [2]


def test_write_failure_does_not_raise(tmp_path: Path, caplog) -> None:
    """log 寫不進去不能讓使用者的請求跟著失敗，只記錯誤。"""
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("", encoding="utf-8")
    log = RequestLog(not_a_dir)

    with caplog.at_level(logging.ERROR):
        log.write({"type": "ask"})

    assert "request log" in caplog.text


def test_concurrent_writes_keep_lines_intact(tmp_path: Path) -> None:
    """/ask 跑在 thread pool，多個請求同時寫同一個檔。"""
    log = RequestLog(tmp_path)

    def worker(i: int) -> None:
        for j in range(20):
            log.write({"worker": i, "j": j, "pad": "x" * 2000})

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    (path,) = tmp_path.glob("requests-*.jsonl")
    assert len(_lines(path)) == 8 * 20
