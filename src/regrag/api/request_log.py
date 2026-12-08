"""Request log：每個請求寫一行 JSON 到 logs/requests-YYYY-MM-DD.jsonl。

給人和 AI Agent 事後 debug、統計用：用 request_id grep 就能找到那次請求的完整內容，
包含 LLM 解析失敗時的原始輸出。log 裡有使用者的提問，logs/ 不進 git。
"""

import json
import logging
import threading
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

LOG_DIR_ENV = "REGRAG_LOG_DIR"
DEFAULT_LOG_DIR = Path("logs")


def _local_now() -> datetime:
    return datetime.now().astimezone()


class RequestLog:
    """append-only 的 JSONL 紀錄。寫檔失敗只記 error，不丟例外，不能拖垮使用者的請求。"""

    def __init__(self, log_dir: Path, now: Callable[[], datetime] = _local_now) -> None:
        self._dir = log_dir
        self._now = now
        # /ask 跑在 thread pool；同時寫同一個檔時一次只讓一個 thread 寫，行才不會交錯
        self._lock = threading.Lock()

    def write(self, record: Mapping[str, Any]) -> None:
        ts = self._now()
        line = json.dumps(
            {"ts": ts.isoformat(timespec="milliseconds"), **record}, ensure_ascii=False
        )
        path = self._dir / f"requests-{ts:%Y-%m-%d}.jsonl"
        try:
            with self._lock:
                self._dir.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except OSError:
            logger.exception("request log 寫入失敗：%s", path)
