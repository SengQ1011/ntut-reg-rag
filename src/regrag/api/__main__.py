"""uv run python -m regrag.api：啟動網頁與 API。

位址可用 REGRAG_HOST、REGRAG_PORT 改；request log 寫到 REGRAG_LOG_DIR（預設 logs/）。
"""

import os
from pathlib import Path

import uvicorn

from regrag.api.app import create_app
from regrag.api.request_log import DEFAULT_LOG_DIR, LOG_DIR_ENV, RequestLog

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def main() -> None:
    host = os.environ.get("REGRAG_HOST", "").strip() or DEFAULT_HOST
    port = int(os.environ.get("REGRAG_PORT", "").strip() or DEFAULT_PORT)
    log_dir = Path(os.environ.get(LOG_DIR_ENV, "").strip() or DEFAULT_LOG_DIR)
    uvicorn.run(create_app(request_log=RequestLog(log_dir)), host=host, port=port)


if __name__ == "__main__":
    main()
