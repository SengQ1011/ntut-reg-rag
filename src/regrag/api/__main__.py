"""uv run python -m regrag.api：啟動網頁與 API。位址可用 REGRAG_HOST、REGRAG_PORT 改。"""

import os

import uvicorn

from regrag.api.app import create_app

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def main() -> None:
    host = os.environ.get("REGRAG_HOST", "").strip() or DEFAULT_HOST
    port = int(os.environ.get("REGRAG_PORT", "").strip() or DEFAULT_PORT)
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    main()
