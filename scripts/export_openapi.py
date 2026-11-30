"""匯出 FastAPI 的 OpenAPI，給前端產生 TypeScript 型別（web/ 的 npm run gen:api 會呼叫）。

用法：
    uv run python scripts/export_openapi.py web/node_modules/.tmp/openapi.json
"""

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from regrag.api.app import create_app
from regrag.api.stream import Step


def _unused_steps(query: str, k: int) -> Iterator[Step]:
    """只產生文件、不會被呼叫；傳進去是為了不讀 REGRAG_BACKEND。"""
    raise NotImplementedError
    yield  # 讓它成為 generator，型別與真的 answer_steps 一致


def build_openapi() -> dict[str, Any]:
    app = create_app(steps_fn=_unused_steps, static_dir=Path("no-static-dir"))
    return app.openapi()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="輸出的 openapi.json 路徑")
    args = parser.parse_args(argv)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(build_openapi(), ensure_ascii=False, indent=2, sort_keys=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
