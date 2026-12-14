"""④ 負責的共用資料入口：讀 dev set／holdout 的題目（eval/dev.jsonl、eval/holdout.jsonl）。

其他模組（② 的 run 檔腳本等）一律用 `regrag.evaluation.load_queries`，不要另寫一份。
"""

import json
from pathlib import Path

from regrag.schemas import DevQuery


def load_queries(path: str | Path) -> list[DevQuery]:
    """讀 JSONL，每行驗證成 DevQuery，跳過空行。

    用 utf-8-sig 開檔：記事本或 Excel 存的檔案開頭常有 BOM，不去掉的話第一行會解析失敗。
    """
    with open(path, encoding="utf-8-sig") as f:
        return [DevQuery.model_validate(json.loads(line)) for line in f if line.strip()]
