"""④ 讀 request log（logs/requests-YYYY-MM-DD.jsonl）裡的回答，給引用檢查等事後分析用。

寫 log 的是 ③ 的 `regrag.api.request_log`，這裡只讀，不改 log 原檔。

舊資料的相容處理（#35）：
#31 之前寫的拒答沒有 `refusal_reason`，直接用現在的合約讀會被擋。
當時的程式只有兩種拒答，從檢索結果就能分辨，所以讀取時依當時的規則補回：
- 檢索 0 筆命中 → `"no_hits"`（沒有呼叫 LLM）
- 有命中 → `"llm_refused"`（LLM 看過條文後回 refused）
補過的回答 `LoggedAnswer.reason_inferred` 為 True，報告時可以分開列。
"""

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from regrag.schemas import Answer, RefusalReason


@dataclass(frozen=True)
class LoggedAnswer:
    """log 裡一筆有回答的請求。"""

    ts: str
    request_id: str
    endpoint: str
    answer: Answer
    reason_inferred: bool  # refusal_reason 是讀取時補的（#31 之前的拒答）


def infer_refusal_reason(data: Mapping[str, Any]) -> RefusalReason:
    """依 #31 之前 generate() 的規則，從檢索結果推回拒答原因。

    retrieval 或 hits 的型別不對時丟 ValueError（呼叫端會補上檔名與行號）。
    """
    retrieval = data.get("retrieval")
    if not isinstance(retrieval, Mapping):
        raise ValueError("answer.retrieval 不是物件")
    hits = retrieval.get("hits", [])
    if not isinstance(hits, list):
        raise ValueError("answer.retrieval.hits 不是陣列")
    return "llm_refused" if hits else "no_hits"


def parse_answer(data: Mapping[str, Any]) -> tuple[Answer, bool]:
    """把 log 裡的 answer 物件轉成 Answer；舊的拒答缺 refusal_reason 時補上。

    回傳 (Answer, 是否補了 refusal_reason)。其他欄位不對照樣丟 ValidationError；
    data 不是物件時丟 ValueError。
    """
    if not isinstance(data, Mapping):
        raise ValueError(f"answer 不是物件：{type(data).__name__}")
    if data.get("refused") is True and "refusal_reason" not in data:
        fixed = {**data, "refusal_reason": infer_refusal_reason(data)}
        return Answer.model_validate(fixed), True
    return Answer.model_validate(data), False


def _records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8-sig") as f:
        for no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{no} 不是合法的 JSON：{exc}") from exc


def load_logged_answers(paths: Iterable[str | Path]) -> list[LoggedAnswer]:
    """讀一或多個 log 檔，只取有 Answer 的 ask 請求（feedback、失敗、反問都略過）。

    依檔案順序、行順序回傳。某行的 answer 不合合約時，錯誤訊息帶檔名與行號。
    """
    logged: list[LoggedAnswer] = []
    for p in paths:
        path = Path(p)
        for no, record in _records(path):
            if record.get("type") != "ask" or "answer" not in record:
                continue
            try:
                answer, inferred = parse_answer(record["answer"])
            except ValueError as exc:  # pydantic.ValidationError 是 ValueError 的子類別
                raise ValueError(f"{path}:{no} 的 answer 不合合約：{exc}") from exc
            logged.append(
                LoggedAnswer(
                    ts=record.get("ts", ""),
                    request_id=record.get("request_id", ""),
                    endpoint=record.get("endpoint", ""),
                    answer=answer,
                    reason_inferred=inferred,
                )
            )
    return logged
