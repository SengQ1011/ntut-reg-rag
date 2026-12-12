"""條文引用了沒收錄的法規時，在回答後面明講。"""

import re
from collections.abc import Collection, Sequence

from regrag.ingest import normalize_name

_QUOTED_REGULATION = re.compile(
    r"「([^「」]{2,60}?(?:辦法|要點|規定|學則|細則|準則|原則|須知|法|條例|規則|標準|作業程序))」"
)

_TYPE_SUFFIX = re.compile(r"(辦法|要點|規定|細則|準則|原則|須知|法|條例|規則|標準|作業程序)$")
# 去掉字尾後太短就太籠統（例如「大學法」→「大學」），改比全名
_MIN_STEM = 4


def _is_mentioned(name: str, answer: str) -> bool:
    stem = _TYPE_SUFFIX.sub("", name)
    return (stem if len(stem) >= _MIN_STEM else name) in answer


def uncollected_references(
    answer: str, cited_texts: Sequence[str], collected: Collection[str]
) -> list[str]:
    """引用條文用「」提到、回答也提到、但沒收錄的法規名稱，依出現順序、不重複。

    回答提到時可以省略「辦法」等字尾。
    """
    mentioned = "".join(answer.split())
    names = (
        normalize_name(name)
        for text in cited_texts
        # 條文原文可能在名稱中間換行
        for name in _QUOTED_REGULATION.findall(text.replace("\n", ""))
    )
    return list(
        dict.fromkeys(n for n in names if n not in collected and _is_mentioned(n, mentioned))
    )


def with_uncollected_notice(answer: str, names: Sequence[str]) -> str:
    if not names:
        return answer
    quoted = "、".join(f"「{n}」" for n in names)
    return f"{answer}\n\n（本系統沒有收錄{quoted}，這部分的內容請向承辦單位查詢。）"
