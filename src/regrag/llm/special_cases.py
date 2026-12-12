"""有前提才適用的辦法（受災、服役、出國、聯合學制）。

這些辦法的條文本身常只寫「學生」，前提寫在總則；檢索把它排在前面時，模型會拿它當一般規定
回答。交給模型前排到最後，一般規定才會先被看到。不拿掉：問的人可能正是那種情況。
"""

from regrag.schemas import Hit

CONDITIONAL_DOCS: frozenset[str] = frozenset(
    {
        "ntut-disaster-affected-student-protection",
        "ntut-military-service-flexible-study",
        "ntut-study-abroad-enrollment-status",
        "ntut-overseas-joint-degree",
    }
)


def special_cases_last(hits: list[Hit]) -> list[Hit]:
    """回傳新清單，兩組各自維持原順序。只用來排 prompt，rank 不重編。"""
    return sorted(hits, key=lambda hit: hit.chunk.doc_id in CONDITIONAL_DOCS)
