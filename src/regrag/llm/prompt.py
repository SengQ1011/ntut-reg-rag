"""組 prompt。條文依檢索 rank 標成 [1]、[2]…，LLM 引用時只回編號。"""

from collections.abc import Sequence

from regrag.schemas import Hit

_INSTRUCTION = "你是國立臺北科技大學的校規問答助理。只能根據下面提供的條文回答問題。"

_RULES = """\
## 回答規則
1. 只根據上面的條文回答，不可使用條文以外的知識，用繁體中文回答。
2. 條文提到附表、附件，但上面沒有附上它的內容時，不要自己推測分數、金額等數字。\
條文有寫標準就照寫，並說明詳細對照請見條文所指的附表或附件；\
條文沒寫標準就只說明規定在該附表或附件，仍要附上引用，不算拒答。
3. 把回答用到的條文編號放進 citations，例如 [1, 3]；只能用上面出現過的編號。
4. answer 提到條文時，照抄條文標題的法規名稱和條號，\
例如標題是「[3] ○○辦法 第五條」就寫「依○○辦法第五條」。\
方括號裡的編號只是資料順序，不是條號；answer 裡不要寫 [1] 這類編號，編號只放在 citations。
5. 如果上面的條文都無法回答這個問題，refused 設為 true，citations 留空。
6. 只輸出一個 JSON 物件，不要輸出任何其他文字，格式如下：
{"answer": "回答內容", "citations": [1], "refused": false}"""


def _format_article(number: int, hit: Hit, include_chapter: bool) -> str:
    c = hit.chunk
    header = f"[{number}] {c.doc_title} {c.article_no}"
    if include_chapter and c.chapter:
        header += f"（篇章：{c.chapter}）"
    if c.applies_to:
        header += f"（適用：{c.applies_to}）"
    return f"{header}\n{c.text}"


def _asker_section(programs: Sequence[str]) -> str:
    if not programs:
        return ""
    return (
        f"## 提問者的學制\n{'、'.join(programs)}\n"
        "只回答這個學制適用的規定。條文同時寫了其他學制時，其他學制的部分不要寫進 answer。\n\n"
    )


def build_prompt(
    query: str,
    hits: list[Hit],
    *,
    include_chapter: bool = True,
    programs: Sequence[str] = (),
) -> str:
    """條文原文照放、不改字；編號從 1 開始，順序同 hits。

    include_chapter=False 時不放篇章名，給「有無 chapter」的端到端比較用。
    programs：提問者的學制；空的就不寫這一段。
    """
    articles = "\n\n".join(
        _format_article(i, hit, include_chapter) for i, hit in enumerate(hits, start=1)
    )
    asker = _asker_section(programs)
    return f"{_INSTRUCTION}\n\n## 條文\n{articles}\n\n{asker}## 問題\n{query}\n\n{_RULES}"
