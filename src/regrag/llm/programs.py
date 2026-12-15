"""學制：學則依學制分篇，沒指定學制的題目容易拿到別的學制的條文。

學則看篇名（chapter 是「第二篇 大學部 第一章 …」這種），其他辦法看 DOC_PROGRAMS。
總則、學籍管理、附則和標成全校通用的辦法，篩選時一律保留；
被別篇「比照」的條文也留給該學制（_BORROWED）。
"""

import re
from dataclasses import dataclass
from typing import Literal, get_args

from regrag.schemas import Chunk, Hit, RetrievalResult

Program = Literal["大學部", "進修部二年制", "進修部四年制", "研究所", "碩士在職專班", "五專部"]
PROGRAMS: tuple[Program, ...] = get_args(Program)

# 使用者選「各學制都看」：照沒有學制的方式回答，也不再反問
ALL_PROGRAMS = "全部"
ProgramChoice = Program | Literal["全部"]

# 篇名 → 學制；篇名照學則原文（篇號後可能有多個空白）
_PART = re.compile(r"^第\S+篇\s*(\S+)")
_PART_NAMES: dict[str, Program] = {
    "大學部": "大學部",
    "進修部二年制": "進修部二年制",
    "進修部四年制": "進修部四年制",
    "研究所": "研究所",
    "進修部研究所碩士在職專班": "碩士在職專班",
    "五專部": "五專部",
}

_ALL: frozenset[Program] = frozenset(PROGRAMS)
_UNDERGRAD: frozenset[Program] = frozenset({"大學部"})
_GRADUATE: frozenset[Program] = frozenset({"研究所", "碩士在職專班"})
_FOUR_YEAR: frozenset[Program] = frozenset({"大學部", "進修部四年制"})
_DAY_GRADUATE: frozenset[Program] = frozenset({"研究所"})
# 大學部、五專部，加上進修部四年制的學優專班
_BEFORE_GRADUATE: frozenset[Program] = _FOUR_YEAR | {"五專部"}

# 每部法規適用的學制（doc_id → 學制），依各辦法的適用對象；全校通用的也要列，
# 新收錄的法規沒列到時測試會失敗。某學制有自己的辦法但沒收錄時，不標給該學制，
# 免得拿別的學制的規定回答。
# 「碩士學位課程先修」「學士班逕修讀博士」刻意標全校：是大學部學生申請的，但問法會帶
# 「碩士」「博士」而篩成研究所。
DOC_PROGRAMS: dict[str, frozenset[Program]] = {
    # 學則另依篇名篩選，這裡只管總則、學籍管理、附則
    "ntut-academic-regulations": _ALL,
    # 只給五專部
    "ntut-junior-college-course-selection": frozenset({"五專部"}),
    # 只給大學部
    "ntut-undergraduate-internship-course": _UNDERGRAD,
    "ntut-delayed-major-declaration": _UNDERGRAD,  # 不分系學士班
    "ntut-chinese-placement-exam": _UNDERGRAD,
    "ntut-bilingual-learning-award": _UNDERGRAD,
    # 大學部與進修部四年制
    "ntut-military-service-flexible-study": _FOUR_YEAR,
    "ntut-english-placement-exam": _FOUR_YEAR,
    "ntut-department-transfer": _FOUR_YEAR,
    "ntut-minor": _FOUR_YEAR,
    "ntut-double-major": _FOUR_YEAR,
    "ntut-second-specialty": _FOUR_YEAR,
    "ntut-interdisciplinary-capstone": _FOUR_YEAR,
    "ntut-self-directed-learning-course": _FOUR_YEAR,
    "ntut-honor-student-award": _FOUR_YEAR,
    "ntut-math-placement-exam": _FOUR_YEAR,
    # 技優保送／甄審沒限日間部；進修部有沒有這兩個管道未確認，先多標
    "ntut-skilled-student-competition-subsidy": _FOUR_YEAR,
    "ntut-technical-talent-student-guidance": _FOUR_YEAR,
    # 大學部、進修部四年制、五專部
    "ntut-english-graduation-threshold-from-110-2": _BEFORE_GRADUATE,
    "ntut-english-course-credit-transfer-until-113": _BEFORE_GRADUATE,
    "ntut-english-course-exemption-from-114": _BEFORE_GRADUATE,
    "ntut-international-student-english-credit-transfer": _BEFORE_GRADUATE,
    "ntut-early-graduation": _BEFORE_GRADUATE,
    # 進修部另有書卷獎辦法
    "ntut-academic-excellence-award": frozenset({"大學部", "五專部"}),
    # 補助的升學活動只有日間部大學部和五專的招生
    "ntut-admission-event-travel-subsidy": frozenset({"大學部", "五專部"}),
    # 施行細則第 3 條限日間部大學部與研究所
    "ntut-regional-study-abroad": frozenset({"大學部", "研究所"}),
    # 進修部（含碩專）另有選課辦法，五專部另有專科部選課辦法
    "ntut-course-selection": frozenset({"大學部", "研究所"}),
    "ntut-tuition-payment-refund": frozenset({"大學部", "研究所", "五專部"}),
    "ntut-cross-division-course-selection": _ALL - {"五專部"},
    # 只給日間部研究生
    "ntut-graduate-internship-research-course": _DAY_GRADUATE,
    "ntut-graduate-english-graduation-threshold": _DAY_GRADUATE,
    "ntut-doctoral-degree-examination": _DAY_GRADUATE,
    "ntut-doctoral-candidacy-qualification": _DAY_GRADUATE,
    # 研究所與碩士在職專班
    "ntut-master-to-phd-direct-admission": _GRADUATE,
    "ntut-masters-degree-examination": _GRADUATE,
    "ntut-thesis-advisor-student-guidelines": _GRADUATE,
    "ntut-thesis-academic-ethics-violation": _GRADUATE,
    "ntut-graduate-research-ethics-education": _GRADUATE,
    "ntut-graduate-research-achievement-award": _GRADUATE,
    # 全校通用
    "ntut-masters-prestudy": _ALL,
    "ntut-bachelor-to-phd-direct-admission": _ALL,
    "ntut-suspension-withdrawal": _ALL,
    "ntut-study-abroad-enrollment-status": _ALL,
    "ntut-overseas-joint-degree": _ALL,
    "ntut-student-id-card": _ALL,
    "ntut-credit-transfer": _ALL,
    "ntut-intercollegiate-course-selection": _ALL,
    "ntut-summer-session": _ALL,
    "ntut-online-digital-course-credit": _ALL,
    "ntut-academic-program": _ALL,
    "ntut-semester-grade-submission-correction": _ALL,
    "ntut-examination-rules": _ALL,
    "ntut-cheating-disciplinary-notes": _ALL,
    "ntut-graduation-leaving-procedures": _ALL,
    "ntut-english-threshold-campus-test": _ALL,
    "ntut-graduation-qualification-review": _ALL,
    "ntut-foreign-language-certificate-award": _ALL,
    "ntut-emi-teaching-assistant-award": _ALL,
    "ntut-distance-learning": _ALL,
    "ntut-disaster-affected-student-protection": _ALL,
    "ntut-degree-title-conferral": _ALL,
    "ntut-certificate-fees": _ALL,
}

# 學則某篇寫「比照」別篇辦理的條文（chunk_id → 另外適用的學制），不放行就只剩「比照」那句。
# 第 70、84 條：研究生請假、休學、復學、違犯校規比照有關條文。退學研究生有自己的條文，不列。
_BORROWED: dict[str, frozenset[Program]] = {
    f"ntut-academic-regulations#art{number}": _GRADUATE
    for number in ("28", "32", "35", "37", "40", "41", "42")
}

# 寫著「比照」的條文 → 它適用的學制；模型要看到它，才知道為什麼別篇的條文適用
_REFERRERS: dict[str, Program] = {
    "ntut-academic-regulations#art70": "研究所",
    "ntut-academic-regulations#art84": "碩士在職專班",
}

# 問題裡的說法 → 可能的學制。長的先比對，比對到的字不再給短的用
_KEYWORDS: dict[str, frozenset[Program]] = {
    "進修部研究所碩士在職專班": frozenset({"碩士在職專班"}),
    "進修部碩士在職專班": frozenset({"碩士在職專班"}),
    "進修部二年制": frozenset({"進修部二年制"}),
    "進修部四年制": frozenset({"進修部四年制"}),
    "碩士在職專班": frozenset({"碩士在職專班"}),
    "在職專班": frozenset({"碩士在職專班"}),
    "碩專": frozenset({"碩士在職專班"}),
    "大學部": frozenset({"大學部"}),
    "日間部": frozenset({"大學部"}),
    "二年制": frozenset({"進修部二年制"}),
    "二技": frozenset({"進修部二年制"}),
    "五專": frozenset({"五專部"}),
    "博士": frozenset({"研究所"}),
    "研究所": frozenset({"研究所", "碩士在職專班"}),
    "研究生": frozenset({"研究所", "碩士在職專班"}),
    "碩士": frozenset({"研究所", "碩士在職專班"}),
    "進修部": frozenset({"進修部二年制", "進修部四年制"}),
    "四年制": frozenset({"大學部", "進修部四年制"}),
    "四技": frozenset({"大學部", "進修部四年制"}),
}
_KEYWORD_RE = re.compile("|".join(sorted(_KEYWORDS, key=len, reverse=True)))
# 兩個說法中間只隔這些字，講的是同一個學制（「博士班研究生」「日間部四技」）
_SAME_PHRASE = re.compile(r"[班生部的\s]*")


@dataclass(frozen=True)
class QueryPrograms:
    """問題裡提到的學制。ambiguous：有說法對到不只一個學制（例如「研究生」），要再問。"""

    programs: frozenset[Program]
    ambiguous: bool


def program_of(chunk: Chunk) -> Program | None:
    """條文屬於哪個學制；不分學制的條文（含其他辦法）是 None。"""
    match = _PART.match(chunk.chapter or "")
    return _PART_NAMES.get(match.group(1)) if match else None


def _phrase_programs(query: str) -> list[frozenset[Program]]:
    """每段說法可能的學制。連著寫的取交集；沒有交集或中間有「和」之類的字就分開算。"""
    phrases: list[frozenset[Program]] = []
    end = 0
    for match in _KEYWORD_RE.finditer(query):
        group = _KEYWORDS[match.group()]
        joined = phrases and _SAME_PHRASE.fullmatch(query, end, match.start())
        if joined and phrases[-1] & group:
            phrases[-1] &= group
        else:
            phrases.append(group)
        end = match.end()
    return phrases


def programs_in_query(query: str) -> QueryPrograms:
    matched = _phrase_programs(query)
    programs = frozenset().union(*matched)
    return QueryPrograms(programs, any(len(group) > 1 for group in matched))


def ordered(programs: frozenset[Program]) -> list[Program]:
    """依學則的篇次排，畫面上的按鈕順序才固定。"""
    return [p for p in PROGRAMS if p in programs]


def _applies_to(chunk: Chunk, programs: frozenset[Program]) -> bool:
    """這條對選的學制適不適用；沒標學制的條文都適用。"""
    program = program_of(chunk)
    limited = frozenset({program}) if program else DOC_PROGRAMS.get(chunk.doc_id)
    if limited is None:
        return True
    return bool((limited | _BORROWED.get(chunk.chunk_id, frozenset())) & programs)


def keep_programs(
    result: RetrievalResult, programs: frozenset[Program], k: int | None = None
) -> RetrievalResult:
    """去掉只給其他學制的條文，取前 k 條（None 代表全部）並重新編 rank。不分學制的條文都保留。"""
    kept = [hit for hit in result.hits if _applies_to(hit.chunk, programs)][:k]
    hits = [hit.model_copy(update={"rank": rank}) for rank, hit in enumerate(kept, start=1)]
    return result.model_copy(update={"hits": hits})


def borrows(programs: frozenset[Program]) -> bool:
    """這些學制有沒有條文要比照別篇。"""
    return bool(programs & frozenset(_REFERRERS.values()))


def add_borrowed(
    result: RetrievalResult,
    pool: RetrievalResult,
    plain: RetrievalResult,
    programs: frozenset[Program],
    k: int,
    *,
    reranked: bool = False,
) -> RetrievalResult:
    """在照學制篩完（有重排時已重排）的前 k 條 result 裡，補上被比照的條文。

    pool 是實際檢索的結果，plain 是用原問題檢索的結果（沒加學制名稱時兩者相同）。
    被比照的條文原文沒有學制名稱，加了名稱常排不進前 k，所以看 plain。
    plain 的前 k 條有被比照的條文時，「比照」那條和它們排到最前面，擠掉最後幾條。
    reranked：result 重排過時，靠重排才進前 k 條的被比照條文也一樣處理。
    這時補進來的條文分數改成從其餘條文的最高分逐名加 1，只表示順序（見 _scores_on_top）。
    順序不能反過來：排在後面時，模型常照著內容回答，citations 卻填成別條。
    """
    top = keep_programs(plain, programs, k).hits
    if reranked:
        seen = {h.chunk_id for h in top}
        top = [*top, *(h for h in result.hits if h.chunk_id not in seen)]
    borrowed = [h for h in top if _BORROWED.get(h.chunk_id, frozenset()) & programs]
    if not borrowed:
        return result
    found = {h.chunk_id: h for h in [*plain.hits, *pool.hits]}
    referrers = [h for key, h in found.items() if _REFERRERS.get(key) in programs]
    needed = [*referrers, *borrowed][:k]
    needed_ids = {h.chunk_id for h in needed}
    others = [h for h in result.hits if h.chunk_id not in needed_ids][: k - len(needed)]
    ranked = [*needed, *others]
    scores = _scores_on_top(needed, others) if reranked else [h.score for h in ranked]
    hits = [
        h.model_copy(update={"rank": r, "score": score})
        for r, (h, score) in enumerate(zip(ranked, scores, strict=True), start=1)
    ]
    return result.model_copy(update={"hits": hits})


def _scores_on_top(needed: list[Hit], others: list[Hit]) -> list[float]:
    """重排後 others 是 RRF 分數，needed 是 BM25 分數，尺度不同；needed 改成從 others
    最高分逐名加 1，整份分數才會隨 rank 遞減，依 score 排序的工具不會讀錯名次。"""
    top = others[0].score if others else 0.0
    return [top + len(needed) - i for i in range(len(needed))] + [h.score for h in others]


@dataclass(frozen=True)
class Clarification:
    """先問使用者是哪個學制。options 依篇次排；畫面另外加「各學制都看」。"""

    options: tuple[Program, ...]


@dataclass(frozen=True)
class Plan:
    """檢索前就決定好的做法：filter 有值就照學制篩；ask 有值就先問使用者。

    search_query：實際拿去檢索、也交給模型的問題。
    """

    search_query: str
    filter: frozenset[Program] | None = None
    ask: frozenset[Program] | None = None


def plan_for(
    query: str,
    program: ProgramChoice | None,
    clarify: bool,
    default_program: ProgramChoice | None = None,
) -> Plan:
    """決定看哪個學制。優先順序：這題手動選的 > 問題裡寫的 > 記住的預設。

    都沒給學制、clarify=False 時照原樣（answer() 的行為）。

    問題的說法模糊（「研究生」）時把學制名稱加在前面再檢索：條文常寫「碩士在職專班
    修業年限…」，只靠篩選，字面相近的別條會把它擠出前 k 條。其他問題不加，加了反而
    讓提到學制名稱的條文蓋過真正相關的。
    """
    if program == ALL_PROGRAMS or (program is None and default_program is None and not clarify):
        return Plan(query)
    found = programs_in_query(query)
    own = None if default_program == ALL_PROGRAMS else default_program
    if program is None:
        if found.programs and not found.ambiguous:
            return Plan(query, filter=found.programs)
        if own and (not found.programs or own in found.programs):
            program = own
    if program is not None:
        search_query = f"{program} {query}" if found.ambiguous else query
        return Plan(search_query, filter=frozenset({program}))
    if not found.programs:
        return Plan(query)
    if clarify:
        return Plan(query, ask=found.programs | ({own} if own else set()))
    return Plan(query, filter=found.programs)


def applied_programs(
    query: str,
    program: ProgramChoice | None = None,
    default_program: ProgramChoice | None = None,
    *,
    clarify: bool = True,
) -> list[Program]:
    """這題會篩成哪些學制，給畫面標示和 log 用；空的代表不篩（或要先問）。

    clarify 要和實際回答時傳給 answer_steps 的一樣，兩者篩的學制可能不同。
    """
    plan = plan_for(query, program, clarify, default_program)
    return ordered(plan.filter or frozenset())
