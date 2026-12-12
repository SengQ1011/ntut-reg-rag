"""regrag.llm.programs：學制判斷、篩選與要不要反問。"""

from pathlib import Path

import pytest

from regrag.ingest import load_chunks
from regrag.llm import programs as programs_module
from regrag.llm.programs import (
    ALL_PROGRAMS,
    PROGRAMS,
    Plan,
    applied_programs,
    keep_programs,
    ordered,
    plan_for,
    program_of,
    programs_in_query,
)
from regrag.schemas import Chunk, Hit, RetrievalResult

CHUNKS_PATH = Path(__file__).parent.parent / "data" / "chunks.jsonl"

# 照學則原文：篇號後可能有多個空白，碩專的篇名是「進修部研究所碩士在職專班」
CHAPTERS = {
    "大學部": "第二篇 大學部 第三章 修業年限、學分、成績",
    "進修部二年制": "第三篇 進修部二年制 第三章 修業年限、學分、成績",
    "研究所": "第四篇 研究所 第三章 修業年限、學分、成績",
    "碩士在職專班": "第五篇 進修部研究所碩士在職專班 第三章 修業年限、學分、成績",
    "進修部四年制": "第七篇  進修部四年制 第三章 修業年限、學分、成績",
    "五專部": "第八篇 五專部 第三章 修業年限、畢業學分、成績",
}


def _chunk(base: Chunk, name: str, chapter: str | None) -> Chunk:
    return base.model_copy(update={"chunk_id": f"fake-xueze#{name}", "chapter": chapter})


@pytest.mark.parametrize(("program", "chapter"), CHAPTERS.items())
def test_program_of_reads_part_name(fake_chunks: list[Chunk], program: str, chapter: str) -> None:
    assert program_of(_chunk(fake_chunks[0], "x", chapter)) == program


@pytest.mark.parametrize("chapter", [None, "第一篇 總則", "第九篇 學籍管理", "第二章 校內輔系"])
def test_program_of_common_articles_is_none(fake_chunks: list[Chunk], chapter: str | None) -> None:
    assert program_of(_chunk(fake_chunks[0], "x", chapter)) is None


@pytest.mark.parametrize(
    ("query", "programs", "ambiguous"),
    [
        ("學生每學期最多可以修習多少學分？", set(), False),
        ("大學部學生每學期最多修幾學分？", {"大學部"}, False),
        ("五專生可以休學幾年？", {"五專部"}, False),
        ("碩士在職專班的修業年限？", {"碩士在職專班"}, False),  # 不能再被「碩士」拆成兩個
        ("進修部四年制怎麼轉系？", {"進修部四年制"}, False),
        ("博士生修業年限？", {"研究所"}, False),
        ("研究生最多修幾學分？", {"研究所", "碩士在職專班"}, True),
        ("進修部的學生可以雙主修嗎？", {"進修部二年制", "進修部四年制"}, True),
        ("大學部和五專的休學規定差在哪？", {"大學部", "五專部"}, False),
        # 連著寫的詞講的是同一個學制，取交集
        ("博士班研究生資格考", {"研究所"}, False),
        ("日間部四技學生可以雙主修嗎", {"大學部"}, False),
        ("進修部研究所碩士在職專班的修業年限？", {"碩士在職專班"}, False),
        ("進修部碩士在職專班可以休學幾次？", {"碩士在職專班"}, False),
        # 並列的詞是兩個學制，不能取交集把其中一個丟掉
        ("研究所和碩專的修業年限一樣嗎？", {"研究所", "碩士在職專班"}, True),
        ("日間部研究生可以休學幾年？", {"大學部", "研究所", "碩士在職專班"}, True),
    ],
)
def test_programs_in_query(query: str, programs: set[str], ambiguous: bool) -> None:
    found = programs_in_query(query)
    assert (set(found.programs), found.ambiguous) == (programs, ambiguous)


def test_ordered_follows_part_order() -> None:
    assert ordered(frozenset({"五專部", "大學部", "研究所"})) == ["大學部", "研究所", "五專部"]
    assert tuple(ordered(frozenset(PROGRAMS))) == PROGRAMS


def test_keep_programs_drops_other_programs_and_reranks(
    fake_chunks: list[Chunk], make_retrieval
) -> None:
    grad = _chunk(fake_chunks[0], "grad", CHAPTERS["研究所"])
    common = _chunk(fake_chunks[0], "common", "第九篇 學籍管理")
    other_rule = fake_chunks[1]  # 選課辦法，不分學制
    undergrad = _chunk(fake_chunks[0], "undergrad", CHAPTERS["大學部"])
    five = _chunk(fake_chunks[0], "five", CHAPTERS["五專部"])
    pool = make_retrieval("學分", [grad, common, other_rule, undergrad, five])

    result = keep_programs(pool, frozenset({"大學部"}), k=3)

    assert [h.chunk_id for h in result.hits] == [
        common.chunk_id,
        other_rule.chunk_id,
        "fake-xueze#undergrad",
    ]
    assert [h.rank for h in result.hits] == [1, 2, 3]
    assert result.query == pool.query
    assert [h.rank for h in pool.hits] == [1, 2, 3, 4, 5]  # 原本的結果不動


def test_keep_programs_also_filters_documents_for_other_programs(
    fake_chunks: list[Chunk], make_retrieval, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(programs_module.DOC_PROGRAMS, "fake-grad", frozenset({"研究所"}))
    grad_rule = fake_chunks[1].model_copy(update={"chunk_id": "fake-grad#a", "doc_id": "fake-grad"})
    pool = make_retrieval("q", [grad_rule, fake_chunks[1]])

    undergrad = keep_programs(pool, frozenset({"大學部"}), k=5)
    grad = keep_programs(pool, frozenset({"研究所"}), k=5)

    assert [h.chunk_id for h in undergrad.hits] == [fake_chunks[1].chunk_id]
    assert [h.chunk_id for h in grad.hits] == ["fake-grad#a", fake_chunks[1].chunk_id]
    # 反問規則只看學則的篇，辦法不算
    assert program_of(grad_rule) is None


_BEFORE_GRADUATE = {"大學部", "進修部四年制", "五專部"}


@pytest.mark.parametrize(
    ("doc_id", "programs"),
    [
        # 第 7 點限日間部全時就讀研究生
        ("ntut-graduate-internship-research-course", {"研究所"}),
        # 進修部（含碩專）、五專部各有自己的選課辦法
        ("ntut-course-selection", {"大學部", "研究所"}),
        ("ntut-delayed-major-declaration", {"大學部"}),
        ("ntut-english-graduation-threshold-from-110-2", _BEFORE_GRADUATE),
        ("ntut-early-graduation", _BEFORE_GRADUATE),
        ("ntut-masters-prestudy", set(PROGRAMS)),  # 刻意不篩
        ("ntut-admission-event-travel-subsidy", {"大學部", "五專部"}),
        ("ntut-regional-study-abroad", {"大學部", "研究所"}),
        ("ntut-skilled-student-competition-subsidy", {"大學部", "進修部四年制"}),
        ("ntut-technical-talent-student-guidance", {"大學部", "進修部四年制"}),
    ],
)
def test_document_programs_follow_applicable_students(doc_id: str, programs: set[str]) -> None:
    assert programs_module.DOC_PROGRAMS.get(doc_id) == programs


def test_every_collected_regulation_has_programs() -> None:
    # 讀真資料：新收錄的法規要決定適用學制，全校通用也要寫出來
    doc_ids = {chunk.doc_id for chunk in load_chunks(CHUNKS_PATH)}

    assert sorted(doc_ids - programs_module.DOC_PROGRAMS.keys()) == []
    assert sorted(programs_module.DOC_PROGRAMS.keys() - doc_ids) == []


@pytest.mark.parametrize(
    ("query", "program", "clarify", "plan"),
    [
        ("最多修幾學分？", ALL_PROGRAMS, True, Plan("最多修幾學分？")),
        (
            "研究生最多修幾學分？",
            "碩士在職專班",
            True,
            Plan("碩士在職專班 研究生最多修幾學分？", filter=frozenset({"碩士在職專班"})),
        ),
        ("最多修幾學分？", None, False, Plan("最多修幾學分？")),
        ("大學部最多修幾學分？", None, False, Plan("大學部最多修幾學分？")),  # answer() 照舊
        ("最多修幾學分？", None, True, Plan("最多修幾學分？")),  # 不看檢索結果猜要不要問
        # 手動選的學制：問題沒有模糊說法就不加前綴
        ("最多修幾學分？", "大學部", True, Plan("最多修幾學分？", filter=frozenset({"大學部"}))),
        (
            "大學部最多修幾學分？",
            None,
            True,
            Plan("大學部最多修幾學分？", filter=frozenset({"大學部"})),  # 已經寫了，不再加
        ),
        (
            "研究生最多修幾學分？",
            None,
            True,
            Plan("研究生最多修幾學分？", ask=frozenset({"研究所", "碩士在職專班"})),
        ),
    ],
)
def test_plan_for(query: str, program, clarify: bool, plan: Plan) -> None:
    assert plan_for(query, program, clarify) == plan


_GRAD = frozenset({"研究所", "碩士在職專班"})


@pytest.mark.parametrize(
    ("query", "default", "plan"),
    [
        # 問題沒寫學制：用記住的
        ("最多修幾學分？", "大學部", Plan("最多修幾學分？", filter=frozenset({"大學部"}))),
        ("最多修幾學分？", ALL_PROGRAMS, Plan("最多修幾學分？")),
        # 問題寫了別的學制：以問題為準
        ("五專可以休學幾年？", "大學部", Plan("五專可以休學幾年？", filter=frozenset({"五專部"}))),
        # 說法模糊但記住的是其中之一：直接用，不問
        (
            "研究生最多修幾學分？",
            "碩士在職專班",
            Plan("碩士在職專班 研究生最多修幾學分？", filter=frozenset({"碩士在職專班"})),
        ),
        # 說法模糊又對不上：問，選項也列出自己的學制
        ("研究生最多修幾學分？", "大學部", Plan("研究生最多修幾學分？", ask=_GRAD | {"大學部"})),
        ("研究生最多修幾學分？", ALL_PROGRAMS, Plan("研究生最多修幾學分？", ask=_GRAD)),
    ],
)
def test_plan_for_with_default_program(query: str, default, plan: Plan) -> None:
    assert plan_for(query, None, True, default) == plan


def test_default_program_still_applies_when_not_clarifying() -> None:
    assert plan_for("最多修幾學分？", None, False, "大學部").filter == frozenset({"大學部"})
    assert plan_for("研究生學分？", None, False, "大學部") == Plan("研究生學分？", filter=_GRAD)


def test_manual_choice_beats_query_and_default() -> None:
    plan = plan_for("五專可以休學幾年？", "大學部", True, "研究所")
    assert plan.filter == frozenset({"大學部"})


def test_applied_programs_lists_the_filter() -> None:
    assert applied_programs("研究生學分？", default_program="研究所") == ["研究所"]
    assert applied_programs("最多修幾學分？") == []
    assert applied_programs("研究生學分？", default_program="大學部") == []  # 要先問


def test_applied_programs_follows_clarify() -> None:
    assert applied_programs("研究生學分？", default_program="大學部", clarify=False) == [
        "研究所",
        "碩士在職專班",
    ]
    assert applied_programs("五專部學分？", clarify=False) == []


@pytest.mark.parametrize("program", ["研究所", "碩士在職專班"])
def test_graduate_students_keep_articles_their_part_refers_to(program: str) -> None:
    """學則第 70、84 條：研究生請假、休學、復學、違犯校規比照大學部的條文。"""
    chunks = {c.chunk_id: c for c in load_chunks(CHUNKS_PATH)}
    prefix = "ntut-academic-regulations#art"
    borrowed = [chunks[f"{prefix}{n}"] for n in ("28", "32", "35", "37", "40", "41", "42")]
    # 退學研究生有自己的第 71、85 條，大學部第 43 條不能套用
    dropped = chunks[f"{prefix}43"]
    hits = [
        Hit(chunk_id=c.chunk_id, chunk=c, score=1.0, rank=i)
        for i, c in enumerate([*borrowed, dropped], start=1)
    ]
    result = RetrievalResult(query="q", retriever="bm25", hits=hits, latency_ms=0)

    kept = keep_programs(result, frozenset({program}), k=10)

    assert [hit.chunk for hit in kept.hits] == borrowed
    assert keep_programs(result, frozenset({"五專部"}), k=10).hits == []
