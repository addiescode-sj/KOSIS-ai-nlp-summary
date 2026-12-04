"""T3-107 (PlanPolicy.period_cap): the period a question leaves open is not after today, and a month is written as
people read it ('2026년 9월', not '202609년'). The tables are made up."""

from __future__ import annotations

from datetime import date

from kosis_chat.analyze import rules
from kosis_chat.chart import builders
from kosis_chat.judge import texts
from kosis_chat.judge.question import parse
from kosis_chat.judge.rules import judge
from kosis_chat.prepare.index import index_of
from kosis_chat.prepare.schemas import Cell, TableInput, TableMeta
from kosis_chat.render.text import default_sentence
from kosis_chat.shared.periods import capped, period_cap

TODAY = date(2026, 12, 4)
AXIS = "시도별"


def table(key: str, periods: tuple[str, ...]) -> TableInput:
    cells = []
    for n, period in enumerate(periods):
        value = float(100 + n)
        cells.append(Cell("총인구", {AXIS: "전국"}, period, str(value), "명", "|".join(("T1", "00", period)),
                          {AXIS: "00"}, "T1", "ok", value, value))
    meta = TableMeta(key, "가상 인구 추계", "가상 조사", "가상 기관", "Y", "https://example.invalid/t", "2026-01-01",
                     "parquet", "0")
    return TableInput(meta, tuple(cells))


PROJECTION = table("FAKE107P", ("2020", "2024", "2025", "2026", "2030", "2050", "2072"))
NO_2026 = table("FAKE107Q", ("2020", "2024", "2025", "2030", "2072"))


def latest(question: str, t: TableInput, on: bool = True) -> str:
    with period_cap(TODAY if on else None, question):
        return judge(question, t, index_of(t)).default_applied.get("period", "")


def test_capped_keeps_the_periods_not_after_today():
    periods = ["2025", "2026", "2030", "202601", "202612", "202701"]
    with period_cap(TODAY):
        assert capped(periods) == ["2025", "2026", "202601", "202612"]
        assert capped(["2030", "2072"]) == ["2030", "2072"]  # none left: as they are
    assert capped(periods) == periods  # no cap set (off): as before
    with period_cap(None):
        assert capped(periods) == periods
    with period_cap(TODAY, "2050년 장래 인구 전망"):  # the future asked: no cap
        assert capped(periods) == periods


def test_the_open_period_is_this_year_else_last_year():
    assert latest("전국 총인구는?", PROJECTION) == "latest (2026)"
    assert latest("전국 총인구는?", NO_2026) == "latest (2025)"
    assert latest("전국 총인구는?", PROJECTION, on=False) == "latest (2072)"  # off: as before
    assert latest("미래의 전국 총인구는?", PROJECTION) == "latest (2072)"  # the future asked


def test_a_named_period_is_kept():
    index = index_of(PROJECTION)
    with period_cap(TODAY, "2050년 전국 총인구는?"):
        assert latest("2050년 전국 총인구는?", PROJECTION) == ""  # a named period: no default
        assert rules.rule_plan("2050년 전국 총인구는?", index).periods == ["2050"]


def test_the_recent_years_end_this_year():
    index = index_of(PROJECTION)
    question = "최근 3년 전국 총인구"
    with period_cap(TODAY, question):
        assert rules._recent_years(parse(index, question).periods, index, question) == ["2024", "2025", "2026"]
    assert rules._recent_years(parse(index, question).periods, index, question) == ["2030", "2050", "2072"]


def test_a_month_is_written_as_people_read_it():
    assert default_sentence({"period": "latest (202609)"}) == "질문에 시점이 없어 가장 최근 시점인 2026년 9월 기준으로 답합니다."
    assert default_sentence({"period": "latest (2024)"}) == "질문에 시점이 없어 가장 최근 시점인 2024년 기준으로 답합니다."
    assert default_sentence({"period": "latest (202609) vs previous (202608)"}) == (
        "질문에 시점이 없어 가장 최근 시점인 2026년 9월을 그 직전 시점 2026년 8월과 비교합니다.")
    assert default_sentence({"period": "recent 4 points (202606~202609)"}) == (
        "질문에 시점이 없어 최근 4개 시점(2026년 6월~9월)으로 답합니다.")
    assert default_sentence({"period": "recent 3 points (2022~2024)"}) == "질문에 시점이 없어 최근 3개 시점(2022~2024년)으로 답합니다."
    assert texts._default_text("latest (202609)") == "가장 최근 시점 2026년 9월"
    assert texts._default_text("latest (2024)") == "가장 최근 시점 2024"


def test_chart_labels_write_months_out():
    assert builders._differing([({}, "202601"), ({}, "202602")]) == ["2026년 1월", "2026년 2월"]
    assert builders._differing([({}, "2024"), ({}, "2025")]) == ["2024", "2025"]  # years as before
    assert builders._common([({}, "202609")]) == "2026년 9월"


def test_a_timeline_keeps_the_asked_kind_of_period():
    from kosis_chat.compute.schemas import Computed
    from kosis_ai.schemas import Fact

    fact = Fact(id="f1", value=3.0, unit="명", period="2026", dims={AXIS: "전국"}, source_ref="T1|00|2026")
    series = [{"period": p, "value": float(n)} for n, p in enumerate(("2025", "2026", "202601", "202602", "2027"))]
    computed = Computed.model_construct(main=["f1"], series=series, pattern=None)
    spec = builders._value(computed, {"f1": fact})
    assert [pt.period for pt in spec.series[0].points] == ["2025", "2026", "2027"]  # no month among the years
