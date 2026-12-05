"""T3-109 S2b (PlanPolicy.rank_n): "상위 N곳" is answered with N places when the switch is on, and everything stays as
before when it is off. Made-up islands and values (가상 데이터)."""

from __future__ import annotations

import pytest

from kosis_ai.schemas import ChartPoint, ChartSeries, ChartSpec, Fact, FactPart, PlanV3, RankStep, StatResult, TextPart
from kosis_chat.analyze.write import asked_places, rank_n_hint
from kosis_chat.chart.builders import _extreme as chart_extreme
from kosis_chat.chart.decide import MAX_BARS, trim
from kosis_chat.compose.compose import RANK_RULE, user_prompt
from kosis_chat.compose.template import _extreme
from kosis_chat.compose.verify import verify
from kosis_chat.compute import Computed
from kosis_chat.shared.rank_n import asked_keep, rank_n, rank_n_on

NOTES = ("가장 높음", "두 번째", "3번째")


def cell(fid: str, label: str, value: float, note: str | None = None) -> Fact:
    return Fact(id=fid, value=value, unit="명", period="2024", dims={"섬별": label}, note=note,
                source_ref=f"DT_FAKE|T1|{fid[1:]}|2024")


def ranking(labels=("가람섬", "나래섬", "다온섬"), main=("f1", "f2", "f3")) -> Computed:
    facts = [cell(f"f{n}", label, 900.0 - 100 * n, NOTES[n - 1]) for n, label in enumerate(labels, 1)]
    return Computed(result=StatResult(facts=facts), main=list(main),
                    picked={"winner": "f1", "runner_up": "f2", "place_3": "f3"})


def text(parts) -> str:
    return "".join(getattr(p, "text", None) or f"<{p.fact_id}>" for p in parts)


# ---------------------------------------------------------------- switch


def test_switch_is_off_by_default_and_restored_after_the_block():
    assert rank_n_on() is False
    with rank_n(True):
        assert rank_n_on() is True
    assert rank_n_on() is False


# ---------------------------------------------------------------- template


def test_template_off_names_winner_and_runner_up_only():
    computed = ranking()
    said = text(_extreme(computed.result.facts, computed))
    assert "가람섬" in said and "<f1>" in said and "나래섬" in said and "<f2>" in said
    assert "다온섬" not in said and "<f3>" not in said


def test_template_on_lists_every_kept_place_in_order():
    computed = ranking()
    with rank_n(True):
        said = text(_extreme(computed.result.facts, computed))
    marks = ["가람섬(<f1>)", "나래섬(<f2>)", "다온섬(<f3>)"]
    assert all(m in said for m in marks)
    assert [said.index(m) for m in marks] == sorted(said.index(m) for m in marks)


def test_template_on_keeps_two_places_when_a_place_is_not_main():
    computed = ranking(main=("f1", "f2"))
    with rank_n(True):
        said = text(_extreme(computed.result.facts, computed))
    assert "<f3>" not in said and "다온섬" not in said


# ---------------------------------------------------------------- verify

NAMED = [TextPart(text="가람섬 "), FactPart(fact_id="f1"), TextPart(text=", 나래섬 "), FactPart(fact_id="f2"),
         TextPart(text=", 다온섬 "), FactPart(fact_id="f3"), TextPart(text="입니다.")]
UNNAMED = [TextPart(text="가람섬 "), FactPart(fact_id="f1"), TextPart(text=", 나래섬 "), FactPart(fact_id="f2"),
           TextPart(text=", 그리고 "), FactPart(fact_id="f3"), TextPart(text="입니다.")]


def test_verify_off_adds_no_name_problem():
    assert verify(UNNAMED, ranking()) == []


def test_verify_on_reports_a_ranked_fact_without_its_name():
    with rank_n(True):
        problems = verify(UNNAMED, ranking())
    assert len(problems) == 1
    assert "순위 사실의 이름" in problems[0] and "{f3}(다온섬)" in problems[0]


def test_verify_on_passes_when_every_name_is_there():
    with rank_n(True):
        assert verify(NAMED, ranking()) == []


def test_verify_on_accepts_the_name_without_its_city_tail():
    computed = ranking(labels=("가람광역시", "나래특별시", "다온광역시"))
    parts = [TextPart(text="가람 "), FactPart(fact_id="f1"), TextPart(text=", 나래 "), FactPart(fact_id="f2"),
             TextPart(text=", 다온 "), FactPart(fact_id="f3"), TextPart(text="입니다.")]
    with rank_n(True):
        assert verify(parts, computed) == []


# ---------------------------------------------------------------- the model's prompt


def test_compose_prompt_has_the_rank_rule_only_when_on():
    computed = ranking()
    off = user_prompt("상위 3개 섬은?", computed)
    assert "[순위]" not in off and RANK_RULE not in off
    with rank_n(True):
        on = user_prompt("상위 3개 섬은?", computed)
    assert "[순위]" in on and RANK_RULE in on


def test_compose_prompt_on_has_no_rank_rule_for_two_picks():
    """A comparison keeps winner and runner_up only: no [순위] block, even with the switch on."""
    facts = [cell("f1", "가람섬", 800.0, "가장 높음"), cell("f2", "나래섬", 700.0, "두 번째")]
    two = Computed(result=StatResult(facts=facts), main=["f1", "f2"], picked={"winner": "f1", "runner_up": "f2"})
    with rank_n(True):
        on = user_prompt("가람섬과 나래섬 중 인구가 많은 섬은?", two)
    assert "[순위]" not in on and RANK_RULE not in on
    with rank_n(True):
        assert "[순위]" in user_prompt("상위 3개 섬은?", ranking())


# ---------------------------------------------------------------- chart


def bar_chart(facts: int, points: int = 15) -> ChartSpec:
    pts = [ChartPoint(label=f"섬{n:02d}", value=1000.0 - n, display=f"{1000 - n}명",
                      fact_id=f"f{n + 1}" if n < facts else None) for n in range(points)]
    return ChartSpec(kind="bar", title="섬별 인구", unit="명", pattern="extreme",
                     series=[ChartSeries(name="인구", points=pts)], fact_ids=[f"f{n + 1}" for n in range(facts)])


def kept(spec: ChartSpec) -> int:
    return len(spec.series[0].points)


def test_trim_keeps_ten_bars_with_the_switch_off_or_on():
    """decide.trim is not the switch's business: it cuts a long bar chart at MAX_BARS either way (builders._extreme cuts
    a ranking to the places asked instead)."""
    spec, note = trim(bar_chart(3))
    assert kept(spec) == MAX_BARS == 10 and note and "상위 10개" in note
    with rank_n(True):
        spec, note = trim(bar_chart(3))
    assert kept(spec) == 10 and note and "상위 10개" in note


def rank_plan_of(keep: int, report: str) -> PlanV3:
    step = RankStep(id="k", candidates=[f"DT_FAKE|T1|{n}|2024" for n in range(1, 6)], pick="max", keep=keep,
                    report=report)
    return PlanV3(steps=[step], show=["k"], present="extreme")


def test_asked_keep_off_is_none():
    assert asked_keep(rank_plan_of(3, "places")) is None


def test_asked_keep_on_reads_the_keep_of_a_places_ranking():
    with rank_n(True):
        assert asked_keep(rank_plan_of(3, "places")) == 3
        assert asked_keep(rank_plan_of(5, "places")) == 5


@pytest.mark.parametrize("report", ["place", "first"])
def test_asked_keep_on_is_none_for_one_place(report):
    with rank_n(True):
        assert asked_keep(rank_plan_of(3, report)) is None


def test_asked_keep_on_without_a_plan_is_none():
    with rank_n(True):
        assert asked_keep(None) is None


ISLANDS = ("가람섬", "나래섬", "다온섬", "라온섬", "마루섬")


def island_ranking(plan: PlanV3 | None) -> Computed:
    """Five ranked islands; the facts keep the first three (winner, runner_up, place_3)."""
    rows = [{"dims": {"섬별": name}, "period": "2024", "value": 900.0 - 100 * n, "unit": "명"}
            for n, name in enumerate(ISLANDS)]
    facts = [cell(f"f{n}", ISLANDS[n - 1], 900.0 - 100 * (n - 1), NOTES[n - 1]) for n in (1, 2, 3)]
    return Computed(result=StatResult(facts=facts), main=["f1", "f2", "f3"], ranking=rows, pattern="extreme",
                    picked={"winner": "f1", "runner_up": "f2", "place_3": "f3"}, plan=plan)


def drawn(computed: Computed) -> list[str]:
    spec = chart_extreme(computed, {f.id: f for f in computed.result.facts})
    assert spec is not None and spec.kind == "bar"
    return [p.label for p in spec.series[0].points]


def test_ranking_chart_off_draws_every_candidate():
    assert drawn(island_ranking(rank_plan_of(3, "places"))) == list(ISLANDS)


def test_ranking_chart_on_draws_the_places_asked():
    with rank_n(True):
        assert drawn(island_ranking(rank_plan_of(3, "places"))) == list(ISLANDS[:3])


@pytest.mark.parametrize("plan", [rank_plan_of(3, "first"), rank_plan_of(3, "place"), None],
                         ids=["first", "place", "no_plan"])
def test_ranking_chart_on_without_a_places_step_draws_every_candidate(plan):
    with rank_n(True):
        assert drawn(island_ranking(plan)) == list(ISLANDS)


# ---------------------------------------------------------------- the model's plan


def rank_plan(keep: int = 2, report: str = "first") -> PlanV3:
    step = RankStep(id="k", candidates=["DT_FAKE|T1|1|2024", "DT_FAKE|T1|2|2024", "DT_FAKE|T1|3|2024"],
                    pick="max", keep=keep, report=report)
    return PlanV3(steps=[step], show=["k"], present="extreme")


def test_asked_places_off_leaves_the_plan():
    plan = rank_plan()
    assert asked_places("상위 5개 시도는?", plan) == plan
    assert rank_n_hint("상위 5개 시도는?") is None


def test_asked_places_on_keeps_the_asked_number():
    with rank_n(True):
        step = asked_places("상위 5개 시도는?", rank_plan()).steps[0]
    assert step.keep == 5 and step.report == "places"


def test_asked_places_on_leaves_a_single_place_question_plan():
    plan = rank_plan(keep=3, report="place")
    with rank_n(True):
        assert asked_places("상위 5개 시도는?", plan) == plan


@pytest.mark.parametrize("question", ["인구가 가장 많은 섬은?"])
def test_asked_places_on_leaves_a_first_place_question(question):
    plan = rank_plan()
    with rank_n(True):
        assert asked_places(question, plan) == plan
        assert rank_n_hint(question) is None


def test_rank_n_hint_on_names_the_count():
    with rank_n(True):
        hint = rank_n_hint("상위 5개 시도는?")
    assert hint is not None and '"keep": 5' in hint and '"places"' in hint
