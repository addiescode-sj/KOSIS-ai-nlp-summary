"""T3-130 (PlanPolicy.rate_gate): a one-table answer that gives a count for a rate asked is refused.

The tables are made up (가상 데이터), held in memory, and the model is a mock that answers by the prompt it is sent.
What must hold: "off" is the behaviour before (no span, no meta); with "on" a share or a rate asked and answered only
in a count is refused (out_of_scope, no number in the message), with plan_check "off" and "on"; it is not refused when
a main fact is in a rate unit, is a ratio code computed, or is an indicator whose own name is a rate (율 / 률) in a
unit that is not a percent; a question that asks no share (a change rate, a count) is not read at all.
"""

from __future__ import annotations

import json

from kosis_chat.analyze import plan_check, rate_gate, write
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import StatPipeline
from kosis_chat.schemas.resources import PlanPolicy
from test_pick import CERT, TRADE, table

SHARE_Q = "2031년 요리사 비율은?"
RATE_ITEM = (("T1", "가상출산율"),)
PCT_ITEM = (("T1", "가상 구성비"),)


def say(system, user):
    if system in (plan_check.SYSTEM_PROMPT, plan_check.ASKED_PROMPT):
        return json.dumps({"ok": True, "kind": None, "reason": ""}, ensure_ascii=False)
    if system == write.SYSTEM_PROMPT:
        return "{}"
    return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)


def ask(question, items=None, units=None, **policy):
    kw = {} if items is None else {"items": items, "units": units}
    bot = StatPipeline(table(TRADE, CERT, **kw), client=MockClient(say), org_id="101",
                       policy=PlanPolicy(fallback="refuse", **policy))
    return bot.ask(question)


def gate_spans(answer):
    return [s for s in answer.decision_metadata.get("spans", []) if s["name"] == "rate_gate"]


def fact(unit, labels=(), value=1.0, derivation=None, measure_kind=None):
    return {"value": value, "unit": unit, "labels": list(labels), "derivation": derivation, "measure_kind": measure_kind}


# ---------------------------------------------------------------- the switch


def test_off_by_default_and_recorded():
    assert PlanPolicy().rate_gate == "off"
    assert PlanPolicy(rate_gate="on").record()["rate_gate"] == "on"


def test_off_keeps_the_count_answer_unchanged():
    before, off = ask(SHARE_Q), ask(SHARE_Q, rate_gate="off")
    for answer in (before, off):
        assert answer.stat_answer.outcome == "answered" and not gate_spans(answer)
        assert "rate_gate" not in answer.decision_metadata
    assert off.stat_answer.text == before.stat_answer.text
    assert [f.model_dump() for f in off.stat_answer.result.facts] == [f.model_dump() for f in before.stat_answer.result.facts]


# ---------------------------------------------------------------- fires: a share asked, a count answered


def test_a_share_answered_by_a_count_is_refused():
    answer = ask(SHARE_Q, rate_gate="on")
    stat = answer.stat_answer
    assert stat.outcome == "refused" and stat.refusal.reason == "out_of_scope"
    assert stat.refusal.message == rate_gate.MESSAGE and not any(ch.isdigit() for ch in stat.refusal.message)
    assert answer.decision_metadata["rate_gate"] == "refused"
    assert answer.decision_metadata["route"].endswith("+rate_refused")
    [span] = gate_spans(answer)
    assert span["attributes"]["rate_gate"] == "refused" and span["attributes"]["rate_gate.units"] == "명"


def test_refused_after_plan_check_too():
    answer = ask(SHARE_Q, rate_gate="on", plan_check="on")
    assert answer.stat_answer.outcome == "refused" and answer.decision_metadata["rate_gate"] == "refused"


def test_a_percent_asked_of_a_count_is_refused():
    answer = ask("2031년 요리사 몇 %야?", rate_gate="on")
    assert answer.stat_answer.outcome == "refused"


# ---------------------------------------------------------------- does not fire


def test_a_rate_named_indicator_not_in_percent_passes():
    for unit in ("명", "가임여자1명당"):
        answer = ask("2031년 요리사 가상출산율 비율은?", items=RATE_ITEM, units={"T1": unit}, rate_gate="on")
        assert answer.stat_answer.outcome == "answered" and answer.decision_metadata["rate_gate"] == "passed"


def test_a_percent_unit_passes():
    answer = ask(SHARE_Q, items=PCT_ITEM, units={"T1": "%"}, rate_gate="on")
    assert answer.stat_answer.outcome == "answered" and answer.decision_metadata["rate_gate"] == "passed"


def test_a_ratio_of_two_values_passes():
    answer = ask("2031년 재봉공 대비 요리사 비율은?", rate_gate="on")
    assert answer.stat_answer.outcome == "answered" and answer.decision_metadata["rate_gate"] == "passed"
    assert any(f.unit == "배" and f.derivation for f in answer.stat_answer.result.facts)


def test_a_ranking_by_a_percent_passes():
    answer = ask("2031년 비율이 가장 높은 직종은?", items=PCT_ITEM, units={"T1": "%"}, rate_gate="on")
    assert answer.stat_answer.outcome == "answered" and answer.decision_metadata["rate_gate"] == "passed"


def test_a_change_rate_and_a_count_are_not_read():
    for question in ("2030년 대비 2031년 요리사 증가율은?", "2031년 요리사는 몇 명이야?"):
        answer = ask(question, rate_gate="on")
        assert answer.stat_answer.outcome == "answered" and not gate_spans(answer)
        assert "rate_gate" not in answer.decision_metadata


# ---------------------------------------------------------------- the pure rule (the graph's and the replay's)


def test_verdict_fires_only_on_counts():
    assert rate_gate.verdict(["비율"], [fact("천명", ["가상인구(천명): 계(15~64세)"])]) == "refused"
    assert rate_gate.verdict(["비율"], [fact("명", ["가상인구"]), fact("명", ["가상인구"])]) == "refused"
    assert rate_gate.verdict([], [fact("명")]) is None
    assert rate_gate.verdict(["비율"], [fact("명", value=None)]) is None


def test_verdict_passes_rates_ratios_and_rate_names():
    assert rate_gate.verdict(["비율"], [fact("%")]) == "passed"
    assert rate_gate.verdict(["비율"], [fact("천명당 건", ["가상이혼율"])]) == "passed"
    assert rate_gate.verdict(["비율"], [fact("명", ["가상출생률"])]) == "passed"
    assert rate_gate.verdict(["비율"], [fact("명", ["가상출산율"])]) == "passed"
    assert rate_gate.verdict(["비율"], [fact("배", derivation="f1 / f2")]) == "passed"
    assert rate_gate.verdict(["비율"], [fact("명"), fact(None, derivation="f2 / f1 * 100")]) == "passed"
    assert rate_gate.verdict(["비율"], [fact("명"), fact("%", derivation="(f2 / f1 - 1) * 100")]) == "passed"
    assert rate_gate.verdict(["비율"], [fact("명", measure_kind="ratio")]) == "passed"
    assert rate_gate.verdict(["비율"], [fact(None)]) == "passed"  # a unit not read refuses nothing


def test_a_rate_word_inside_a_scenario_bracket_is_not_the_facts_name():
    """A scenario's assumptions in brackets ("(가정: 출산율-중위)") do not make a count a rate."""
    labels = ["가상추계(가정: 가상출산율-중위 / 이동-중위)", "가상인구(천명): 계"]
    assert rate_gate.verdict(["비율"], [fact("천명", labels)]) == "refused"


def test_an_average_is_not_a_ratio():
    assert rate_gate.verdict(["비율"], [fact("명", derivation="(f1 + f2) / 2")]) == "refused"


def test_cue_words_skip_bounds_and_programs():
    assert rate_gate.cue_words("가상 직종 비율은?") == ["비율"]
    assert rate_gate.cue_words("가상 직종 몇 프로야?") == ["몇프로"]
    assert rate_gate.cue_words("10% 이상인 직종 수는?") == []
    assert rate_gate.cue_words("가상 직종 몇 프로그램이야?") == []
    assert rate_gate.cue_words("가상 직종 증가율은?") == []


# ---------------------------------------------------------------- review fixes: pass when in doubt


def test_a_rate_said_away_is_not_asked():
    for question in ("가상 직종 비율 말고 인원수로", "가상 직종 비중이 아니라 값", "가상 직종 비율 대신 값", "비율 아닌 값"):
        assert rate_gate.cue_words(question) == [], question
    answer = ask("2031년 요리사 비율 말고 값은?", rate_gate="on")
    assert answer.stat_answer.outcome == "answered" and not gate_spans(answer)


def test_a_count_asked_as_well_passes():
    assert rate_gate.verdict(["비중"], [fact("명")], question="가상 취업자 수와 비중 둘 다") == "passed"
    assert rate_gate.verdict(["비율"], [fact("명")], question="가상 직종 몇 명이고 비율은?") == "passed"
    answer = ask("2031년 요리사 수와 비율 둘 다 알려줘", rate_gate="on")
    assert answer.stat_answer.outcome == "answered" and answer.decision_metadata["rate_gate"] == "passed"


def _sexes(axes=None, periods=("2031", "2031")):
    return [{"id": f"f{i}", "value": 1.0 + i, "unit": "명", "labels": ["가상인구", sex], "axes": axes, "period": p}
            for i, (sex, p) in enumerate(zip(("가상남", "가상녀"), periods), 1)]


def test_counts_split_by_one_category_pass():
    """'남녀 비율' answered by the two counts: the reader sees the ratio."""
    assert rate_gate.verdict(["비율"], _sexes()) == "passed"
    assert rate_gate.verdict(["비율"], _sexes(axes=["항목", "가상성별"]), defaulted={"가상시나리오"}) == "passed"


def test_a_split_by_a_default_or_by_period_is_no_ratio():
    assert rate_gate.verdict(["비율"], _sexes(axes=["항목", "가상시나리오"]), defaulted={"가상시나리오"}) == "refused"
    assert rate_gate.verdict(["비율"], _sexes(), defaulted={"가상시나리오"}) == "refused"  # no axes: cannot tell
    assert rate_gate.verdict(["비율"], _sexes(periods=("2030", "2031"))) == "refused"


def test_a_fact_derived_from_a_rate_passes():
    f1 = {"id": "f1", "value": 0.7, "unit": "명", "labels": ["가상출산율", "가상지역"], "period": "2030"}
    f2 = {"id": "f2", "value": 0.8, "unit": "명", "labels": ["가상출산율", "가상지역"], "period": "2031"}
    for formula in ("f2 - f1", "f1 + f2", "(f1 + f2) / 2"):
        f3 = {"id": "f3", "value": 0.1, "unit": "명", "labels": [], "derivation": formula}
        assert rate_gate.verdict(["비율"], [f3], context=[f1, f2, f3]) == "passed", formula
    count = {"id": "f1", "value": 5.0, "unit": "명", "labels": ["가상인구"]}
    f3 = {"id": "f3", "value": 1.0, "unit": "명", "labels": [], "derivation": "f1 - f1"}
    assert rate_gate.verdict(["비율"], [f3], context=[count, f3]) == "refused"


def test_wider_rate_units_and_names_pass():
    for unit in ("백분율", "천분율", "천분비", "가상율", "가상률"):
        assert rate_gate.verdict(["비율"], [fact(unit)]) == "passed", unit
    for unit in ("-", ".", " "):
        assert rate_gate.verdict(["비율"], [fact(unit)]) == "passed", unit
    for name in ("가상성비", "가상부양비", "가상지수", "가상밀도", "1인당 가상소득", "천명당 가상건수"):
        assert rate_gate.verdict(["비율"], [fact("명", [name])]) == "passed", name
    for kind in ("ratio", "index", "average"):
        assert rate_gate.verdict(["비율"], [fact("명", measure_kind=kind)]) == "passed", kind
    assert rate_gate.verdict(["비율"], [fact("명", measure_kind="count_stock")]) == "refused"


def test_parts_of_chain_and_per_table_are_not_gated():
    from kosis_chat.pipeline import _part_policy

    assert _part_policy(PlanPolicy(rate_gate="on")).rate_gate == "off"
