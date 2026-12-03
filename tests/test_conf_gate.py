"""T3-100 G0 (PlanPolicy.conf_gate): the two doubts of analyze/conf_gate.py on a made-up table (가상 데이터).

A word only the item labels hold (은퇴 of 근무자_은퇴) and a rate asked of one age group read as two ages are doubts
the confidence grade does not raise; each is shown firing and not firing, and with the switch off nothing changes."""

from __future__ import annotations

import pytest

from conftest import write_table
from kosis_chat.adapters.parquet import load_table
from kosis_chat.analyze import conf_gate, confidence, rules
from kosis_chat.graph import adapters
from kosis_chat.schemas.resources import PlanPolicy, load_resources

ITEMS = (("T1", "근무자_계", 10), ("T2", "근무자_현직", 7), ("T3", "근무자_은퇴", 3))
AGES = (("00", "합계", 100), ("10", "20~24세", 10), ("11", "25~29세", 20), ("12", "30~34세", 30), ("13", "35~39세", 40))


def rows():
    out = []
    for item, name, v in ITEMS:
        for code, label, a in AGES:
            out.append({"period": "2024", "item_id": item, "item_name": name, "unit": "명", "dim1_name": "연령별",
                        "dim1_code": code, "dim1_label": label, "value_raw": str(v * a), "value": v * a})
    return out


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    folder = tmp_path_factory.mktemp("gate") / "data"
    return load_resources(load_table(write_table(folder, "GATE_ONE", rows(), {
        "survey_name": "가상 조사", "organization": "가상 기관", "table_name": "연령별 등대 근무자", "period": "년",
        "url": "https://example.invalid/t"})), "101")


def planned(res, question):
    plan = rules.rule_plan(question, res.index)
    return plan, rules.build_plan(plan, res.index, res.table)


def kinds(res, question):
    plan, built = planned(res, question)
    return [s.kind for s in conf_gate.signals(question, res.index, plan, built)]


def test_a_word_only_labels_hold_and_the_plan_does_not_read_is_a_doubt(res):
    question = "2024년 30~34세 은퇴 인원은?"
    plan, built = planned(res, question)
    assert confidence.grade_plan(question, res.index, plan).grade == "confirmed"  # what the grade alone says
    found = conf_gate.value_unused(question, res.index, plan, built)
    assert [(w, holding) for w, _, holding in found] == [("은퇴", ["근무자_은퇴"])]
    hint = conf_gate.hints(question, res.index, plan, built)[0]
    assert "'은퇴'" in hint and "'근무자_은퇴'" in hint


@pytest.mark.parametrize("question", [
    "2024년 30~34세 근무자_은퇴는 몇 명?",  # the label is said whole: the plan reads it
    "2024년 30~34세 근무자는 몇 명?",  # 근무자 is in every item label: it chooses none
    "2024년 30~34세 등대 근무자는?",  # 등대 is a word of the title
    "2024년 30~34세 은퇴가 아닌 근무자는?",  # negated: not a value to choose
])
def test_no_doubt_when_the_word_is_read_common_a_title_word_or_negated(res, question):
    assert conf_gate.VALUE_UNUSED not in kinds(res, question)


def test_a_rate_of_one_age_group_read_as_two_ages_is_a_doubt(res):
    question = "2024년 30대 은퇴 비율은?"
    plan, built = planned(res, question)
    assert len(plan.codes.get("연령별", [])) == 2 and plan.type != "share"
    assert conf_gate.group_rate(question, res.index, plan, built) == ["30대", "비율"]
    assert set(kinds(res, question)) == {conf_gate.VALUE_UNUSED, conf_gate.GROUP_RATE}
    texts = conf_gate.doubts(conf_gate.signals(question, res.index, plan, built))
    assert len(texts) == 2 and not any(ch.isdigit() for t in texts for ch in t)  # a caveat names no number


@pytest.mark.parametrize("question", [
    "2024년 30대 근무자는 몇 명?",  # no rate asked
    "2024년 30대와 20대 은퇴 비율은?",  # two groups: a comparison of two groups is no single group
    "2024년 30~34세 은퇴 비율은?",  # one age: nothing to add up
])
def test_no_group_rate_without_one_group_read_as_several_ages(res, question):
    assert conf_gate.GROUP_RATE not in kinds(res, question)


def test_merged_grade_is_suspect_and_the_off_switch_changes_nothing(res):
    question = "2024년 30대 은퇴 비율은?"
    plan, built = planned(res, question)
    base = confidence.grade_plan(question, res.index, plan)
    off = adapters._gate(question, plan, res, PlanPolicy(), built, base)
    assert off == (base, [], [])
    graded, hints, doubts = adapters._gate(question, plan, res, PlanPolicy(conf_gate="on"), built, base)
    assert graded.grade == "suspect" and len(hints) == 2 and len(doubts) == 2
    assert {s.kind for s in graded.signals} >= {conf_gate.VALUE_UNUSED, conf_gate.GROUP_RATE}


def test_the_rules_route_hands_a_gated_plan_to_the_model_only_with_the_switch(res):
    question = "2024년 30대 은퇴 비율은?"
    plan, built = planned(res, question)
    model = dict(confidence="model_wide")
    off = adapters._graded(question, plan, res, PlanPolicy(**model), 0.0, built)
    on = adapters._graded(question, plan, res, PlanPolicy(**model, conf_gate="on"), 0.0, built)
    assert off.get("step_route") is None
    assert on["step_route"] == "suspect" and any("'은퇴'" in h for h in on["hints"])


def test_the_policy_default_and_record():
    assert PlanPolicy().conf_gate == "off" and PlanPolicy().record()["conf_gate"] == "off"
    assert PlanPolicy(conf_gate="on").record()["conf_gate"] == "on"
