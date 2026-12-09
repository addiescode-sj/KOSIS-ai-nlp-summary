"""T3-129 (PlanPolicy.ratio_dir): "A 대비 B 비율" of two counts is B as a percent of A, and a table rewrite that loses the
reference the question's own plan read is not used.

The tables are made up (가상 데이터), held in memory, and the model is a mock. What must hold: "off" is the behaviour before
it; only 대비 + 비율 of two counts with a reference becomes a level (B / A * 100, %); a multiple, a difference, a change, two
cells in % or a measure that is no count are read as before; a rewrite whose plan reads another reference, or none, leaves
the question's own route.
"""

from __future__ import annotations

import json
import re
from itertools import product

import pytest

from kosis_chat.analyze import table_rewrite
from kosis_chat.analyze.node import step_plan_rules
from kosis_chat.analyze.schemas import PlanRulesIn
from kosis_chat.compute.node import step_compute
from kosis_chat.compute.schemas import ComputeIn
from kosis_chat.judge.node import step_judge
from kosis_chat.judge.schemas import JudgeIn
from kosis_chat.llm.model import MockClient
from kosis_chat.prepare.schemas import Cell, TableInput, TableMeta
from kosis_chat.schemas.resources import PlanPolicy, load_resources

REGION = ("시도별", (("00", "전국"), ("01", "서울특별시"), ("02", "부산광역시")))
SEX = ("성별", (("0", "계"), ("1", "남자"), ("2", "여자")))
SCALE = {"00": 10.0, "01": 2.0, "02": 1.0, "0": 1.0, "1": 0.5, "2": 0.4}  # a code's share of an item's base value

VITAL = (("A1", "출생아수(명)", 300.0), ("A2", "사망자수(명)", 400.0))
MOVES = (("B1", "전입자수(명)", 250.0), ("B2", "전출자수(명)", 200.0))
PEOPLE = (("P1", "인구(명)", 1000.0),)
RATES = (("R1", "남자 고용률(%)", 70.0), ("R2", "여자 고용률(%)", 56.0))
CRUDE = (("C1", "조출생률(천명당)", 5.0), ("C2", "조사망률(천명당)", 7.0))
TRADE = (("T1", "수출액(백만달러)", 600.0), ("T2", "수입액(백만달러)", 480.0))
HOMES = (("H1", "가구수(가구)", 400.0), ("H2", "인구(명)", 1000.0))


def table(items, *axes):
    """A table in memory: one cell per item, code of every category and year; a value is the item's base times the
    SCALE of each code (2030: nine tenths of it), so that every ratio below is known."""
    cells = []
    for year, (item, name, base), *row in product(("2030", "2031"), items, *(codes for _, codes in axes)):
        value = base * (1.0 if year == "2031" else 0.9)
        for code, _ in row:
            value *= SCALE[code]
        dims = {n: label for (n, _), (_, label) in zip(axes, row)}
        unit = re.search(r"\(([^)]*)\)$", name).group(1)
        cells.append(Cell(name, dims, year, str(value), unit, "|".join((item, *(c for c, _ in row), year)),
                          {n: code for (n, _), (code, _) in zip(axes, row)}, item, "ok", value, value, "ok", "item_name"))
    meta = TableMeta("FAKE129", "가상 인구 동향표", "가상 조사", "가상 기관", "Y", "https://example.invalid/t", "2031-01-01",
                     "parquet", "0")
    return TableInput(meta, tuple(cells))


def planned(question, items, *axes, on=True):
    """(the built blocks or None, the resources, the judge's defaults) of the rules' plan."""
    res = load_resources(table(items, *axes))
    default = step_judge(JudgeIn(question=question), res).verdict.default_applied
    out = step_plan_rules(PlanRulesIn(question=question, default_applied=default, ratio_dir=on), res)
    return out, res, default


def formulas(question, items, *axes, on=True):
    built = planned(question, items, *axes, on=on)[0].built
    assert built is not None
    return [s.fn for s in built.plan.steps if s.op == "combine"]


def answer_of(question, items, *axes, on=True):
    """(value, unit) of the last computed fact the answer cites."""
    out, res, default = planned(question, items, *axes, on=on)
    done = step_compute(ComputeIn(plan=out.rule, built=out.built, default_applied=default), res)
    facts = {f.id: f for f in done.computed.result.facts}
    last = facts[done.computed.main[-1]]
    return last.value, last.unit


# ---------------------------------------------------------------- level: B as a percent of A


@pytest.mark.parametrize("question, items, axes, value", [
    ("2031년 사망자 수 대비 출생아 수 비율은?", VITAL, (REGION,), 75.0),  # 3000 / 4000
    ("2031년 출생아 수 대비 사망자 수 비율은?", VITAL, (REGION,), 133.33),
    ("2031년 전출자 수 대비 전입자 수의 비율은 얼마야?", MOVES, (REGION,), 125.0),
    ("2031년 남자 대비 여자 인구 비율은?", PEOPLE, (REGION, SEX), 80.0),  # 0.4 / 0.5
    ("2031년 서울 대비 부산 인구 비율은?", PEOPLE, (REGION,), 50.0),  # a place as the reference: a percent too
    ("2031년 부산 대비 서울 인구 비율은?", PEOPLE, (REGION,), 200.0),
])
def test_a_ratio_against_a_reference_of_counts_is_a_percent(question, items, axes, value):
    assert formulas(question, items, *axes) == ["index"]
    got, unit = answer_of(question, items, *axes)
    assert unit == "%" and got == pytest.approx(value, abs=0.01)


@pytest.mark.parametrize("question, items, axes", [
    ("2031년 사망자 수 대비 출생아 수 비율은?", VITAL, (REGION,)),
    ("2031년 남자 대비 여자 인구 비율은?", PEOPLE, (REGION, SEX)),
    ("2031년 서울 대비 부산 인구 비율은?", PEOPLE, (REGION,)),
])
def test_off_is_the_multiple_of_before(question, items, axes):
    assert formulas(question, items, *axes, on=False) == ["ratio"]
    assert answer_of(question, items, *axes, on=False)[1] == "배"


def test_a_percent_asked_in_words_is_the_level_of_before_either_way():
    question = "2031년 서울 대비 부산 인구 비율은 몇 %야?"  # loop 8 (asks_level) already
    assert formulas(question, PEOPLE, REGION) == formulas(question, PEOPLE, REGION, on=False) == ["index"]


# ---------------------------------------------------------------- read as before


@pytest.mark.parametrize("question, items, axes", [
    ("서울 2030년 대비 2031년 인구 증가율은?", PEOPLE, (REGION,)),  # a change between periods
    ("2031년 출생아 수는 사망자 수의 몇 배야?", VITAL, (REGION,)),  # a multiple by its own word
    ("2031년 사망자 수 대비 출생아 수 배수는?", VITAL, (REGION,)),
    ("2031년 사망자 수 대비 출생아 수가 얼마나 더 적어?", VITAL, (REGION,)),  # more / less
    ("2031년 사망자 수와 출생아 수의 비율은?", VITAL, (REGION,)),  # no 대비: no reference read
    ("2031년 남자 고용률 대비 여자 고용률 비율은?", RATES, (REGION,)),  # both cells in %
    ("2031년 조사망률 대비 조출생률 비율은?", CRUDE, (REGION,)),  # rates by name, no count
    ("2031년 수출액 대비 수입액 비율은?", TRADE, (REGION,)),  # an amount, no count kind
    ("2031년 가구수 대비 인구 비율은?", HOMES, (REGION,)),  # two counts of two units (가구, 명)
])
def test_other_questions_are_read_as_before(question, items, axes):
    assert formulas(question, items, *axes) == formulas(question, items, *axes, on=False)


# ---------------------------------------------------------------- the rewrite keeps the reference


QUESTION = "2031년 사망자 수 대비 출생아 수 비율은?"
QUOTED = "2031년 '사망자수(명)'과 '출생아수(명)'의 비율"  # the direction word dropped
QUOTED_AGAINST = "2031년 '사망자수(명)' 대비 '출생아수(명)' 비율"  # kept, but quoted with its unit


def test_a_rewrite_that_reads_no_reference_has_lost_it():
    before = planned(QUESTION, VITAL, REGION)[0].built
    assert table_rewrite.reference_cell(before) is not None
    for sentence in (QUOTED, QUOTED_AGAINST):
        after = planned(sentence, VITAL, REGION)[0].built
        assert after is not None and table_rewrite.reference_lost(before, after)
    assert not table_rewrite.reference_lost(before, planned(QUESTION, VITAL, REGION)[0].built)


def test_another_reference_is_lost_and_no_reference_asked_is_nothing_lost():
    before = planned(QUESTION, VITAL, REGION)[0].built
    other = planned("2031년 출생아 수 대비 사망자 수 비율은?", VITAL, REGION)[0].built
    assert table_rewrite.reference_lost(before, other)
    plain = planned("2031년 사망자 수와 출생아 수의 비율은?", VITAL, REGION)[0].built
    assert table_rewrite.reference_cell(plain) is None
    assert not table_rewrite.reference_lost(plain, planned(QUOTED, VITAL, REGION)[0].built)
    assert not table_rewrite.reference_lost(None, before)


def test_a_level_rewritten_as_a_multiple_is_lost_with_the_same_reference():
    before = planned(QUESTION, VITAL, REGION)[0].built
    multiple = planned("2031년 출생아 수는 사망자 수의 몇 배야?", VITAL, REGION)[0].built
    assert table_rewrite.reference_cell(multiple) == table_rewrite.reference_cell(before)
    assert table_rewrite.reference_lost(before, multiple)
    off = planned(QUESTION, VITAL, REGION, on=False)[0].built  # a multiple asked as before: nothing to keep
    assert not table_rewrite.reference_lost(off, multiple)


def asked(reply, ratio_dir, question=QUESTION):
    """The answer of a question on the one-table graph with every question rewritten (table_rewrite "always")."""
    from kosis_chat.pipeline import StatPipeline

    def say(system, user):
        if system == table_rewrite.SYSTEM_PROMPT:
            return json.dumps({"question": reply}, ensure_ascii=False)
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    policy = PlanPolicy(fallback="refuse", table_rewrite="always", ratio_dir=ratio_dir)
    return StatPipeline(table(VITAL, REGION), client=MockClient(say), org_id="101", policy=policy).ask(question)


@pytest.mark.parametrize("reply", [QUOTED, QUOTED_AGAINST])
def test_level_keeps_the_question_when_the_rewrite_loses_the_reference(reply):
    answer = asked(reply, "level")
    meta = answer.decision_metadata["rewrite"]["on"]
    assert meta["used"] is False and "reference" in meta["lost"]
    facts = answer.stat_answer.result.facts
    assert facts[-1].unit == "%" and facts[-1].value == pytest.approx(75.0, abs=0.01)


def test_off_uses_the_rewrite_as_before():
    answer = asked(QUOTED, "off")
    assert answer.decision_metadata["rewrite"]["on"]["used"] is True
    assert answer.stat_answer.result.facts[-1].unit == "배"


# a category with no total the question leaves open: the rules do not place the question as asked; the rewrite names one
# of its values and both targets, and reads no reference (the larger over the smaller)
KIND = ("구분별", (("1", "가형"), ("2", "나형")))
SETTLED = "2031년 '가형'의 '사망자수(명)'과 '출생아수(명)'의 비율"


def asked_open(question, ratio_dir):
    from kosis_chat.pipeline import StatPipeline

    def say(system, user):
        if system == table_rewrite.SYSTEM_PROMPT:
            return json.dumps({"question": SETTLED}, ensure_ascii=False)
        return json.dumps({"answer": "값은 {f1}입니다."}, ensure_ascii=False)

    policy = PlanPolicy(fallback="refuse", table_rewrite="always", ratio_dir=ratio_dir)
    return StatPipeline(table(VITAL, REGION, KIND), client=MockClient(say), org_id="101", policy=policy).ask(question)


def test_a_rewrite_reading_no_reference_the_unplaced_question_names_is_lost():
    out = planned(QUESTION, VITAL, REGION, KIND)[0]
    assert out.route == "unresolved" and out.built is None
    assert planned(SETTLED, VITAL, REGION, KIND)[0].built.reference is None
    meta = asked_open(QUESTION, "level").decision_metadata["rewrite"]["on"]
    assert meta["used"] is False and meta["lost"] == ["reference"]
    before = asked_open(QUESTION, "off")
    assert before.decision_metadata["rewrite"]["on"]["used"] is True
    assert before.stat_answer.result.facts[-1].unit == "배"  # the larger over the smaller, as before


def test_a_rewrite_of_an_unplaced_question_naming_no_reference_is_used():
    question = "2031년 사망자 수와 출생아 수의 비율은?"
    assert planned(question, VITAL, REGION, KIND)[0].route == "unresolved"
    assert asked_open(question, "level").decision_metadata["rewrite"]["on"]["used"] is True


def test_the_switch_is_off_by_default_and_recorded():
    assert PlanPolicy().ratio_dir == "off" and PlanPolicy(ratio_dir="level").record()["ratio_dir"] == "level"
