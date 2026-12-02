"""T3-79: the same question said in other words, with PlanPolicy.group_sum on: the rules either build the right numbers
or leave the question unresolved (the model's route); they never build other numbers.

The table is made up (가상 데이터); the right numbers are added here from its cells. Two sums compared are left to the
model (the rules' own comparison was taken back on 2026-12-01). HELD say something more the rules cannot read, by
cause: never built.
"""

from __future__ import annotations

import pytest

from conftest import write_table
from kosis_chat.adapters.parquet import load_table
from kosis_chat.analyze.node import step_plan_rules
from kosis_chat.analyze.rules import UNSAID
from kosis_chat.analyze.schemas import PlanRulesIn
from kosis_chat.compute.node import step_compute
from kosis_chat.compute.schemas import ComputeIn
from kosis_chat.judge.node import step_judge
from kosis_chat.judge.schemas import JudgeIn
from kosis_chat.schemas.resources import load_resources

YEARS = ("2021", "2022")
REGIONS = (("00", "전국"), ("11", "서울특별시"), ("26", "부산광역시"), ("41", "경기도"))
AGES = (("000", "계"), *((f"{a:03d}", f"{a}세") for a in range(20, 50)))
ITEMS = (("T1", "남편"), ("T2", "아내"))
TBL = "FAKE_PARA_COUPLE"


def cell(year, region, age, item) -> int:
    return (1 + YEARS.index(year)) * 1009 + [r for r, _ in REGIONS].index(region) * 331 + int(age) * 7 + (
        item == "T2") * (int(age) % 11 + 50)


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    rows = [{"period": y, "item_id": i, "item_name": il, "unit": "건", "dim1_name": "시도별", "dim1_code": r,
             "dim1_label": rl, "dim2_name": "연령별", "dim2_code": a, "dim2_label": al, "value_raw": str(cell(y, r, a, i)),
             "value": cell(y, r, a, i)} for y in YEARS for r, rl in REGIONS for a, al in AGES for i, il in ITEMS]
    folder = tmp_path_factory.mktemp("paraphrase") / "data"
    return load_resources(load_table(write_table(folder, TBL, rows, {
        "survey_name": "가상 조사", "organization": "가상 기관", "table_name": "가상 시도별 연령별 혼인", "period": "년",
        "url": "https://example.invalid/t"})), "101")


def added(year, region, ages, item) -> int:
    return sum(cell(year, region, f"{a:03d}", item) for a in ages)


def ruled(res, question, group_sum=True):
    """(the rules' step or None when the judge refuses, the judge's defaults)."""
    judged = step_judge(JudgeIn(question=question), res)
    if judged.route == "final":
        return None, {}
    defaults = judged.verdict.default_applied
    return step_plan_rules(PlanRulesIn(question=question, default_applied=defaults, group_sum=group_sum), res), defaults


def cited(res, plan, built, defaults):
    """The computed main facts, or None when compute refuses."""
    done = step_compute(ComputeIn(plan=plan, built=built, default_applied=defaults), res)
    if done.route == "refused":
        return None
    facts = {f.id: f for f in done.computed.result.facts}
    return [facts[i].value for i in done.computed.main]


def answered(res, question, group_sum=True):
    """The values the rules' plan cites, or None when the rules leave the question to the model (or refuse it)."""
    out, defaults = ruled(res, question, group_sum)
    return None if out is None or out.route == "unresolved" else cited(res, out.rule, out.built, defaults)


THIRTIES, FORTIES = range(30, 40), range(40, 50)
FIRST, LAST = range(30, 35), range(35, 40)

# (question, year, region, ages) of two sums compared
READ = [
    ("2022년 서울 30대 남편과 아내 혼인 차이는?", "2022", "11", THIRTIES),
    ("2022년 서울 30대 남편과 아내 혼인 건수 비교해줘", "2022", "11", THIRTIES),
    ("2022년 서울 삼십대 남편과 아내 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 서른대 남편과 아내 차이는?", "2022", "11", THIRTIES),
    ("2022년 서울 30-39세 남편과 아내 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30~39살 남편과 아내 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30세부터 39세까지 남편과 아내 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 서른 살부터 서른아홉 살까지 남편과 아내 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30세 이상 40세 미만 남편과 아내 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30대만 남편과 아내 비교해줘", "2022", "11", THIRTIES),
    ("2022년 서울 30대는 남편과 아내 중 누가 더 많아?", "2022", "11", THIRTIES),
    ("2022년에 서울에서 30대 남편이 아내보다 몇 건 적어?", "2022", "11", THIRTIES),
    ("2022년 서울 30~34세 남편과 아내 혼인 비교", "2022", "11", FIRST),
    ("2021년 부산 30대 남편과 아내 혼인 차이는?", "2021", "26", THIRTIES),
    ("2022년 경기도 40대 남편과 아내 혼인 비교", "2022", "41", FORTIES),
    ("2022년 서울 사십대 남편과 아내 비교", "2022", "11", FORTIES),
    ("2022년 서울 마흔대 남편과 아내 비교", "2022", "11", FORTIES),
    ("2022년 30대 남편과 아내 혼인 비교", "2022", "00", THIRTIES),
]
# the items said in other words
FILLED = [
    ("2022년 서울 30대 남자와 여자 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30대 남성과 여성 혼인 차이는?", "2022", "11", THIRTIES),
    ("2022년 서울 30대 남녀 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 삼십대 남녀 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 삼십 대 남자와 여자 차이는?", "2022", "11", THIRTIES),
    ("2022년 서울 서른대 남자와 여자 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30~39세 남자와 여자 혼인 차이", "2022", "11", THIRTIES),
    ("2022년 서울 30세부터 39세까지 남자와 여자 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30~39살 남녀 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 서른 살부터 서른아홉 살까지 남자와 여자 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30대 남자가 여자보다 몇 건 많아?", "2022", "11", THIRTIES),
    ("2021년 서울 30대 남녀 혼인 차이는?", "2021", "11", THIRTIES),
    ("2022년 경기도 40대 남자와 여자 혼인 비교", "2022", "41", FORTIES),
    ("2022년 서울 마흔대 남녀 비교", "2022", "11", FORTIES),
    ("2022년 30대 남자와 여자 혼인 비교", "2022", "00", THIRTIES),
]
# the same, which the rules may leave to the model (built: the right numbers; ages None: no numbers at all)
OPEN = [
    ("2022년 서울 30대만 남자와 여자 비교해줘", "2022", "11", THIRTIES),
    ("2022년 서울 30대 남자와 30대 여자 혼인 차이는?", "2022", "11", THIRTIES),
    ("2022년 서울 30대는 남자와 여자 중 누가 더 많아?", "2022", "11", THIRTIES),
    ("2022년 서울 30세 이상 40세 미만 남자와 여자 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30~34세 남자와 여자 혼인 비교", "2022", "11", FIRST),
    ("2022년 서울 30대 신랑과 신부 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30대 초반 남자와 여자 혼인 비교", "2022", "11", FIRST),
    ("2022년 서울 30대 초반 남편과 아내 혼인 비교", "2022", "11", FIRST),
    ("2022년 서울 30대 후반 남녀 비교", "2022", "11", LAST),
    ("2022년 서울 30대 중반 남편과 아내 비교", "2022", "11", None),
    ("2022년 서울 30대 이상 남편과 아내 비교", "2022", "11", range(30, 50)),
    ("2022년 서울 30세 이상 남편과 아내 비교", "2022", "11", range(30, 50)),
    ("2022년 서울 서른 살 이상 남자와 여자 비교", "2022", "11", range(30, 50)),
    ("2022년 서울 20~30대 남자와 여자 비교", "2022", "11", range(20, 40)),
    ("2022년 서울 30·40대 남편과 아내 비교", "2022", "11", range(30, 50)),
    ("2022년 서울 3040세대 남녀 비교", "2022", "11", range(30, 50)),
    ("2022년 서울 삼사십대 남녀 비교", "2022", "11", range(30, 50)),
    ("2022년 서울 30대와 40대 남편과 아내 비교", "2022", "11", None),
    ("2022년 서울 30대부터 40대까지 남편과 아내 비교", "2022", "11", range(30, 50)),
    ("2022년 서울 30~39 남자 여자 혼인 비교", "2022", "11", THIRTIES),
    ("2022년 서울 서른부터 서른아홉까지 남자와 여자 비교", "2022", "11", THIRTIES),
    ("2022년 서울 30대를 제외한 남편과 아내 비교", "2022", "11", [a for a in range(20, 50) if a not in THIRTIES]),
    ("2022년 서울 50대 남편과 아내 비교", "2022", "11", None),  # the table has no such ages
    ("2022년 서울 15~39세 남편과 아내 비교", "2022", "11", None),  # nor all of these
    ("2022년 서울 오십대 남자와 여자 비교", "2022", "11", None),
    ("2022년 서울 30대와 35세 남편과 아내 비교", "2022", "11", None),
]
# more than the rules read: never built as the sums of the thirties
HELD = {
    "negation": ["2022년 서울 30대가 아닌 남편과 아내 혼인 비교", "2022년 서울 30대 말고 남편 혼인 건수",
                 "2022년 서울이 아니라 부산 30대 남편과 아내 비교", "2022년 서울 30대 남편을 제외한 혼인 건수"],
    "period": ["최근 3년 서울 30대 남편과 아내 혼인 비교", "작년 서울 30대 남편과 아내 혼인 비교",
               "22년 서울 30대 남편과 아내 혼인 비교", "서울 30대 남편과 아내 혼인 5년 전과 비교",
               "지난 2년 서울 30대 남편 혼인 건수", "최근 몇 년 서울 30대 남편 혼인 건수", "2022년 3월 서울 30대 남편 혼인 건수"],
    "sum": ["2022년 서울 30대 남편과 아내 혼인 건수 합", "2022년 서울 30대 남편과 아내 혼인 총 몇 건?",
            "2022년 서울 30대 남편과 아내 전체 혼인 건수", "2022년 서울 30대 남편과 아내 합을 알려줘"],
    "rate": ["2022년 서울 30대 남편과 아내 성비", "2022년 서울 30대 남편과 아내 혼인율 비교",
             "2022년 서울 30대 남편 혼인율은?", "2022년 서울 30대 남편과 아내 비율은?"],
    "region": ["2022년 대구 30대 남편과 아내 혼인 비교", "2022년 수도권 30대 남편과 아내 비교",
               "2022년 서울 강남구 30대 남편과 아내 비교", "2022년 서울과 대구 30대 남편 비교"],
    "measure": ["2022년 서울 30대 남편과 아내 이혼 건수 비교", "2022년 서울 30대 초혼 남편과 아내 비교",
                "2022년 서울 30대 외국인 남편과 아내 비교", "2022년 서울 30대 외국인혼인 남편 건수", "2022년 서울 30대 남편 소득은?"],
}


def check_two_sums(values, year, region, ages):
    assert ages is not None, f"numbers for ages the question does not say whole: {values}"
    man, woman = added(year, region, ages, "T1"), added(year, region, ages, "T2")
    assert sorted(values[:2]) == sorted((man, woman)), values
    assert [abs(v) for v in values[2:]] in ([], [abs(man - woman)]), values


@pytest.mark.parametrize("question, year, region, ages", READ + FILLED + OPEN, ids=[q for q, *_ in READ + FILLED + OPEN])
def test_another_wording_is_right_or_left_to_the_model(res, question, year, region, ages):
    values = answered(res, question)
    if values is not None:
        check_two_sums(values, year, region, ages)


@pytest.mark.parametrize("question", [q for qs in HELD.values() for q in qs])
def test_what_the_rules_could_not_read_leaves_the_question_to_the_model(res, question):
    assert answered(res, question) is None


def test_the_words_left_are_named(res):
    for question, word in (("2022년 대구 30대 남편 혼인은 몇 건?", "대구"), ("2022년 서울 30대 초혼 남편은 몇 건?", "초혼")):
        assert ruled(res, question)[0].unresolved == [f"{UNSAID}: {word}"]


ONE = [
    ("2022년 서울 30대 남편은 몇 건이야?", "T1", THIRTIES), ("2022년 서울 삼십대 남편 혼인은 몇 건?", "T1", THIRTIES),
    ("2022년 서울 30~39세 아내는 몇 건?", "T2", THIRTIES), ("2022년 서울 30대 아내 혼인건수 좀 알려줘", "T2", THIRTIES),
    ("2022년 서울 서른한 살 남편은 몇 건?", "T1", [31]), ("2022년 서울 30대 여자는 몇 건?", "T2", THIRTIES),
    ("2022년 서울 31세 남자는 몇 건?", "T1", [31]), ("2022년 서울 30대 초반 남편은 몇 건?", "T1", FIRST),
    ("2022년 서울 30대 이상 아내는 몇 건?", "T2", range(30, 50)), ("2022년 서울 50대 남편은 몇 건?", "T1", None),
]
ONE_READ = 5  # the first ones


@pytest.mark.parametrize("n, question, item, ages", [(n, *row) for n, row in enumerate(ONE)], ids=[q for q, *_ in ONE])
def test_one_spouse_is_the_sum_of_the_ages_said(res, n, question, item, ages):
    values = answered(res, question)
    assert values is not None or n >= ONE_READ
    if values is not None:
        assert ages is not None and values[-1] == added("2022", "11", ages, item), values


@pytest.mark.parametrize("question, age", [
    ("2022년 서울 30대 중 남편 혼인이 가장 많은 나이는?", max), ("2022년 서울 30대 남편 중 혼인이 가장 적은 나이는?", min),
])
def test_a_ranking_of_ages_is_among_the_ages_said(res, question, age):
    out, defaults = ruled(res, question)
    assert out.route == "built" and out.rule.candidates == [f"{a:03d}" for a in THIRTIES]
    assert cited(res, out.rule, out.built, defaults)[0] == cell("2022", "11", f"{age(THIRTIES):03d}", "T1")


@pytest.mark.parametrize("question", [
    "2022년 서울 남편과 아내 비교", "2022년 서울 31세 남편과 아내 비교", "2022년 서울 남편은 몇 건?",
    "2022년 시도별 남편 혼인이 가장 많은 시도는?", "서울 남편 추이", "2021년과 2022년 서울 아내 비교",
])
def test_a_question_without_a_group_of_ages_is_read_as_without_the_switch(res, question):
    assert answered(res, question) == answered(res, question, group_sum=False) is not None
