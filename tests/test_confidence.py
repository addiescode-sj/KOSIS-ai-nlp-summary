"""T1-34 P1 (analyze/confidence.py): the signals code reads to grade a rules' plan, and where the grade is recorded.

A plan the rules fill with a total or the latest period looks complete; the signals say when the question said
something the plan did not use. The tables are made up (가상 데이터). The plans are written by hand where a test is
about one signal (so it does not depend on what the rules happen to read), and come from calculate() where the test
is about the record.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from conftest import write_table
from kosis_chat.adapters.parquet import load_table
from kosis_chat.analyze.confidence import axis_kinds, grade_plan
from kosis_chat.analyze.node import step_confidence
from kosis_chat.analyze.schemas import ConfidenceIn, Plan
from kosis_chat.calc import calculate
from kosis_chat.schemas.resources import load_resources

from kosis_ai.schemas import Caveat, Fact, FactPart, Source, StatAnswer, StatResult  # isort: skip

YEARS = ("2020", "2021", "2022")
REGIONS = (("00", "전국"), ("11", "서울특별시"), ("26", "부산광역시"), ("41", "경기도"))
SEXES = (("0", "계"), ("1", "남자"), ("2", "여자"))


def people():
    out = []
    for y, year in enumerate(YEARS):
        for r, (rc, rl) in enumerate(REGIONS):
            for s, (sc, sl) in enumerate(SEXES):
                v = 1000 * (r + 1) + 100 * s + 7 * y
                out.append({"period": year, "item_id": "T1", "item_name": "인구수", "unit": "명",
                            "dim1_name": "시도별", "dim1_code": rc, "dim1_label": rl,
                            "dim2_name": "성별", "dim2_code": sc, "dim2_label": sl, "value_raw": str(v), "value": v})
    return out


def households():
    out = []
    for y, year in enumerate(YEARS):
        for r, (rc, rl) in enumerate(REGIONS):
            v = 500 * (r + 1) + 3 * y
            out.append({"period": year, "item_id": "T1", "item_name": "가구수", "unit": "가구", "dim1_name": "시도별",
                        "dim1_code": rc, "dim1_label": rl, "value_raw": str(v), "value": v})
    return out


def catalog(title):
    return {"survey_name": "가상 인구총조사", "organization": "가상 기관", "table_name": title, "period": "년",
            "url": "https://example.invalid/t"}


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    folder = tmp_path_factory.mktemp("confidence") / "data"
    specs = {"FAKE34_PEOPLE": (people(), catalog("가상 시도별 성별 인구")),
             "FAKE34_HOUSE": (households(), catalog("가상 시도별 가구"))}
    return {t: load_resources(load_table(write_table(folder, t, rows, cat))) for t, (rows, cat) in specs.items()}


def plan(question, codes=None, periods=("2021",), **kw):
    return Plan(question, "value", dict(codes or {}), list(periods), **kw)


def grade(res, question, tbl="FAKE34_PEOPLE", **kw):
    return grade_plan(question, res[tbl].index, plan(question, **kw))


def kinds(confidence):
    return [s.kind for s in confidence.signals]


# ---------------------------------------------------------------- the kinds of category


def test_the_kinds_of_category_come_from_names_and_labels(res):
    found = axis_kinds(res["FAKE34_PEOPLE"].index)
    assert found["region"] == ["시도별"] and found["sex"] == ["성별"] and found["age"] == []
    assert axis_kinds(res["FAKE34_HOUSE"].index)["sex"] == []


# ---------------------------------------------------------------- confirmed


def test_a_question_whose_every_condition_is_a_label_is_confirmed(res):
    got = grade(res, "2021년 서울 남자 인구는 몇 명이야?", codes={"시도별": ["11"], "성별": ["1"]})
    assert got.grade == "confirmed" and got.signals == ()


# ---------------------------------------------------------------- S1


def test_a_region_group_no_label_matches_on_a_defaulted_category_is_suspect(res):
    got = grade(res, "2021년 수도권 인구는 몇 명이야?")
    (signal,) = [s for s in got.signals if s.code == "S1"]
    assert got.grade == "suspect"
    assert (signal.kind, signal.axis, signal.words) == ("region_defaulted", "시도별", ("수도권",))


def test_a_region_word_beside_a_named_region_is_unmatched(res):
    got = grade(res, "2021년 서울과 수도권 인구 비교해줘", codes={"시도별": ["11"]})
    assert "region_unmatched" in kinds(got)


def test_a_sex_the_table_does_not_tell_apart_is_absent(res):
    got = grade(res, "2021년 서울 여성 가구는 몇 가구야?", tbl="FAKE34_HOUSE", codes={"시도별": ["11"]})
    (signal,) = [s for s in got.signals if s.code == "S1"]
    assert (signal.kind, signal.axis, signal.words) == ("sex_absent", None, ("여성",))


def test_an_age_word_on_a_table_without_ages_is_absent(res):
    got = grade(res, "2021년 서울 20대 인구는?", codes={"시도별": ["11"]})
    assert "age_absent" in kinds(got)


# ---------------------------------------------------------------- S2


def test_a_describing_clause_nothing_accounts_for_is_a_condition(res):
    got = grade(res, "2021년 아파트에 사는 서울 인구는 몇 명이야?", codes={"시도별": ["11"]})
    (signal,) = [s for s in got.signals if s.kind == "condition"]
    assert "아파트" in signal.words and got.grade == "suspect"


def test_a_word_that_leaves_a_part_out_needs_the_plan_of_the_rest(res):
    question = "2021년 서울을 제외한 인구는 몇 명이야?"
    assert "exclude_unused" in kinds(grade(res, question, codes={"시도별": ["11"]}))
    assert "exclude_unused" not in kinds(grade(res, question, codes={"시도별": ["11"]}, pattern="excl"))


def test_a_bound_no_rule_turned_into_codes_is_unused(res):
    got = grade(res, "2021년 서울에서 3명 이상인 가구는 몇 가구야?", tbl="FAKE34_HOUSE", codes={"시도별": ["11"]})
    assert "bound_unused" in kinds(got)


# ---------------------------------------------------------------- S3


@pytest.mark.parametrize("question, kind", [
    ("작년 서울 인구는 몇 명이야?", "relative_year"),
    ("올해 서울 인구는 몇 명이야?", "relative_year"),
    ("10년 전 서울 인구는 몇 명이야?", "years_before"),
    ("21년 서울 인구는 몇 명이야?", "two_digit_year"),
])
def test_a_period_read_without_a_base_is_suspect(res, question, kind):
    got = grade(res, question, codes={"시도별": ["11"]}, periods=("2022",))
    assert kinds(got) == [kind] and got.grade == "suspect"


@pytest.mark.parametrize("question", [
    "2021년 서울 인구는 몇 명이야?",
    "최근 10년 서울 인구 추이 알려줘",
    "서울 인구는 5년간 어떻게 변했어?",
    "2022년 서울 인구는 작년 대비 얼마나 늘었어?",
])
def test_a_named_year_a_length_of_time_and_a_comparison_with_last_year_are_not_period_signals(res, question):
    got = grade(res, question, codes={"시도별": ["11"]})
    assert not [s for s in got.signals if s.code == "S3"]


def test_an_asked_year_the_table_lacks_fails(res):
    got = grade(res, "1990년 서울 인구는 몇 명이야?", codes={"시도별": ["11"]}, periods=(), missing_years=["1990"])
    assert got.grade == "failed" and kinds(got) == ["missing_period"]


# ---------------------------------------------------------------- the step and the record


def test_the_step_routes_on_the_grade(res):
    question = "2021년 수도권 인구는 몇 명이야?"
    out = step_confidence(ConfidenceIn(question=question, plan=plan(question)), res["FAKE34_PEOPLE"])
    assert out.route == out.confidence.grade == "suspect"


def test_calculate_records_the_grade_and_changes_no_answer(res):
    sure = calculate("2021년 서울 남자 인구는 몇 명이야?", [res["FAKE34_PEOPLE"]])
    assert sure.status == "ok" and sure.confidence.grade == "confirmed"
    assert sure.record()["confidence"] == {"grade": "confirmed", "signals": [], "unexplained": list(sure.confidence.unexplained)}
    doubt = calculate("2021년 수도권 인구는 몇 명이야?", [res["FAKE34_PEOPLE"]])
    if doubt.status == "ok":  # the rules answer with the total of every region: the number is kept, the grade says so
        assert doubt.confidence.grade == "suspect" and doubt.answer
        assert doubt.record()["confidence"]["signals"][0]["kind"] == "region_defaulted"
    else:
        assert doubt.confidence is None


# ---------------------------------------------------------------- the answer contract: periods listed in a caveat


def test_a_caveat_may_list_periods_that_share_one_unit_word():
    fact = Fact(id="f1", value=10, unit="명", period="2023", source_ref="T|1|2023")
    source = Source(org_id="101", tbl_id="T", survey_nm="가상 조사", tbl_nm="가상 표")

    def answer(text):
        return StatAnswer(outcome="answered", result=StatResult(facts=[fact]), parts=[FactPart(fact_id="f1")],
                          source=source, numbers_origin="code", caveats=[Caveat(kind="missing_years", text=text)])

    assert answer("1993·2003년은 표에 없습니다.").caveats and answer("2016~2019년은 표에 없습니다.").caveats
    with pytest.raises(ValidationError, match="caveat text names numbers"):
        answer("고위 추계는 1,200명입니다.")
