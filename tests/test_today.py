"""T3-82 (PlanPolicy.today): a year said from today ("올해", "작년", "재작년", "내년", "3년 전") is counted from a given date
when the table holds it; without a date, and everywhere the rule does not apply, the question is read as before.

The tables are made up (가상 데이터) and the model is a mock.
"""

from __future__ import annotations

from datetime import date

import pytest

from conftest import write_table
from kosis_chat.adapters.parquet import load_table
from kosis_chat.analyze import confidence, write
from kosis_chat.analyze.node import step_plan_rules
from kosis_chat.analyze.schemas import Plan, PlanRulesIn
from kosis_chat.judge.node import step_judge, step_judge_multi
from kosis_chat.judge.question import asked_periods, parse
from kosis_chat.judge.schemas import JudgeIn
from kosis_chat.llm.model import MockClient
from kosis_chat.pipeline import StatPipeline
from kosis_chat.schemas.resources import MultiResources, PlanPolicy, load_resources

TODAY = date(2026, 12, 1)
REGIONS = (("00", "전국"), ("11", "서울특별시"), ("26", "부산광역시"))
MONTHS = tuple(f"{y}{m:02d}" for y in (2024, 2025, 2026) for m in range(1, 13) if (y, m) < (2026, 11))
SPECS = {
    "FAKE82_YEAR": ("가상 시도별 출생", "출생아수", tuple(map(str, range(2022, 2026)))),
    "FAKE82_MONTH": ("가상 시도별 월별 출생", "출생아수", MONTHS),
    "FAKE82_FUTURE": ("가상 시도별 앞날 인구", "인구", tuple(map(str, range(2020, 2041)))),
    "FAKE82_HOME": ("가상 5년 전 거주지별 이동", "2년 전 취업자", tuple(map(str, range(2018, 2026)))),
}


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    folder = tmp_path_factory.mktemp("today") / "data"
    out = {}
    for tbl, (title, item, periods) in SPECS.items():
        rows = [{"period": p, "prd_se": "M" if len(p) == 6 else "Y", "item_id": "T1", "item_name": item, "unit": "명",
                 "dim1_name": "시도별", "dim1_code": code, "dim1_label": label, "value_raw": str(1000 * (r + 1) + n),
                 "value": 1000 * (r + 1) + n} for n, p in enumerate(periods) for r, (code, label) in enumerate(REGIONS)]
        out[tbl] = load_table(write_table(folder, tbl, rows, {
            "survey_name": "가상 조사", "organization": "가상 기관", "table_name": title, "period": "년",
            "url": "https://example.invalid/t"}))
    return out


@pytest.fixture(scope="module")
def res(tables):
    return {tbl: load_resources(table, "101") for tbl, table in tables.items()}


def ruled(r, question, today=TODAY):
    judged = step_judge(JudgeIn(question=question, today=today), r)
    assert judged.verdict.outcome == "answered", judged.verdict
    return step_plan_rules(PlanRulesIn(question=question, default_applied=judged.verdict.default_applied, today=today), r)


def signals(r, question, plan):
    return [s.kind for s in confidence.grade_plan(question, r.index, plan).signals]


# ---------------------------------------------------------------- read from the date


@pytest.mark.parametrize("tbl, question, periods", [
    ("FAKE82_YEAR", "작년과 재작년 서울 출생아수 비교해줘", ["2025", "2024"]),
    ("FAKE82_YEAR", "작년 서울 출생아수는 재작년보다 얼마나 줄었어?", ["2025", "2024"]),
    ("FAKE82_YEAR", "작년이랑 재작년 서울 출생아수 차이는?", ["2025", "2024"]),
    ("FAKE82_YEAR", "작년 서울 출생아수는?", ["2025"]),
    ("FAKE82_YEAR", "지난 해 서울 출생아수는?", ["2025"]),
    ("FAKE82_YEAR", "3년 전 서울 출생아수는?", ["2023"]),
    ("FAKE82_YEAR", "작년 서울과 부산 출생아수 비교", ["2025"]),
    ("FAKE82_YEAR", "지난해 서울 출생아수 전년 대비 증가율은?", ["2024", "2025"]),
    ("FAKE82_YEAR", "재작년부터 작년까지 서울 출생아수 추이", ["2024", "2025"]),
    ("FAKE82_FUTURE", "올해 서울 인구는?", ["2026"]),
    ("FAKE82_FUTURE", "금년과 내년 서울 인구 비교", ["2026", "2027"]),
    ("FAKE82_MONTH", "작년 3월 서울 출생아수는?", ["202503"]),
    ("FAKE82_MONTH", "작년 3월과 올해 3월 서울 출생아수 비교", ["202503", "202603"]),
    ("FAKE82_MONTH", "올해 3월 서울 출생아수는 작년 동월 대비 어때?", ["202503", "202603"]),
    ("FAKE82_MONTH", "재작년 1분기 서울 출생아수는?", ["202401", "202402", "202403"]),
    ("FAKE82_MONTH", "작년 12월과 올해 1월 서울 출생아수 비교", ["202512", "202601"]),
    ("FAKE82_MONTH", "작년 하반기 서울 출생아수는?", [f"2025{m:02d}" for m in range(7, 13)]),
    ("FAKE82_FUTURE", "작년 대비 올해 서울 인구는?", ["2025", "2026"]),
])
def test_a_year_said_from_today_is_read_from_the_date(res, tbl, question, periods):
    r = res[tbl]
    out = ruled(r, question)
    assert out.route == "built" and out.rule.periods == periods and out.rule.dated
    assert not {"relative_year", "years_before", "two_digit_year"} & set(signals(r, question, out.rule))
    assert "period" not in out.rule.default_applied and out.rule.missing_years == []


def test_the_reference_of_a_ratio_is_the_year_said(res):
    r = res["FAKE82_YEAR"]
    up, down = ruled(r, "작년은 재작년의 몇 배야? 서울 출생아수"), ruled(r, "재작년은 작년의 몇 배야? 서울 출생아수")
    assert up.rule.groups == [["2025"], ["2024"]] and down.rule.groups == [["2024"], ["2025"]]


# ---------------------------------------------------------------- read as before


@pytest.mark.parametrize("tbl, question", [
    ("FAKE82_YEAR", "올해 서울 출생아수는?"),  # 2026 is not in the table
    ("FAKE82_YEAR", "올해와 작년 서울 출생아수 비교"),  # one of the two is not
    ("FAKE82_YEAR", "10년 전 서울 출생아수는?"),
    ("FAKE82_MONTH", "올해 12월 서울 출생아수는?"),  # not yet
    ("FAKE82_YEAR", "작년 대비 서울 출생아수 증감은?"),  # what the latest is compared with
    ("FAKE82_YEAR", "서울 출생아수는 작년보다 늘었어?"),
    ("FAKE82_YEAR", "작년과 비교해서 서울 출생아수는?"),
    ("FAKE82_YEAR", "3년 전 대비 서울 출생아수 변화"),
    ("FAKE82_YEAR", "작년 대비, 2년 전 대비 서울 출생아수는?"),  # every one of them is what something is compared with
    ("FAKE82_MONTH", "작년 서울 출생아수는?"),  # a year said whole that the table holds only as months
    ("FAKE82_MONTH", "올해 서울 출생아수는?"),
    ("FAKE82_MONTH", "작년 대비 올해 서울 출생아수는?"),
    ("FAKE82_MONTH", "작년과 올해 서울 출생아수 비교"),
    ("FAKE82_MONTH", "올해 3월 서울 출생아수는 작년보다 많아?"),
    ("FAKE82_HOME", "5년 전 거주지가 서울인 인구는?"),  # a word of the table's names
    ("FAKE82_HOME", "2년 전 취업자 수는?"),
    ("FAKE82_YEAR", "2023년 기준 작년 서울 출생아수는?"),  # a base year of its own
    ("FAKE82_YEAR", "작년과 2023년 서울 출생아수 비교"),
    ("FAKE82_YEAR", "23년과 작년 서울 출생아수"),
    ("FAKE82_YEAR", "최근 3년 서울 출생아수와 작년"),
    ("FAKE82_YEAR", "작년부터 서울 출생아수 추이"),  # one end of a range
    ("FAKE82_YEAR", "제작년도별 서울 출생아수는?"),  # inside another word
    ("FAKE82_YEAR", "2024년 서울 출생아수는?"),
    ("FAKE82_YEAR", "서울 출생아수는?"),
])
def test_what_the_date_does_not_settle_is_read_as_before(res, tbl, question):
    r = res[tbl]
    with_date, without = ruled(r, question), ruled(r, question, None)
    assert with_date == without and not with_date.rule.dated
    assert signals(r, question, with_date.rule) == signals(r, question, without.rule)
    assert (step_judge(JudgeIn(question=question, today=TODAY), r) == step_judge(JudgeIn(question=question), r))


def test_the_latest_period_is_still_said_to_be_in_doubt(res):
    out = ruled(res["FAKE82_YEAR"], "올해 서울 출생아수는?")
    assert out.rule.periods == ["2025"] and signals(res["FAKE82_YEAR"], "올해 서울 출생아수는?", out.rule) == ["relative_year"]


def test_the_year_before_last_is_not_last_year_once_a_date_is_given(res):
    question = "재작년과 비교해서 서울 출생아수는 어때?"
    assert asked_periods(question).previous and not asked_periods(question, strict=True).previous
    r = res["FAKE82_YEAR"]
    assert ruled(r, question, None).rule.periods == ["2024", "2025"]  # as before without a date
    assert ruled(r, question).rule.periods == ["2025"]


def test_the_year_before_last_beside_a_year_of_its_own_is_read(res):
    """Not the year before the named one ("2025년은 재작년과" is 2024 for a date in 2026 and 2023 for one in 2025)."""
    r, based = res["FAKE82_YEAR"], "2025년 서울 출생아수는 재작년과 비교하면?"
    assert parse(r.index, based).periods.singles == ("2024", "2025")
    assert parse(r.index, based, TODAY).periods.singles == ("2025", "2024")
    assert parse(r.index, based, date(2025, 6, 1)).periods.singles == ("2025", "2023")
    out = ruled(r, based)
    assert out.route == "built" and out.rule.dated and signals(r, based, out.rule) == []
    far = parse(r.index, based, date(2023, 6, 1))  # 2021 is not in the table: not read, nor as last year
    assert far.periods.singles == ("2025",) and far.dated is None
    two = parse(r.index, "2023년 서울 출생아수는 재작년과 작년보다 많아?", TODAY)  # 작년 is left as it was: still in doubt
    assert "2024" in two.periods.singles and two.dated is None
    assert parse(r.index, "2023년 기준 재작년 서울 출생아수는?", TODAY).dated is None


@pytest.mark.parametrize("question", ["작년과 재작년 서울 출생아수 비교", "올해 서울 출생아수", "3년 전 서울 출생아수"])
def test_no_date_is_the_reading_before(res, question):
    r = res["FAKE82_YEAR"]
    parsed = parse(r.index, question)
    assert parsed.dated is None and parsed.periods == asked_periods(question, parsed.rest)
    assert ruled(r, question, None).rule.periods[-1] == "2025"
    assert "dated" in Plan.model_fields and not ruled(r, question, None).rule.dated


def test_several_tables_read_no_date(res):
    both = MultiResources((res["FAKE82_YEAR"], res["FAKE82_FUTURE"]))
    question = "작년 서울 출생아수와 인구는?"
    assert step_judge_multi(JudgeIn(question=question, today=TODAY), both) == step_judge_multi(JudgeIn(question=question), both)


# ---------------------------------------------------------------- the model's plan, the policy


@pytest.mark.parametrize("layout", ["v1", "v2", "v3", "v4"])
def test_the_plan_prompt_says_the_date_only_when_given(res, layout):
    r = res["FAKE82_YEAR"]
    rule = ruled(r, "작년 서울 출생아수는?", None).rule
    plain = write.user_prompt("올해 q", r.index, rule, layout=layout)
    said = write.user_prompt("올해 q", r.index, rule, layout=layout, today=TODAY)
    assert "오늘" not in plain and said.count("오늘: 2026-12-01\n") == 1
    assert said.replace("오늘: 2026-12-01\n", "") == plain


@pytest.mark.parametrize("question", ["2025년 서울과 부산 비교", "최근 3년 출생아수", "2년 전국 값"])
def test_a_question_that_says_no_year_from_today_reads_the_same_prompt(res, question):
    r = res["FAKE82_YEAR"]
    rule = ruled(r, question, None).rule
    assert (write.user_prompt(question, r.index, rule, layout="v4", today=TODAY)
            == write.user_prompt(question, r.index, rule, layout="v4"))


def ask(table, question, **policy):
    client = MockClient(lambda system, user: "쓸 수 없는 답")
    return StatPipeline(table, client=client, org_id="101", policy=PlanPolicy(fallback="refuse", **policy)).ask(question), client


def test_a_dated_question_ends_on_the_rules(tables):
    question = "작년과 재작년 서울 출생아수 차이는?"
    old, client = ask(tables["FAKE82_YEAR"], question, confidence="model_wide")
    assert any(s == write.SYSTEM_PROMPT for s, _ in client.calls) and not any("오늘:" in u for _, u in client.calls)
    new, client = ask(tables["FAKE82_YEAR"], question, confidence="model_wide", today=TODAY)
    assert new.decision_metadata["route"] == "rules" and new.stat_answer.outcome == "answered"
    assert not any(s == write.SYSTEM_PROMPT for s, _ in client.calls)
    assert {f.period for f in new.stat_answer.result.facts if f.source_ref} == {"2025", "2024"}


def test_the_model_s_plan_is_told_the_date(tables):
    _, client = ask(tables["FAKE82_YEAR"], "올해 수도권 출생아수는?", confidence="model_wide", today=TODAY)
    assert any(s == write.SYSTEM_PROMPT and "오늘: 2026-12-01\n" in u for s, u in client.calls)


def test_the_policy_records_the_date():
    assert PlanPolicy().today is None and PlanPolicy().record()["today"] is None
    assert PlanPolicy(today=TODAY).record()["today"] == "2026-12-01" and hash(PlanPolicy(today=TODAY))
