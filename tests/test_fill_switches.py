"""T3-79: the fill's switches and group_sum (PlanPolicy), each on and off.

group_sum: a ten group over one-year names. fill_log: the message and the reply on the span.
The tables are made up (가상 데이터) and the model is a mock; off must be the behaviour before T3-79.
"""

from __future__ import annotations

import json
from itertools import product

import pytest

from conftest import write_table
from kosis_chat.adapters.parquet import load_table
from kosis_chat.analyze import fill, write
from kosis_chat.analyze.node import LOG_CHARS, step_plan_fill_llm, step_plan_rules
from kosis_chat.analyze.rules import AGE_UNREAD, UNSAID
from kosis_chat.analyze.schemas import PlanFillIn, PlanRulesIn
from kosis_chat.compute.node import step_compute
from kosis_chat.compute.schemas import ComputeIn
from kosis_chat.judge.node import step_judge
from kosis_chat.judge.schemas import JudgeIn
from kosis_chat.llm.calls import ModelAccess
from kosis_chat.llm.model import HCXClient, MockClient
from kosis_chat.pipeline import StatPipeline
from kosis_chat.schemas.resources import LLMConfig, PlanPolicy, load_resources

REGIONS = (("00", "전국"), ("11", "서울특별시"), ("26", "부산광역시"))
SEXES = (("0", "계"), ("1", "남자"), ("2", "여자"))
ONE_YEAR = (("000", "계"), *((f"{a:03d}", f"{a}세") for a in range(25, 45)))
FIVE_YEARS = (("000", "계"), ("030", "30 - 34세"), ("035", "35 - 39세"), ("040", "40 - 44세"))
HOMES = (("0", "합계"), ("1", "단독"), ("2", "공동"), ("3", "기타"))
SPOUSES = (("T1", "남편", "명"), ("T2", "아내", "명"))
HOUSEHOLDS = (("A1", "등록 가구", "가구"), ("A2", "전입 가구", "가구"))
AREAS = (("0", "전국"), *((str(p), f"{p}도") for p in (11, 12, 13)),
         *((f"{p}{k:02d}", f"구역{k}") for p in (11, 12, 13) for k in range(30)))

# tbl_id -> (title, items, categories)
SPECS = {
    "FAKE79_COUPLE": ("가상 시도별 연령별 혼인", SPOUSES, (("시도별", REGIONS), ("연령별", ONE_YEAR))),
    "FAKE79_GAP": ("가상 연령별 혼인", SPOUSES, (("연령별", tuple(a for a in ONE_YEAR if a[0] != "033")),)),
    "FAKE79_FIVE": ("가상 연령별 혼인 건수", SPOUSES, (("연령별", FIVE_YEARS),)),
    "FAKE79_SEX": ("가상 성별 연령별 인구", (("T1", "인구수", "명"),), (("성별", SEXES), ("연령별", FIVE_YEARS))),
    "FAKE79_RATE": ("가상 성별 연령별 고용률", (("T1", "고용률", "%"),), (("성별", SEXES), ("연령별", ONE_YEAR))),
    "FAKE79_HOME": ("가상 시도별 주거형태별 가구", HOUSEHOLDS, (("시도별", REGIONS), ("주거형태별", HOMES))),
    "FAKE79_BIG": ("가상 시군구별 가구", HOUSEHOLDS, (("시군구별", AREAS), ("주거형태별", HOMES))),
}


def rows(items, axes):
    out = []
    for year in ("2021", "2022"):
        for (item, label, unit), *dims in product(items, *(labels for _, labels in axes)):
            v = 100 + len(out) % 89
            row = {"period": year, "item_id": item, "item_name": label, "unit": unit, "value_raw": str(v), "value": v}
            for n, ((name, _), (code, text)) in enumerate(zip(axes, dims), start=1):
                row |= {f"dim{n}_name": name, f"dim{n}_code": code, f"dim{n}_label": text}
            out.append(row)
    return out


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fill_switches") / "data"
    return {tbl: load_table(write_table(folder, tbl, rows(items, axes), {
        "survey_name": "가상 조사", "organization": "가상 기관", "table_name": title, "period": "년",
        "url": "https://example.invalid/t"})) for tbl, (title, items, axes) in SPECS.items()}


@pytest.fixture(scope="module")
def res(tables):
    return {tbl: load_resources(table, "101") for tbl, table in tables.items()}


def ruled(r, question, **kw):
    judged = step_judge(JudgeIn(question=question), r)
    assert judged.verdict.outcome == "answered"
    return step_plan_rules(PlanRulesIn(question=question, default_applied=judged.verdict.default_applied, **kw), r)


def computed(r, out):
    done = step_compute(ComputeIn(plan=out.rule, built=out.built, default_applied=out.rule.default_applied), r)
    facts = {f.id: f for f in done.computed.result.facts}
    return [facts[i] for i in done.computed.main], facts, done


def summed(r, item=None, year="2022", **codes):
    """The sum of the cells of `codes` (category -> codes), a category left out at its total."""
    return sum(c.value for c in r.table.cells if c.period_raw == year and (item is None or c.item_code == item)
               and all(c.dim_codes[n] in codes.get(n, (r_total(r, n),)) for n in c.dim_codes))


def r_total(r, name):
    return next(iter(r.index.axes[name].labels))


def filled(r, rules, replies, **kw):
    client = MockClient(replies)
    out = step_plan_fill_llm(PlanFillIn(rule=rules.rule, unresolved=rules.unresolved or [], **kw), r,
                             llm=ModelAccess(client=lambda: client, model_name=lambda: "mock"))
    return out, client


def reply(**kw):
    return json.dumps(kw, ensure_ascii=False)


# ---------------------------------------------------------------- a fault of the fill

BAD, GOOD = reply(codes={"항목": ["A1", "A9"]}), reply(codes={"항목": ["A1"]})
RANKED = "2022년 가구가 가장 많은 집 종류는?"


def test_v2_takes_a_plan_that_builds(res):
    r = res["FAKE79_HOME"]
    out, client = filled(r, ruled(r, RANKED), [BAD, GOOD])
    assert out.route == "built" and len(client.calls) == 1 and out.meta["fill"]["ignored"] == ["코드 없음 항목=A9"]


# ---------------------------------------------------------------- group_sum


def test_group_sum_is_off_by_default(res):
    r = res["FAKE79_COUPLE"]
    question = "2022년 30대 남자와 여자 비교해줘"
    off = ruled(r, question)
    assert off.route == "unresolved" and off.rule.codes == {} and off.rule.group is None and off.rule.said == {}
    assert ruled(r, "2022년 30대 남편은 몇 명?").rule.codes == {"항목": ["T1"]}  # one-year names are not read


THIRTIES = [f"{a:03d}" for a in range(30, 40)]
BOTH_ITEMS, ONE_ITEM = reply(codes={"항목": ["T1", "T2"]}), reply(codes={"항목": ["T2"]})


def test_a_sum_waits_for_one_item(res):
    r = res["FAKE79_COUPLE"]
    rules = ruled(r, "2022년 서울 30대 여성은 몇 명?", group_sum=True)
    assert rules.unresolved == ["항목"] and rules.rule.pattern == "sum"
    out, _ = filled(r, rules, [ONE_ITEM])
    done = step_compute(ComputeIn(plan=out.plan, built=out.built, default_applied=out.plan.default_applied), r)
    facts = {f.id: f for f in done.computed.result.facts}
    assert facts[done.computed.main[-1]].value == summed(r, "T2", 시도별=("11",), 연령별=THIRTIES)
    assert filled(r, rules, [BOTH_ITEMS, BOTH_ITEMS])[0].route == "unplaced"


def test_one_item_is_the_sum_of_the_group(res):
    r = res["FAKE79_COUPLE"]
    out = ruled(r, "2022년 서울 30대 아내는 몇 명?", group_sum=True)
    (got,), _, _ = computed(r, out)
    assert got.value == summed(r, "T2", 시도별=("11",), 연령별=[f"{a:03d}" for a in range(30, 40)])


def test_a_plain_sum_of_interval_names_is_built_as_before(res):
    r, plain = res["FAKE79_SEX"], "2022년 30대 인구는?"
    assert ruled(r, plain, group_sum=True).rule == ruled(r, plain).rule


@pytest.mark.parametrize("question", [
    "2022년 30대 남편과 아내 비교해줘", "2022년 30대 남편과 아내 차이는?", "2022년 30대 아내가 남편보다 몇 명 많아?",
    "2022년 30대 남편은 아내의 몇 배야?", "2022년 30대 남자와 여자 비교해줘",
])
def test_a_group_compared_over_two_items_is_left_to_the_model(res, question):
    assert ruled(res["FAKE79_COUPLE"], question, group_sum=True).route == "unresolved"


def test_a_rate_is_never_added(res):
    out = ruled(res["FAKE79_RATE"], "2022년 30대 고용률은?", group_sum=True)
    assert out.route == "unresolved" and out.unresolved == ["묶음 합계: 더할 수 없는 값"]


@pytest.mark.parametrize("tbl, question", [
    ("FAKE79_GAP", "2022년 30대 남편과 아내 비교"),  # 33세 is not in the table
    ("FAKE79_COUPLE", "2022년 30대와 31세 남편과 아내 비교"),  # another name of the category is named
    ("FAKE79_COUPLE", "2022년 20대와 30대 남편 비교"),  # two groups
    ("FAKE79_COUPLE", "2022년 20대 남편과 아내 비교"),  # 20세 to 24세 are not in the table
])
def test_a_group_that_is_not_whole_is_not_read(res, tbl, question):
    assert ruled(res[tbl], question, group_sum=True).rule.group is None


@pytest.mark.parametrize("tbl", ["FAKE79_COUPLE", "FAKE79_FIVE"])
@pytest.mark.parametrize("question", [
    "2022년 남자와 여자 비교", "2022년 20대 남녀 비교", "2022년 30대 초반 남자와 여자 비교", "2022년 청년 남자와 여자 비교",
    "2022년 65세 남녀 비교", "2022년 31세 남자와 여자 비교",
])
def test_the_sexes_are_never_items_of_other_names(res, tbl, question):
    out = ruled(res[tbl], question, group_sum=True)
    assert out.route == "unresolved" and "항목" not in out.rule.codes


@pytest.mark.parametrize("replies", [[BOTH_ITEMS, BOTH_ITEMS], [BOTH_ITEMS, reply(codes={"항목": ["T1", "T2"], "연령별": ["000"]})]])
def test_an_age_left_open_is_not_filled_with_the_total(res, replies):
    r = res["FAKE79_COUPLE"]
    rules = ruled(r, "2022년 30대 초반 남편과 아내 비교", group_sum=True)
    assert rules.unresolved == [f"연령별: {AGE_UNREAD}(30대초반)에 맞는 코드를 규칙이 정하지 못함"]
    out, client = filled(r, rules, replies)
    assert out.route == "unplaced" and len(client.calls) == 2


def test_a_group_with_words_the_rules_could_not_read_skips_the_fill(res):
    r = res["FAKE79_COUPLE"]
    rules = ruled(r, "2022년 대구 30대 남자와 여자 혼인 비교", group_sum=True)
    assert rules.unresolved == [f"{UNSAID}: 대구"]
    out, client = filled(r, rules, [BOTH_ITEMS])
    assert out.route == "unplaced" and client.calls == []


def test_a_group_that_cannot_be_added_skips_the_fill(res, tables):
    r, question = res["FAKE79_RATE"], "2022년 30대 고용률은?"
    out, client = filled(r, ruled(r, question, group_sum=True), [GOOD])
    assert out.route == "unplaced" and out.calls == [] and client.calls == []
    answer, client = ask(tables["FAKE79_RATE"], question, lambda s, u: "쓸 수 없는 답", group_sum="on", fallback="refuse")
    assert {s for s, _ in client.calls} == {write.SYSTEM_PROMPT} and answer.stat_answer.outcome == "refused"
    open_item = ruled(res["FAKE79_HOME"], RANKED)  # another gap still goes to the fill
    assert len(filled(res["FAKE79_HOME"], open_item, [GOOD])[1].calls) == 1


def test_the_fill_keeps_the_codes_of_a_group(res):
    r = res["FAKE79_RATE"]
    rules = ruled(r, "2022년 30대 고용률은?", group_sum=True)
    assert rules.rule.group == "연령별"
    plan, _, _ = fill.apply(rules.rule, fill.AnalyzeFill(codes={"연령별": ["030"]}), r.index)
    assert plan.codes == rules.rule.codes


# ---------------------------------------------------------------- a short reply's cap (analyze/pick.py asks with one)


def test_the_hcx_client_is_capped_by_a_copy():
    config = LLMConfig(api_key="k", model="HCX-DASH-002", max_tokens=1024)
    client = HCXClient(config)
    before = client._body("s", "u")
    short = client.limited(512)._body("s", "u")
    assert short == before | {"maxTokens": 512} and client._body("s", "u") == before and before["maxTokens"] == 1024
    assert HCXClient(config.model_copy(update={"max_tokens": 100})).limited(512)._body("s", "u")["maxTokens"] == 100
    reasoning = HCXClient(config.model_copy(update={"model": "HCX-007"}))
    assert reasoning.limited(512)._body("s", "u")["maxCompletionTokens"] == 512
    thinking = HCXClient(config.model_copy(update={"model": "HCX-007", "thinking_effort": "low", "max_tokens": 5120}))
    assert thinking.limited(512)._body("s", "u")["maxCompletionTokens"] == 5120  # its thinking counts toward the cap


def test_the_fill_never_changes_the_ranked_category(res):
    r = res["FAKE79_HOME"]
    swap = reply(type="extreme", codes={"항목": ["A1"]}, over="주거형태별", pick="max")
    out, _ = filled(r, ruled(r, RANKED), [swap])
    assert out.route == "built" and out.plan.over == "시도별"


# ---------------------------------------------------------------- the graph: the policy reaches the steps


def ask(table, question, replies, **policy):
    client = MockClient(replies)
    answer = StatPipeline(table, client=client, org_id="101", policy=PlanPolicy(**policy) if policy else None).ask(question)
    return answer, client


def span(answer, name):
    return next(s for s in answer.decision_metadata["spans"] if s["name"] == name)["attributes"]


def test_the_log_is_on_the_span_only_when_on(tables):
    table = tables["FAKE79_HOME"]
    off, _ = ask(table, RANKED, [GOOD, reply(answer="{f1}입니다.")])
    on, client = ask(table, RANKED, [GOOD, reply(answer="{f1}입니다.")], fill_log="on")
    assert list(span(off, "analyze.llm_fill")) == [
        k for k in span(on, "analyze.llm_fill") if not k.startswith("fill.")]
    assert not any(k.startswith("fill.") for s in off.decision_metadata["spans"] for k in s["attributes"])
    assert span(on, "analyze.llm_fill")["fill.user"] == client.calls[0][1][:LOG_CHARS]
    assert span(on, "analyze.llm_fill")["fill.output"] == GOOD


def test_the_log_is_cut(res):
    r = res["FAKE79_BIG"]
    rules = ruled(r, "2022년 12도 구역29 가구는?")
    long = rules.rule.model_copy(update={"codes": {}, "unresolved": ["시군구별", "항목"], "question": "가구" * 3000})
    out, _ = filled(r, type(rules)(rule=long, unresolved=long.unresolved, route="unresolved"), ["x" * 9000, "y"], log=True)
    logged = out.calls[0].attributes
    assert len(logged["fill.user"]) == len(logged["fill.output"]) == LOG_CHARS


def test_the_policy_reaches_the_rules_and_the_fill(tables):
    question = "2022년 30대 아내는 몇 명?"
    on, _ = ask(tables["FAKE79_COUPLE"], question, lambda s, u: "쓸 수 없는 답", group_sum="on")
    assert on.decision_metadata["route"] == "rules" and on.stat_answer.outcome == "answered"
    question = "2022년 30대 남자와 여자 비교해줘"
    off, client = ask(tables["FAKE79_COUPLE"], question, lambda s, u: "쓸 수 없는 답", fallback="refuse")
    assert off.stat_answer.outcome == "refused" and client.calls[0][0] == fill.SYSTEM_PROMPT


def test_a_filled_plan_is_not_graded(tables):
    """T1-37 was taken back (T3-79): with model_wide a fill that builds goes to compute, as before T1-37."""
    answer, client = ask(tables["FAKE79_HOME"], RANKED, [GOOD, reply(answer="{f1}입니다.")], confidence="model_wide")
    assert answer.decision_metadata["route"] == "llm_fill"
    names = [s["name"] for s in answer.decision_metadata["spans"]]
    assert "analyze.fill_grade" not in names and "analyze.llm_plan" not in names
